"""Next-action accuracy per observation view, end to end.

For every step k that the perception-floor experiment asked at full view (floor.py baseline;
status "ok" or "unsolvable_at_full" in results/floor/state), the model gets the task goal plus
the history of actions taken (floor_goals.goal_text) and ONE view of the page at step k-1, and
answers {"id": n, "action": ...}. Prompt, numbering and scoring are floor.py's: SYSTEMS[0],
user_prompt(), dense "[n]" ids on interactive lines, parse_reply() and action_ok(); the answer is
correct when the id maps to the target line (floor_targets.find_target_line) and the action type
matches.

Views (all of step k-1):
  full_aria                  raw Playwright ARIA snapshot
  compact_aria               compact snapshot (compact.py, same-host URLs relative, "# page" line)
  controls_only              "# page" + interactive/stateful lines + their named ancestors
  controls_changes           controls_only + plain-words change list k-2 -> k-1 (semantic.py)
  controls_changes_headings  controls_changes + headings (and their named ancestors)
  viewport_aria              raw ARIA snapshot of the viewport only
  random_same_size           "# page" + random compact lines (each with its ancestors) up to the
                             token count of controls_changes
  controls_changes_uncapped  controls_only + the full change list even after a navigation
  controls_labeled           labeled controls skeleton (controls.py): controls with their labels,
                             row context for look-alike controls, form hints and headings
  controls_labeled_changes   controls_labeled + the change list (navigation capped as above)
  viewport_controls_labeled  controls_labeled of the viewport snapshot (aria_viewport.txt)

controls.labeled_lines() returns lines indexed like the compact snapshot (labels added to
container lines, over-long text shortened), so the labeled views are numbered with render() and
their ids map to compact line indices like the other tree views.

After a navigation the change list from semantic.py lists every node of the old page as removed
and every node of the new page as added, which restates the page. controls_changes and
controls_changes_headings therefore keep only its first line ("page: navigated A -> B") when the
URL changed; controls_changes_uncapped keeps the whole list as a check of that choice.

Interactive = floor.INTERACTIVE (the F_ctx definition). Stateful = a compact line carrying one of
semantic.STATE_ATTRS or one of semantic.STATE_ROLES. Raw views are numbered on the lines whose
compact form is interactive (compact() maps raw lines to compact lines one to one).

Calls are cached under results/action_cache/ (floor.ModelClient). Records go to
results/action.jsonl, the report to results/action_report.md. Optional per-step notes for the
failure list are read from results/action_notes.json ({"task:k": "reason"}).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from . import semantic
from .controls import LABELED_VERSION, labeled_lines
from .compact import ROLE, compact
from .floor import (DEFAULT_MODEL, SYSTEMS, ModelClient, Tree, action_ok, depth_of,
                    is_interactive, parse_reply, render, role_of, user_prompt)
from .floor_goals import GOAL_VERSION, goal_text
from .floor_targets import TARGETS, find_target_line
from .measure import tokens

VIEWS = ["full_aria", "compact_aria", "controls_only", "controls_changes",
         "controls_changes_headings", "viewport_aria", "random_same_size",
         "controls_changes_uncapped", "controls_labeled", "controls_labeled_changes",
         "viewport_controls_labeled"]
LABELED_VIEWS = {"controls_labeled", "controls_labeled_changes", "viewport_controls_labeled"}
VIEWPORT_VIEWS = {"viewport_aria", "viewport_controls_labeled"}
# Steps whose controls_changes failures (vs compact_aria) the labeled view was designed from;
# reported apart from the other steps as a check against fitting the fix to them.
DESIGN_STEPS = {("internet_dialogs", 5), ("quotes_login", 2), ("quotes_login", 3),
                ("quotes_login", 6), ("saucedemo_menu", 2), ("todomvc", 4), ("todomvc", 8)}
REFERENCE = "compact_aria"
# 32768 matches the other job sharing the Ollama server, so the model is not reloaded between
# requests with different context sizes.
CTX_SIZES = (32768, 65536, 131072)
CHANGES_HEADER = "Changes caused by the last action:"
OLLAMA_URL = "http://localhost:11434"

_STATE_ROLES = {ROLE.get(r, r) for r in semantic.STATE_ROLES}
_STATE_ATTR = re.compile(r"\[(?:" + "|".join(sorted(semantic.STATE_ATTRS)) + r")(?:=[^\]]*)?\]")
_ATTRS = re.compile(r"\[[^\]]*\]")


def ollama_chat(payload: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ============================================================================ page data


@lru_cache(maxsize=64)
def _meta(td: Path) -> dict:
    meta = json.loads((td / "meta.json").read_text())
    return {s["step"]: s.get("url") or "" for s in meta.get("steps", [])}


def _url(td: Path, i: int) -> str:
    return _meta(td).get(i, "")


def _host(td: Path, i: int) -> str:
    return urlsplit(_url(td, i)).netloc


def _raw(td: Path, i: int, fname: str) -> str:
    return (td / f"step_{i:02d}" / fname).read_text()


def compact_snap(td: Path, i: int, fname: str = "aria.txt") -> str:
    """Same text as represent._compact_snap(td, i, fname, "short")."""
    return f"# page {_url(td, i)}\n{compact(_raw(td, i, fname), _host(td, i), 'short')}"


def is_stateful(line: str) -> bool:
    return role_of(line) in _STATE_ROLES or bool(_STATE_ATTR.search(line))


def is_named(line: str) -> bool:
    """A line with an accessible name or text beyond its role token and [attributes]."""
    s = line.strip()
    if not s or s.startswith("@"):
        return False
    rest = s.split(" ", 1)[1] if " " in s else ""
    return bool(_ATTRS.sub("", rest).strip(" :"))


def keep_with_named_ancestors(tree: Tree, idx) -> set[int]:
    out = {0}
    for i in idx:
        out.add(i)
        out.update(a for a in tree.ancestors(i) if is_named(tree.lines[a]))
    return out


def render_raw(raw_lines: list[str], comp_lines: list[str]) -> tuple[str, dict[int, int]]:
    """Raw ARIA text with "[n] " after the list marker of every line whose compact form is
    interactive. Returns (text, n -> compact line index), compact index = raw index + 1."""
    out, nmap = [], {}
    for j, line in enumerate(raw_lines):
        c = comp_lines[j + 1] if j + 1 < len(comp_lines) else ""
        if is_interactive(c):
            n = len(nmap) + 1
            nmap[n] = j + 1
            d = depth_of(line)
            body = line[d:]
            if body.startswith("- "):
                line = f"{line[:d]}- [{n}] {body[2:]}"
            else:
                line = f"{line[:d]}[{n}] {body}"
        out.append(line)
    return "\n".join(out), nmap


def change_list(td: Path, i: int, cap_navigation: bool = True) -> str | None:
    """Plain-words changes from step i-1 to step i (None on the first page). With
    cap_navigation, a navigation is stated by its header line only."""
    if i < 1:
        return None
    if cap_navigation and _url(td, i - 1) != _url(td, i):
        return f"page: navigated {_url(td, i - 1)} -> {_url(td, i)}"
    prev = semantic.parse(_raw(td, i - 1, "aria.txt"), _host(td, i - 1))
    cur = semantic.parse(_raw(td, i, "aria.txt"), _host(td, i))
    return semantic.change_list(prev, cur, _url(td, i - 1), _url(td, i))


def random_lines(tree: Tree, budget: int, rng: random.Random) -> frozenset[int]:
    """'# page' plus random lines, each added with its ancestors, while the numbered rendering
    stays within `budget` tokens."""
    view = {0}
    pool = list(range(1, len(tree.lines)))
    rng.shuffle(pool)
    used = tree.tok[0]
    for j in pool:
        if j in view:
            continue
        add = ({j, *tree.ancestors(j)}) - view
        cost = sum(tree.tok[a] + (3 if is_interactive(tree.lines[a]) else 0) for a in add)
        if used + cost <= budget:
            view |= add
            used += cost
    # the estimate is per line; trim the most recently added lines if the real count is over
    while tokens(render(tree, view)[0]) > budget and len(view) > 1:
        leaves = [v for v in view if v > 0 and not any(c in view for c in tree.children[v])]
        view.discard(max(leaves, key=lambda v: tree.tok[v]))
    return frozenset(view)


# ============================================================================ views


@dataclass
class View:
    name: str
    text: str
    nmap: dict[int, int]           # id -> target-space line index
    target_line: int | None        # target in the same index space (None: not present)
    target_shown: bool             # the target line is in the view with an id


def build_views(dataset: Path, task: str, k: int, want: set[str] | None = None) -> dict[str, View]:
    """All views of step k-1; the labeled views only when in `want` (None: all)."""
    td = dataset / task
    i = k - 1
    t = TARGETS[(task, k)]
    comp = compact_snap(td, i)
    lines = comp.splitlines()
    tree = Tree.build(lines)
    tl = find_target_line(lines, t)
    out: dict[str, View] = {}

    def from_tree(name, view, suffix=""):
        text, nmap = render(tree, view)
        shown = tl is not None and tl in nmap.values()
        out[name] = View(name, text + suffix, nmap, tl, shown)

    raw = _raw(td, i, "aria.txt")
    text, nmap = render_raw(raw.splitlines(), lines)
    out["full_aria"] = View("full_aria", text, nmap, tl, tl is not None and tl in nmap.values())

    from_tree("compact_aria", range(len(lines)))

    ctrl = [j for j in range(1, len(lines)) if is_interactive(lines[j]) or is_stateful(lines[j])]
    heads = [j for j in range(1, len(lines)) if role_of(lines[j]) == "h"]
    v_ctrl = keep_with_named_ancestors(tree, ctrl)
    v_head = keep_with_named_ancestors(tree, ctrl + heads)
    cl = change_list(td, i)
    suffix = f"\n\n{CHANGES_HEADER}\n{cl}" if cl else ""
    from_tree("controls_only", v_ctrl)
    from_tree("controls_changes", v_ctrl, suffix)
    from_tree("controls_changes_headings", v_head, suffix)
    clu = change_list(td, i, cap_navigation=False)
    from_tree("controls_changes_uncapped", v_ctrl, f"\n\n{CHANGES_HEADER}\n{clu}" if clu else "")

    vraw = _raw(td, i, "aria_viewport.txt")
    vlines = compact_snap(td, i, "aria_viewport.txt").splitlines()
    vtl = find_target_line(vlines, t)
    text, nmap = render_raw(vraw.splitlines(), vlines)
    out["viewport_aria"] = View("viewport_aria", text, nmap, vtl,
                                vtl is not None and vtl in nmap.values())

    for name, fname, sfx in (("controls_labeled", "aria.txt", ""),
                             ("controls_labeled_changes", "aria.txt", suffix),
                             ("viewport_controls_labeled", "aria_viewport.txt", "")):
        if want is not None and name not in want:
            continue
        llines, lview = labeled_lines(_raw(td, i, fname), _host(td, i), _url(td, i))
        ltl = find_target_line(llines, t)
        text, nmap = render(Tree.build(llines), lview)
        out[name] = View(name, text + sfx, nmap, ltl, ltl is not None and ltl in nmap.values())

    budget = tokens(out["controls_changes"].text)
    rv = random_lines(tree, budget, random.Random(f"{task}:{k}:random_same_size"))
    from_tree("random_same_size", rv)
    return out


# ============================================================================ steps


def eligible_steps(out: Path, dataset: Path) -> list[dict]:
    """Steps the floor experiment asked at full view, with whether they were solved there."""
    rows = []
    for p in sorted((out / "floor" / "state").glob("*__base.json")):
        r = json.loads(p.read_text())
        if r.get("goal_version") != GOAL_VERSION or "baseline_passes" not in r:
            continue
        rows.append({"task": r["task"], "k": r["k"], "solvable": r.get("status") == "ok",
                     "floor_start": r.get("start"), "floor_answer": (r.get("baseline_answers")
                                                                     or [{}])[0],
                     "action": r.get("action"), "navigation": r.get("navigation")})
    return sorted(rows, key=lambda r: (r["task"], r["k"]))


def ctx_for(n_tokens: int) -> int:
    est = int(n_tokens * 1.4) + 400
    for c in CTX_SIZES:
        if est <= c:
            return c
    return CTX_SIZES[-1]


def ask(clients: dict, model: str, cache: Path, prompt: str, ctx: int, verbose: bool) -> tuple[dict, int]:
    """One temperature-0 call with floor's search request settings; grows num_ctx when Ollama
    reports a prompt that filled the context (truncated)."""
    while True:
        if ctx not in clients:
            clients[ctx] = ModelClient(model, cache, ctx, chat=ollama_chat, verbose=verbose)
        r = clients[ctx].ask(SYSTEMS[0], prompt, 0.0, 0)
        pt = r.get("prompt_tokens")
        if pt is not None and pt + 80 >= ctx and ctx < CTX_SIZES[-1]:
            ctx = CTX_SIZES[CTX_SIZES.index(ctx) + 1]
            continue
        return r, ctx


def run(a) -> list[dict]:
    steps = eligible_steps(a.out, a.dataset)
    if a.tasks:
        steps = [s for s in steps if s["task"] in a.tasks]
    views = a.views
    jobs = []
    for s in steps:
        vs = build_views(a.dataset, s["task"], s["k"], set(views))
        goal = goal_text(s["task"], s["k"])
        for vn in views:
            v = vs[vn]
            prompt = user_prompt(goal, v.text)
            jobs.append((s, v, prompt, ctx_for(tokens(SYSTEMS[0]) + tokens(prompt))))
    print(f"{len(steps)} steps x {len(views)} views = {len(jobs)} calls", flush=True)
    if a.dry_run:
        by = defaultdict(list)
        for s, v, p, c in jobs:
            by[v.name].append((tokens(v.text), c, v.target_shown))
        for vn in views:
            xs = by[vn]
            print(f"  {vn:26s} median tok {statistics.median(x[0] for x in xs):>7.0f} "
                  f"max {max(x[0] for x in xs):>7} target shown {sum(x[2] for x in xs)}/{len(xs)} "
                  f"ctx {dict(sorted(defaultdict(int, {c: sum(1 for x in xs if x[1] == c) for c in CTX_SIZES}).items()))}")
        return []
    # smallest contexts first so the model is reloaded as few times as possible
    jobs.sort(key=lambda j: (j[3], j[0]["task"], j[0]["k"], VIEWS.index(j[1].name)))
    clients: dict = {}
    cache = a.out / "action_cache"
    recs = []
    # records of views and steps not run now are kept from the earlier action.jsonl
    run_keys = {(s["task"], s["k"], v.name) for s, v, _, _ in jobs}
    jsonl = a.out / "action.jsonl"
    kept = [r for r in (json.loads(l) for l in jsonl.read_text().splitlines() if l.strip())
            if (r["task"], r["k"], r["view"]) not in run_keys] if jsonl.exists() else []
    t0 = time.time()
    for n, (s, v, prompt, ctx) in enumerate(jobs, 1):
        r, used_ctx = ask(clients, a.model, cache, prompt, ctx, a.verbose)
        ans = parse_reply(r.get("text", ""))
        line = v.nmap.get(ans["id"]) if ans["id"] is not None else None
        t = TARGETS[(s["task"], s["k"])]
        ok = (v.target_line is not None and line == v.target_line
              and action_ok(ans["action"], t.action, t.role))
        recs.append({
            "task": s["task"], "k": s["k"], "view": v.name, "solvable": s["solvable"],
            "ok": ok, "line_ok": v.target_line is not None and line == v.target_line,
            "id": ans["id"], "action": ans["action"], "line": line,
            "target_line": v.target_line, "target_shown": v.target_shown,
            "target_action": t.action, "invalid_id": ans["id"] is not None and line is None,
            "parse_error": ans.get("parse_error", False), "error": r.get("error"),
            "tokens": tokens(v.text), "prompt_tokens": r.get("prompt_tokens"),
            "num_ctx": used_ctx, "seconds": r.get("seconds"), "reply": r.get("text", "")[:200],
            **({"view_version": LABELED_VERSION} if v.name in LABELED_VIEWS else {}),
        })
        if n % 25 == 0 or n == len(jobs):
            sent = sum(c.sent for c in clients.values())
            hits = sum(c.hits for c in clients.values())
            print(f"[{n}/{len(jobs)}] {time.time() - t0:.0f}s, {sent} sent, {hits} cached, "
                  f"ctx {used_ctx}", flush=True)
            write_jsonl(jsonl, kept + recs)
    write_jsonl(jsonl, kept + recs)
    return kept + recs


def write_jsonl(path: Path, recs: list[dict]) -> None:
    rs = sorted(recs, key=lambda r: (r["task"], r["k"], VIEWS.index(r["view"])))
    path.write_text("".join(json.dumps(r) + "\n" for r in rs))


# ============================================================================ statistics


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    p = sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n
    return min(1.0, 2 * p)


# ============================================================================ report


def _pct(k, n):
    return f"{k}/{n} ({k / n:.0%})" if n else "n/a"


def write_report(recs: list[dict], path: Path, notes: dict, model: str) -> str:
    by = defaultdict(dict)                     # view -> (task, k) -> rec
    for r in recs:
        by[r["view"]][(r["task"], r["k"])] = r
    views = [v for v in VIEWS if v in by]
    keys = sorted(by[views[0]])
    solv = [k for k in keys if by[views[0]][k]["solvable"]]
    ref = by.get(REFERENCE, {})
    L = ["# Next-action accuracy by observation view", ""]
    L.append(f"Model {model}, temperature 0, floor.py SYSTEMS[0] prompt, goals {GOAL_VERSION} "
             f"(task goal + history of actions taken). Steps: {len(keys)} that floor.py asked at "
             f"full view; {len(solv)} of them solved there (\"solvable\"). One call per step and "
             "view; correct = the answered id is the target line (floor_targets) and the action "
             "type matches (check == click on checkboxes/radios/switches).")
    L.append("")
    L.append("Tokens are o200k_base counts of the observation text as sent (ids and change list "
             "included). Tokens per correct = total observation tokens over all steps / correct "
             "answers. Wins/losses are paired against compact_aria on all steps (W = view "
             "correct, compact wrong); p = exact two-sided McNemar.")
    L.append("")
    L += ["## Summary", "",
          "| view | acc (all) | 95% CI (all) | acc (solvable) | 95% CI (solvable) | mean tok/step "
          "| median tok/step | tok/correct | vs compact W/L (all) | McNemar p (all) "
          "| W/L (solvable) | McNemar p (solvable) | target shown |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for v in views:
        rs = by[v]
        ca = sum(rs[k]["ok"] for k in keys)
        cs = sum(rs[k]["ok"] for k in solv)
        toks = [rs[k]["tokens"] for k in keys]
        lo, hi = wilson(ca, len(keys))
        slo, shi = wilson(cs, len(solv))
        cells = []
        for ks in (keys, solv):
            w = sum(rs[k]["ok"] and not ref[k]["ok"] for k in ks)
            l = sum(ref[k]["ok"] and not rs[k]["ok"] for k in ks)
            cells += [f"{w}/{l}", f"{mcnemar_exact(w, l):.3f}" if v != REFERENCE else "-"]
        tpc = sum(toks) / ca if ca else float("inf")
        summary[v] = {"acc": ca / len(keys), "mean_tok": statistics.mean(toks), "tpc": tpc}
        L.append(f"| {v} | {_pct(ca, len(keys))} | {lo:.2f}-{hi:.2f} | {_pct(cs, len(solv))} "
                 f"| {slo:.2f}-{shi:.2f} | {statistics.mean(toks):,.0f} "
                 f"| {statistics.median(toks):,.0f} | {tpc:,.0f} | {cells[0]} | {cells[1]} "
                 f"| {cells[2]} | {cells[3]} | {sum(rs[k]['target_shown'] for k in keys)}/{len(keys)} |")
    L.append("")
    if "controls_changes" in summary and REFERENCE in summary:
        a, b = summary["controls_changes"], summary[REFERENCE]
        L.append(f"controls_changes uses {a['mean_tok'] / b['mean_tok']:.1%} of compact_aria's mean "
                 f"tokens per step and {a['tpc'] / b['tpc']:.1%} of its tokens per correct action.")
        if "full_aria" in summary:
            c = summary["full_aria"]
            L.append(f"Against full_aria: {a['mean_tok'] / c['mean_tok']:.1%} of mean tokens per "
                     f"step, {a['tpc'] / c['tpc']:.1%} of tokens per correct action.")
        L.append("")
    for v in [v for v in views if v in LABELED_VIEWS]:
        if REFERENCE in summary:
            a, b = summary[v], summary[REFERENCE]
            L.append(f"{v} uses {a['mean_tok'] / b['mean_tok']:.1%} of compact_aria's mean tokens "
                     f"per step and {a['tpc'] / b['tpc']:.1%} of its tokens per correct action.")
    if any(v in LABELED_VIEWS for v in views):
        L.append("")

    # overfitting guard: the labeled views were designed from DESIGN_STEPS
    design = [k for k in keys if k in DESIGN_STEPS]
    other = [k for k in solv if k not in DESIGN_STEPS]
    unsolv = [k for k in keys if k not in solv]
    L += ["## Split by design steps", "",
          f"The labeled views were designed from the {len(design)} solvable steps where "
          "controls_changes failed and compact_aria succeeded (" + ", ".join(
              f"{t}:{s}" for t, s in design) + "). A fix that only fits those steps would gain "
          f"there and lose on the other {len(other)} solvable steps or the {len(unsolv)} "
          "unsolvable ones. W/L is against compact_aria.", "",
          "| view | design steps | other solvable | W/L other solvable | unsolvable "
          "| W/L unsolvable |", "|---|---|---|---|---|---|"]
    for v in views:
        rs = by[v]
        cells = []
        for ks in (design, other, unsolv):
            c = sum(rs[k]["ok"] for k in ks)
            cells.append(_pct(c, len(ks)))
            if ks is not design:
                w = sum(rs[k]["ok"] and not ref[k]["ok"] for k in ks)
                l = sum(ref[k]["ok"] and not rs[k]["ok"] for k in ks)
                cells.append(f"{w}/{l}")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L.append("")

    # error profile
    L += ["## Answer profile (all steps)", "",
          "| view | correct | right line, wrong action | other element | null | invalid id "
          "| parse error |", "|---|---|---|---|---|---|---|"]
    for v in views:
        rs = [by[v][k] for k in keys]
        L.append(f"| {v} | {sum(r['ok'] for r in rs)} "
                 f"| {sum(r['line_ok'] and not r['ok'] for r in rs)} "
                 f"| {sum(r['line'] is not None and not r['line_ok'] for r in rs)} "
                 f"| {sum(r['id'] is None and not r['parse_error'] for r in rs)} "
                 f"| {sum(r['invalid_id'] for r in rs)} | {sum(r['parse_error'] for r in rs)} |")
    L.append("")

    # sanity: compact_aria vs floor baseline (identical request where floor started from full)
    if REFERENCE in by:
        steps = {(s["task"], s["k"]): s for s in _floor_rows(path.parent)}
        same = [k for k in keys if steps.get(k, {}).get("floor_start") == "full"]
        agree = sum(ref[k]["ok"] == steps[k]["solvable"] for k in same)
        L += [f"Check: on the {len(same)} steps where floor.py's baseline used the full compact "
              f"snapshot (the same request as compact_aria here), compact_aria agrees with the "
              f"floor baseline on {agree}. On the other {len(keys) - len(same)} steps floor.py "
              "started from the compact viewport snapshot (full page > 12,000 tokens), so "
              "\"solvable\" there means solvable on the viewport.", ""]

    # per task
    L += ["## By task (correct / steps, all steps)", "",
          "| task | steps | solvable | " + " | ".join(views) + " |",
          "|---|---|---|" + "---|" * len(views)]
    tasks = sorted({k[0] for k in keys})
    for t in tasks:
        ks = [k for k in keys if k[0] == t]
        L.append(f"| {t} | {len(ks)} | {sum(k in solv for k in ks)} | "
                 + " | ".join(str(sum(by[v][k]["ok"] for k in ks)) for v in views) + " |")
    L.append(f"| total | {len(keys)} | {len(solv)} | "
             + " | ".join(str(sum(by[v][k]["ok"] for k in keys)) for v in views) + " |")
    L.append("")

    # failure list
    if "controls_changes" in by and REFERENCE in by:
        cc = by["controls_changes"]
        fails = [k for k in keys if ref[k]["ok"] and not cc[k]["ok"]]
        L += ["## controls_changes fails where compact_aria succeeds", "",
              "| step | solvable | target | controls_changes answer | reason |",
              "|---|---|---|---|---|"]
        for k in fails:
            r = cc[k]
            L.append(f"| {k[0]}:{k[1]} | {'yes' if r['solvable'] else 'no'} "
                     f"| {_cell(r.get('target_text'))} | {_cell(_answer(r))} "
                     f"| {_cell(notes.get(f'{k[0]}:{k[1]}', ''))} |")
        wins = [k for k in keys if cc[k]["ok"] and not ref[k]["ok"]]
        L += ["", f"The reverse (controls_changes right, compact_aria wrong): "
              + (", ".join(f"{t}:{s}" for t, s in wins) or "none") + ".", ""]

    # labeled views: every step they miss that compact_aria or controls_changes gets
    for v in [v for v in views if v in LABELED_VIEWS]:
        lv = by[v]
        cc = by.get("controls_changes", {})
        miss = [k for k in keys if not lv[k]["ok"] and (ref[k]["ok"] or cc.get(k, {}).get("ok"))]
        L += [f"## {v} misses where compact_aria or controls_changes is right", "",
              "| step | solvable | compact | controls_changes | target | answer | reason |",
              "|---|---|---|---|---|---|---|"]
        for k in miss:
            r = lv[k]
            L.append(f"| {k[0]}:{k[1]} | {'yes' if r['solvable'] else 'no'} "
                     f"| {'ok' if ref[k]['ok'] else 'x'} | {'ok' if cc.get(k, {}).get('ok') else 'x'} "
                     f"| {_cell(r.get('target_text'))} | {_cell(_answer(r))} "
                     f"| {_cell(notes.get(f'{k[0]}:{k[1]}:{v}', ''))} |")
        wins = [k for k in keys if lv[k]["ok"] and not ref[k]["ok"]]
        L += ["", f"{v} right, compact_aria wrong: "
              + (", ".join(f"{t}:{s}" for t, s in wins) or "none") + ".", ""]

    # per-step grid
    L += ["## Steps", "", "| step | solvable | " + " | ".join(views) + " |",
          "|---|---|" + "---|" * len(views)]
    for k in keys:
        L.append(f"| {k[0]}:{k[1]} | {'yes' if k in solv else 'no'} | " + " | ".join(
            ("ok" if by[v][k]["ok"] else "x") + f" {by[v][k]['tokens']:,}" for v in views) + " |")
    text = "\n".join(L) + "\n"
    path.write_text(text)
    return text


def _cell(s) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


def _answer(r: dict) -> str:
    if r["parse_error"]:
        return "unparseable reply"
    if r["id"] is None:
        return f"null ({r['action']})"
    if r["line"] is None:
        return f"invalid id {r['id']}"
    return f"{r.get('picked_text', '')} ({r['action']})"


def _floor_rows(out: Path) -> list[dict]:
    return eligible_steps(out, Path("dataset"))


def annotate(recs: list[dict], dataset: Path) -> None:
    """Add target and picked line texts (from the compact snapshot of step k-1)."""
    cache = {}
    for r in recs:
        key = (r["task"], r["k"], r["view"] in VIEWPORT_VIEWS)
        if key not in cache:
            fname = "aria_viewport.txt" if key[2] else "aria.txt"
            cache[key] = compact_snap(dataset / r["task"], r["k"] - 1, fname).splitlines()
        lines = cache[key]
        r["target_text"] = lines[r["target_line"]].strip() if r["target_line"] is not None else None
        r["picked_text"] = lines[r["line"]].strip() if r["line"] is not None else None


# ============================================================================ CLI


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Next-action accuracy per observation view.")
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: results, or results/heldout with --heldout)")
    ap.add_argument("--heldout", action="store_true",
                    help="evaluate the held-out ho_* tasks (registers their targets and goals; "
                         "steps come from OUT/floor/state, written by visorbench-floor --heldout)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tasks", help="comma-separated task names")
    ap.add_argument("--views", default=",".join(v for v in VIEWS if v not in LABELED_VIEWS),
                    help="comma-separated views to run (others are kept from action.jsonl)")
    ap.add_argument("--dry-run", action="store_true", help="build views and print sizes only")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--show", help="print one view: task:k:view")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = Path("results/heldout") if a.heldout else Path("results")
    if a.heldout:
        from .floor_goals_heldout import register as register_goals
        from .floor_targets_heldout import register as register_targets
        register_targets()
        register_goals()
    a.tasks = [t.strip() for t in a.tasks.split(",")] if a.tasks else None
    a.views = [v.strip() for v in a.views.split(",") if v.strip()]
    if any(v not in VIEWS for v in a.views):
        ap.error(f"--views must be a subset of {','.join(VIEWS)}")
    if a.show:
        t, k, v = a.show.split(":")
        vw = build_views(a.dataset, t, int(k), {v})[v]
        print(user_prompt(goal_text(t, int(k)), vw.text))
        print(f"\n--- target line {vw.target_line} shown={vw.target_shown} "
              f"tokens={tokens(vw.text)}")
        return
    jsonl = a.out / "action.jsonl"
    if a.report_only:
        recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    else:
        recs = run(a)
        if not recs:
            return
    annotate(recs, a.dataset)
    write_jsonl(jsonl, recs)
    notes_path = a.out / "action_notes.json"
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else {}
    write_report(recs, a.out / "action_report.md", notes, a.model)
    print(f"wrote {jsonl} and {a.out / 'action_report.md'}")


if __name__ == "__main__":
    main()
