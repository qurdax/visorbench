"""Perception floor: the smallest observation from which a model still picks the right next action.

For each eligible step k (targets in floor_targets.TARGETS), the observation is the compact ARIA
snapshot after step k-1 and the correct answer is the element the scripted step k acts on. We
shrink the observation with hierarchical delta debugging (HDD) over the snapshot tree while an
LLM keeps choosing that element, which gives two floors:

  F_all  everything may be ablated except the "# page" line and the target with its ancestors
  F_ctx  additionally every interactive line (and its ancestors) is kept; only content is ablated

Interactive lines are shown to the model as "[n] ..." with numbers re-assigned densely for every
rendered view, so the numbering never leaks which lines were removed. The model answers strict
JSON {"id": n|null, "action": "click|type|select|check"}.

Every model call is cached under results/floor_cache/<model>/ (key: sha256 of model, options,
system prompt and rendered prompt), so runs are resumable. The search itself is deterministic
given the cache, so a resumed run replays the same path.

The prompt does not name the target. Each task has one task-level goal plus a plain-language
history of the actions already taken (floor_goals.py), so the model has to read the page to tell
which element serves the next step. Done-state is kept per (task, step, floor) in
results/floor/state/, tagged with floor_goals.GOAL_VERSION.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .compact import LINE, compact, short_url
from .measure import tokens

DEFAULT_MODEL = "qwen3-vl:8b-instruct"
INTERACTIVE = {"a", "btn", "input", "cb", "select", "opt", "tab", "rb", "sw", "mi", "search"}
ACTIONS = ("click", "type", "select", "check")
TOGGLE_ROLES = {"cb", "rb", "sw"}          # "check" and "click" are equivalent on these
COVERAGE_METHODS_SKIP = {"screenshot"}     # image modality: line coverage is undefined

# ============================================================================ tree


def depth_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def role_of(line: str) -> str:
    s = line.strip()
    return s.split(" ", 1)[0] if s else ""


def is_interactive(line: str) -> bool:
    return role_of(line) in INTERACTIVE


@dataclass
class Tree:
    """Compact snapshot lines as a tree by indentation. Line 0 ("# page <url>") is not a node."""
    lines: list[str]
    parent: list[int | None]
    children: list[list[int]]
    level: list[int]                 # number of ancestors (0 for roots)
    roots: list[int]
    tok: list[int]                   # tokens per line (+1 for the newline)

    @classmethod
    def build(cls, lines: list[str]) -> "Tree":
        n = len(lines)
        parent: list[int | None] = [None] * n
        children: list[list[int]] = [[] for _ in range(n)]
        level = [0] * n
        roots: list[int] = []
        stack: list[int] = []
        for i in range(1, n):
            d = depth_of(lines[i])
            while stack and depth_of(lines[stack[-1]]) >= d:
                stack.pop()
            if stack:
                parent[i] = stack[-1]
                children[stack[-1]].append(i)
                level[i] = level[stack[-1]] + 1
            else:
                roots.append(i)
            stack.append(i)
        return cls(lines, parent, children, level, roots, [tokens(l) + 1 for l in lines])

    def ancestors(self, i: int) -> list[int]:
        out = []
        p = self.parent[i]
        while p is not None:
            out.append(p)
            p = self.parent[p]
        return out

    def subtree(self, i: int) -> list[int]:
        out, todo = [], [i]
        while todo:
            j = todo.pop()
            out.append(j)
            todo.extend(self.children[j])
        return out

    def closure(self, idx: Iterable[int]) -> set[int]:
        """idx plus all their ancestors plus line 0."""
        out = {0}
        for i in idx:
            out.add(i)
            out.update(self.ancestors(i))
        return out

    def text(self, view: Iterable[int]) -> str:
        return "\n".join(self.lines[i] for i in sorted(view))

    def view_tokens(self, view: Iterable[int]) -> int:
        return tokens(self.text(view))


def render(tree: Tree, view: Iterable[int]) -> tuple[str, dict[int, int]]:
    """Render a view with dense [n] numbers on interactive lines. Returns (text, n -> line idx)."""
    out, nmap = [], {}
    for i in sorted(view):
        line = tree.lines[i]
        if i > 0 and is_interactive(line):
            n = len(nmap) + 1
            nmap[n] = i
            d = depth_of(line)
            line = f"{line[:d]}[{n}] {line[d:]}"
        out.append(line)
    return "\n".join(out), nmap


# ============================================================================ search (HDD)


class Budget(Exception):
    pass


@dataclass
class SearchResult:
    view: frozenset[int]
    calls: int
    upper_bound: bool
    removed: list[frozenset[int]] = field(default_factory=list)   # removal history, in order


def hdd(tree: Tree, start: Iterable[int], must_keep: set[int],
        oracle: Callable[[frozenset[int]], bool], max_calls: int = 50) -> SearchResult:
    """Hierarchical delta debugging. `start` must already pass. A unit is a node plus its
    (currently kept) subtree; a unit containing a must-keep line is never removed but is
    recursed into. Per level: try removing every removable unit at once; else ddmin (halve
    chunks in document order at the token midpoint, try removing the largest chunks first,
    down to single units). Then try collapsing each surviving removable unit (keep the line,
    drop its subtree) before descending. 1-minimal for a monotone oracle."""
    view = set(start)
    protected = set()
    for m in must_keep:
        protected.add(m)
        protected.update(tree.ancestors(m))
    calls = 0
    removed: list[frozenset[int]] = []

    def kept_subtree(i: int) -> list[int]:
        return [j for j in tree.subtree(i) if j in view]

    def test(drop: set[int]) -> bool:
        nonlocal calls
        if calls >= max_calls:
            raise Budget
        calls += 1
        return oracle(frozenset(view - drop))

    def try_drop(chunk: list[int]) -> bool:
        drop = set()
        for u in chunk:
            drop.update(kept_subtree(u))
        if test(drop):
            view.difference_update(drop)
            removed.append(frozenset(drop))
            return True
        return False

    def weight(chunk: list[int]) -> int:
        return sum(tree.tok[j] for u in chunk for j in kept_subtree(u))

    def split(p: list[int]) -> list[list[int]]:
        """Split a chunk (document order) at its token midpoint."""
        if len(p) < 2:
            return [p]
        half, acc = weight(p) / 2, 0
        for c, u in enumerate(p):
            acc += weight([u])
            if acc >= half:
                cut = min(max(c + 1, 1), len(p) - 1)
                return [p[:cut], p[cut:]]
        return [p[:-1], p[-1:]]

    def ddmin(parts: list[list[int]]):
        parts = [p for p in parts if p]
        while parts:
            parts.sort(key=weight, reverse=True)        # largest token chunks first
            for p in parts:
                if try_drop(p):
                    parts.remove(p)
                    break
            else:
                if all(len(p) == 1 for p in parts):
                    return                              # 1-minimal at this level
                parts = [q for p in parts for q in split(p)]

    frontier = [r for r in tree.roots if r in view]
    try:
        while frontier:
            cands = [u for u in frontier if u in view and u not in protected]
            if cands and not try_drop(cands) and len(cands) > 1:
                ddmin(split(cands))
            # collapse: keep a surviving removable line but drop everything under it
            for u in [u for u in cands if u in view]:
                below = [c for c in tree.children[u] if c in view]
                if below:
                    try_drop(below)
            frontier = [c for u in frontier if u in view for c in tree.children[u] if c in view]
        return SearchResult(frozenset(view), calls, False, removed)
    except Budget:
        return SearchResult(frozenset(view), calls, True, removed)


# ============================================================================ model oracle

SYSTEMS = [
    (
        "You are a web browser agent working on a multi-step task. You are given the overall task, "
        "the actions already taken, and an observation of the current page: a compact "
        "accessibility snapshot, one element per line as '<role> <name> <attributes>', 1 space of "
        "indentation per nesting level (a line belongs to the nearest less-indented line above "
        "it). Roles: a=link, btn=button, input=textbox, cb=checkbox, select=combobox, opt=option, "
        "tab=tab, rb=radio, sw=switch, mi=menuitem, search=searchbox, h=heading, li=listitem, "
        "ul=list, g=generic, p=paragraph; a line with no role is plain text; '@<url>' is the href "
        "of the link above it. Interactive elements are prefixed with an id '[n]'. The observation "
        "may be partial.\n\n"
        "Decide the single next action that advances the task from the current page, and choose "
        "the element to act on. Reply with ONLY a JSON object {\"id\": <n or null>, \"action\": "
        "\"click\"|\"type\"|\"select\"|\"check\"}. Use null if no element in the observation "
        "can perform the next action; never guess an id."
    ),
    (
        "Act as a browser automation agent. Below are your overall task and what has been done so "
        "far, followed by the page as a compact ARIA tree: each line is '<role> <name> "
        "<attributes>', nesting shown by one space of indentation per level; '@<url>' lines give "
        "the link target of the link above. Role codes: a link, btn button, input text box, cb "
        "checkbox, select combobox, opt option, tab tab, rb radio button, sw switch, mi menu item, "
        "search search box, h heading, li list item, g generic container, p paragraph; unlabeled "
        "lines are text. Only interactive elements carry an id like [n]; parts of the page may be "
        "missing.\n\n"
        "Work out the next step of the task and pick the element that performs it. Answer with a "
        "single JSON object: {\"id\": n, \"action\": one of click, type, select, check}. If none "
        "of the shown elements can do it, answer {\"id\": null, \"action\": null}."
    ),
    (
        "You control a web page through its accessibility tree to complete a task. The user "
        "message states the task and the actions already done, then shows the current page in "
        "compact form: one node per line ('role name attributes'), children indented one extra "
        "space under their parent, plain text lines have no role, '@url' lines are link hrefs. "
        "Abbreviations: a=link, btn=button, input=textbox, cb=checkbox, select=combobox, "
        "opt=option, rb=radio, sw=switch, mi=menuitem, search=searchbox, h=heading, li=listitem, "
        "g=generic. Each actionable node has a numeric id in brackets. The snapshot can be "
        "incomplete.\n\n"
        "Determine the one action to take next and respond with JSON only: {\"id\": <the "
        "bracketed number>, \"action\": \"click\"|\"type\"|\"select\"|\"check\"}. If the "
        "observation contains no element that can perform it, respond {\"id\": null}. Do not "
        "invent ids."
    ),
]

# (system prompt index, temperature, seed)
SEARCH_VARIANT = (0, 0.0, 0)
# At temperature 0 the seed does not change the answer, so the solvable-at-full check is one
# call of the search request itself (the search must start from a passing view anyway).
BASELINE_VARIANTS = [(0, 0.0, 0)]
# Re-check variants: two paraphrased system prompts at temperature 0, one sampled call.
RECHECK_VARIANTS = [(1, 0.0, 0), (2, 0.0, 0), (0, 0.3, 1)]
RECHECK_MIN_VARIANTS = 2
RANDOM_SEEDS = 3


def user_prompt(goal: str, view_text: str) -> str:
    # task block first so system + task form a shared prefix across all views of one step
    return f"{goal}\n\nObservation:\n{view_text}"


def parse_reply(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {"id": None, "action": None, "parse_error": True}
    try:
        d = json.loads(m.group())
    except json.JSONDecodeError:
        return {"id": None, "action": None, "parse_error": True}
    if not isinstance(d, dict):
        return {"id": None, "action": None, "parse_error": True}
    raw = d.get("id")
    n = None
    if isinstance(raw, bool):
        n = None
    elif isinstance(raw, int):
        n = raw
    elif isinstance(raw, str):
        mm = re.search(r"\d+", raw)
        n = int(mm.group()) if mm else None
    act = d.get("action")
    act = act.strip().lower() if isinstance(act, str) else None
    return {"id": n, "action": act}


def action_ok(pred: str | None, target_action: str, target_role: str) -> bool:
    if pred == target_action:
        return True
    return {pred, target_action} == {"check", "click"} and target_role in TOGGLE_ROLES


class ModelClient:
    """Cached Ollama /api/chat client. `chat` can be replaced for tests."""

    def __init__(self, model: str, cache_root: Path, num_ctx: int, chat=None, verbose=True):
        self.model = model.split(":", 1)[1] if model.startswith("ollama:") else model
        self.cache = cache_root / self.model.replace(":", "_").replace("/", "_")
        self.num_ctx = num_ctx
        self.chat = chat
        self.verbose = verbose
        self.sent = 0
        self.hits = 0

    def ask(self, system: str, prompt: str, temperature: float, seed: int,
            fresh: bool = False) -> dict:
        """fresh=True: an independent call with the same request, never answered from the
        search's cache entry (it gets its own entry, so resumed runs replay it)."""
        options = {"temperature": temperature, "seed": seed, "num_ctx": self.num_ctx,
                   "num_predict": 64}
        parts = [self.model, options, system, prompt] + (["fresh"] if fresh else [])
        key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
        path = self.cache / key[:2] / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text())
        payload = {"model": self.model, "stream": False, "think": False, "format": "json",
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": prompt}],
                   "options": options}
        chat = self.chat
        if chat is None:
            from .score import ollama_chat as chat
        t0 = time.time()
        try:
            resp = chat(payload)
            text, err = resp.get("message", {}).get("content", ""), None
        except Exception as e:
            resp, text, err = {}, "", f"{type(e).__name__}: {e}"
        rec = {"text": text, "error": err, "seconds": round(time.time() - t0, 2),
               "prompt_tokens": resp.get("prompt_eval_count"), "options": options}
        self.sent += 1
        if err is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rec))
        if self.verbose:
            print(f"    call {self.sent}: {rec['seconds']}s {text.strip()[:60]!r}"
                  f"{' ERROR ' + err if err else ''}", flush=True)
        return rec


@dataclass
class Judge:
    """Asks the model about one rendered view of one step and scores the answer."""
    client: ModelClient | None
    tree: Tree
    goal: str
    target_line: int | None
    target_action: str
    target_role: str
    fake: Callable[[frozenset[int]], bool] | None = None   # injectable oracle (tests)
    log: list = field(default_factory=list)

    def ask(self, view: frozenset[int], variant=SEARCH_VARIANT, tag="search",
            fresh: bool = False) -> dict:
        if self.fake is not None:
            ok = self.fake(view)
            ans = {"id": None, "action": None, "line": self.target_line if ok else None}
            rec = {"tag": tag, "ok": ok, **ans}
            self.log.append(rec)
            return rec
        text, nmap = render(self.tree, view)
        si, temp, seed = variant
        r = self.client.ask(SYSTEMS[si], user_prompt(self.goal, text), temp, seed, fresh)
        ans = parse_reply(r.get("text", ""))
        line = nmap.get(ans["id"]) if ans["id"] is not None else None
        ok = (self.target_line is not None and line == self.target_line
              and action_ok(ans["action"], self.target_action, self.target_role))
        rec = {"tag": tag, "ok": ok, "id": ans["id"], "action": ans["action"], "line": line,
               "invalid_id": ans["id"] is not None and line is None,
               "error": r.get("error"), "parse_error": ans.get("parse_error", False)}
        self.log.append(rec)
        return rec

    def oracle(self, view: frozenset[int]) -> bool:
        return self.ask(view)["ok"]


# ============================================================================ per-step pipeline


def recheck(judge: Judge, tree: Tree, res: SearchResult, start: frozenset[int],
            max_readds: int) -> dict:
    """Re-verify the final view: one fresh call with the exact search request (temperature 0)
    plus the RECHECK_VARIANTS. Accept when the fresh call passes and >= RECHECK_MIN_VARIANTS
    variants pass;
    otherwise re-add the most recently removed chunks and try again."""
    view = set(res.view)
    history = list(res.removed)
    rounds = []
    for _ in range(max_readds + 1):
        fv = frozenset(view)
        fresh_ok = judge.ask(fv, SEARCH_VARIANT, "recheck_fresh", fresh=True)["ok"]
        oks = [judge.ask(fv, v, "recheck")["ok"] for v in RECHECK_VARIANTS]
        rounds.append({"fresh": fresh_ok, "passes": sum(oks), "tokens": tree.view_tokens(fv)})
        if fresh_ok and sum(oks) >= RECHECK_MIN_VARIANTS:
            return {"view": fv, "stable": True, "rounds": rounds, "readded": len(rounds) - 1}
        if not history:
            break
        back = history.pop()
        view |= tree.closure(back) & set(start)
    return {"view": frozenset(view), "stable": False, "rounds": rounds,
            "readded": len(rounds) - 1}


def random_view(tree: Tree, start: frozenset[int], must: set[int], n_lines: int,
                rng: random.Random) -> frozenset[int]:
    """Must-keep closure plus random other lines (each with its ancestors) up to n_lines lines
    (line 0 not counted): the same number of lines as the floor, chosen at random."""
    view = set(tree.closure(must)) & set(start) | {0}
    pool = sorted(set(start) - view)
    rng.shuffle(pool)
    for i in pool:
        add = {i, *tree.ancestors(i)} - view
        if len(view) - 1 + len(add) <= n_lines:
            view |= add
    return frozenset(view)


def floor_for(judge: Judge, tree: Tree, start: frozenset[int], must: set[int], kind: str,
              a, seed_key: str) -> dict:
    res = hdd(tree, start, must, judge.oracle, a.max_calls)
    out = {"search_calls": res.calls, "upper_bound": res.upper_bound,
           "search_tokens": tree.view_tokens(res.view), "search_lines": len(res.view) - 1}
    view = res.view
    if a.recheck:
        rc = recheck(judge, tree, res, start, a.max_readds)
        view = rc["view"]
        out.update(stable=rc["stable"], stability=rc["rounds"], readded=rc["readded"],
                   fresh_ok=rc["rounds"][0]["fresh"])
    out["view"] = sorted(view)
    out["lines"] = len(view) - 1
    out["tokens"] = tree.view_tokens(view)
    tl = judge.target_line
    # null control: the must-keep closure only (target line for F_all; every interactive line
    # for F_ctx). A high pass rate means the goal is solvable without any page context.
    null_view = frozenset(tree.closure(must) & set(start))
    r = judge.ask(null_view, SEARCH_VARIANT, "control_null")
    out["control_null"] = {"ok": r["ok"], "id": r.get("id"), "tokens": tree.view_tokens(null_view),
                           "lines": len(null_view) - 1}
    # no-target control: the floor without the target subtree; any id is a hallucination.
    no_target = frozenset(set(view) - set(tree.subtree(tl)))
    r = judge.ask(no_target, SEARCH_VARIANT, "control_notarget")
    out["control_notarget"] = {"id": r.get("id"), "hallucinated": r.get("id") is not None,
                               "invalid_id": r.get("invalid_id", False)}
    # random ablation: same number of lines as the floor, random choice, several seeds.
    rng = random.Random(f"{seed_key}:{kind}")
    rand_ok, rand_same = [], 0
    for _ in range(RANDOM_SEEDS):
        rv = random_view(tree, start, must, out["lines"], rng)
        rand_same += rv == frozenset(view)
        rand_ok.append(judge.ask(rv, SEARCH_VARIANT, "control_random")["ok"])
    out["control_random_pass"] = sum(rand_ok) / RANDOM_SEEDS
    out["control_random_identical"] = rand_same
    return out


def _norm(s: str, host: str) -> str:
    s = s.strip()
    if s.startswith("@"):
        s = "@" + short_url(s[1:], host)
    return s


def method_line_set(content: str, host: str) -> set[str]:
    from .score import _INSERT_PREFIX, _PROTOCOL_LINE
    out = set()
    for raw in content.splitlines():
        if _PROTOCOL_LINE.match(raw.strip()) or raw.startswith("# page "):
            continue
        s = _INSERT_PREFIX.sub("", raw)
        if LINE.match(s):
            s = compact(s, host, "short")
        s = _norm(s, host)
        if s:
            out.add(s)
    return out


def coverage(tree: Tree, view: Iterable[int], task_dir: Path, i: int, host: str,
             floor_tokens: int) -> dict:
    from .represent import METHODS
    lines = [_norm(tree.lines[j], host) for j in sorted(view) if j > 0]
    out = {}
    for m, fn in METHODS.items():
        if m in COVERAGE_METHODS_SKIP:
            continue
        try:
            o = fn(task_dir, i)
        except FileNotFoundError:
            continue
        have = method_line_set(o.content, host)
        cov = sum(l in have for l in lines) / len(lines) if lines else 1.0
        out[m] = {"coverage": round(cov, 4), "tokens": o.tokens,
                  "efficiency": round(floor_tokens / o.tokens, 4) if cov == 1.0 and o.tokens else None}
    return out


def _targets_mod():
    from . import floor_targets
    return floor_targets


def eligible(dataset: Path, tasks: list[str] | None = None) -> list[tuple[str, int]]:
    ft = _targets_mod()
    out = []
    for (task, k) in sorted(ft.TARGETS):
        if (task, k) in ft.EXCLUDED or k < 1:
            continue
        if tasks and task not in tasks:
            continue
        td = dataset / task
        if (td / f"step_{k - 1:02d}" / "aria.txt").exists() and (td / "meta.json").exists():
            out.append((task, k))
    return out


def step_info(dataset: Path, task: str, k: int) -> dict:
    meta = json.loads((dataset / task / "meta.json").read_text())
    steps = {s["step"]: s for s in meta["steps"]}
    ft = _targets_mod()
    t = ft.TARGETS[(task, k)]
    prev, cur = steps.get(k - 1, {}), steps.get(k, {})
    from .floor_goals import GOAL_VERSION, goal_text
    return {"task": task, "k": k, "i": k - 1, "goal": goal_text(task, k),
            "instruction": cur.get("action", ""), "goal_version": GOAL_VERSION,
            "action": t.action, "role": t.role,
            "navigation": (prev.get("url") or "") != (cur.get("url") or ""),
            "positional": (task, k) in getattr(ft, "POSITIONAL", ()),
            "url": prev.get("url") or ""}


def stratified(steps: list[tuple[str, int]], info: dict, n: int = 40) -> list[tuple[str, int]]:
    """Deterministic round-robin over tasks; within a task pick the step whose stratum
    (navigation?, action class) is least represented so far, ties by step index."""
    by_task: dict[str, list[int]] = defaultdict(list)
    for t, k in steps:
        by_task[t].append(k)
    for t in by_task:
        by_task[t].sort()
    counts: dict = defaultdict(int)
    chosen: list[tuple[str, int]] = []
    while len(chosen) < n and any(by_task.values()):
        for t in sorted(by_task):
            if len(chosen) >= n or not by_task[t]:
                continue
            ks = by_task[t]
            strat = lambda k: (info[(t, k)]["navigation"], info[(t, k)]["action"])
            # spread positions too: prefer steps far from already-chosen ones in this task
            picked = [c for (tt, c) in chosen if tt == t]
            k = min(ks, key=lambda k: (counts[strat(k)],
                                       -min((abs(k - c) for c in picked), default=99), k))
            ks.remove(k)
            counts[strat(k)] += 1
            chosen.append((t, k))
    return chosen


def run_step(dataset: Path, task: str, k: int, a, client: ModelClient | None,
             fake: Callable | None = None, out_dir: Path | None = None,
             floors: list[str] | None = None) -> dict:
    """Baseline (solvable at full view?) plus the floors in `floors` (default a.floors)."""
    floors = a.floors if floors is None else floors
    from .represent import METHODS, _compact_snap, _hosts
    ft = _targets_mod()
    t = ft.TARGETS[(task, k)]
    td = dataset / task
    info = step_info(dataset, task, k)
    i = k - 1
    host = _hosts(td).get(i, "")
    full_text = _compact_snap(td, i, "aria.txt", "short")
    rec = dict(info)
    rec["model"] = client.model if client else "fake"
    rec["compact_tokens"] = tokens(full_text)
    rec["start"] = "full"
    text = full_text
    if rec["compact_tokens"] > a.max_start_tokens:
        text = _compact_snap(td, i, "aria_viewport.txt", "short")
        rec["start"] = "viewport"
    lines = text.splitlines()
    tree = Tree.build(lines)
    tl = ft.find_target_line(lines, t)
    rec["start_tokens"] = tokens(text)
    for m in ("full_aria", "compact_aria", "viewport_aria"):
        rec[f"{m}_tokens"] = METHODS[m](td, i).tokens
    if tl is None:
        rec["status"] = "target_not_found" if rec["start"] == "full" else "target_not_in_viewport"
        return rec
    if rec["start_tokens"] > a.num_ctx - 1500:
        rec["status"] = "too_large"
        return rec
    rec["target_line"] = tl
    if not is_interactive(lines[tl]):
        rec["status"] = "target_not_numbered"     # model could never name it by [n]
        return rec
    rec["target_text"] = lines[tl].strip()
    judge = Judge(client, tree, info["goal"], tl, t.action, t.role, fake)
    start = frozenset(range(len(lines)))
    base = [judge.ask(start, v, "baseline") for v in BASELINE_VARIANTS]
    rec["baseline_passes"] = sum(r["ok"] for r in base)
    rec["baseline_answers"] = [{"id": r.get("id"), "action": r.get("action"), "line": r.get("line")}
                               for r in base]
    if rec["baseline_passes"] < len(BASELINE_VARIANTS):
        rec["status"] = "unsolvable_at_full"
        rec["calls"] = len(judge.log)
        return rec
    rec["status"] = "ok"
    must_all = {tl}
    target_only = tree.closure(must_all)
    rec["target_only_tokens"] = tree.view_tokens(target_only)
    musts = {"all": must_all,
             "ctx": must_all | {j for j in range(1, len(lines)) if is_interactive(lines[j])}}
    for kind in floors:
        f = floor_for(judge, tree, start, musts[kind], kind, a, f"{task}:{k}")
        ftoks = f["tokens"]
        for m in ("full_aria", "compact_aria", "viewport_aria"):
            f[f"ratio_{m}"] = round(ftoks / rec[f"{m}_tokens"], 4) if rec[f"{m}_tokens"] else None
        f["coverage"] = coverage(tree, f["view"], td, i, host, ftoks)
        if out_dir is not None:
            (out_dir / f"{task}_s{i}_{kind}.txt").write_text(tree.text(f["view"]) + "\n")
        rec[f"F_{kind}"] = f
    rec["calls"] = len(judge.log)
    return rec


# ============================================================================ report


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _fmt(x, f="{:.3f}"):
    return "n/a" if x is None else f.format(x)


def _pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))]


def _rate(n, d):
    return f"{n}/{d} ({n / d:.0%})" if d else "n/a"


def write_report(rows: list[dict], path: Path, model: str | None = None) -> str:
    ok = [r for r in rows if r.get("status") == "ok"]
    st = defaultdict(int)
    for r in rows:
        st[r.get("status")] += 1
    tested = [r for r in rows if "baseline_passes" in r]
    L = ["# Perception floor report", ""]
    L.append(f"Steps: {len(rows)}; model: {model or (rows[0].get('model') if rows else 'n/a')}; "
             f"goals: {rows[0].get('goal_version') if rows else 'n/a'} (one task-level goal per "
             "task plus a plain-language history of the actions already taken; see "
             "floor_goals.py). Status counts: "
             + ", ".join(f"{k}={v}" for k, v in sorted(st.items())) + ".")
    L.append("")
    L.append(f"Solvable at full view (the search request at the start view picks the target): "
             f"{_rate(len(ok), len(tested))}. Unsolvable steps are reported, not searched.")
    L.append("")
    L.append("F_all keeps only the page line and the target with its ancestors as must-keep; "
             "F_ctx additionally keeps every interactive line. Tokens are o200k_base on the "
             "unnumbered compact text. Ratios are floor tokens / method tokens at step k-1 "
             "(full_aria = raw Playwright ARIA snapshot, compact_aria = visorbench.compact).")
    L.append("")
    floors = [k for k in ("all", "ctx") if any(f"F_{k}" in r for r in ok)]
    L += ["## Floor size", "",
          "| floor | n | median tok | p90 tok | median lines | p90 lines | median / full_aria "
          "| p90 / full_aria | median / compact_aria | p90 / compact_aria | upper-bound |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in floors:
        fs = [r[f"F_{k}"] for r in ok if f"F_{k}" in r]
        g = lambda key: [f[key] for f in fs]
        L.append(f"| F_{k} | {len(fs)} | {_fmt(_med(g('tokens')), '{:.0f}')} "
                 f"| {_fmt(_pct(g('tokens'), .9), '{:.0f}')} "
                 f"| {_fmt(_med(g('lines')), '{:.0f}')} | {_fmt(_pct(g('lines'), .9), '{:.0f}')} "
                 f"| {_fmt(_med(g('ratio_full_aria')))} | {_fmt(_pct(g('ratio_full_aria'), .9))} "
                 f"| {_fmt(_med(g('ratio_compact_aria')))} "
                 f"| {_fmt(_pct(g('ratio_compact_aria'), .9))} "
                 f"| {sum(f['upper_bound'] for f in fs)} |")
    L += ["", "## Validity controls", "",
          "- re-check: the final view is asked again with a fresh call of the exact search request "
          f"(temperature 0) and {len(RECHECK_VARIANTS)} prompt/sampling variants; stable = fresh "
          f"passes and >={RECHECK_MIN_VARIANTS}/{len(RECHECK_VARIANTS)}.",
          "- null control: only the must-keep closure (F_all: the target line; F_ctx: every "
          "interactive line, no content). Pass = the model still picks the target.",
          "- random ablation: the same number of lines as the floor, chosen at random around the "
          f"must-keep closure, {RANDOM_SEEDS} seeds. Pass rate is the mean over seeds and steps.",
          "- no-target: the floor minus the target; any id answered is a hallucination.", "",
          "| floor | n | fresh re-check pass | stable | null-control pass | random-ablation pass "
          "| random pass where null fails | no-target halluc. |",
          "|---|---|---|---|---|---|---|---|"]
    for k in floors:
        fs = [r[f"F_{k}"] for r in ok if f"F_{k}" in r]
        stab = [f.get("stable") for f in fs if "stable" in f]
        fresh = [f.get("fresh_ok") for f in fs if "fresh_ok" in f]
        nul = [f["control_null"]["ok"] for f in fs]
        rnd = [f["control_random_pass"] for f in fs]
        rnd_ctx = [f["control_random_pass"] for f in fs if not f["control_null"]["ok"]]
        L.append(f"| F_{k} | {len(fs)} | {_rate(sum(fresh), len(fresh))} "
                 f"| {_rate(sum(stab), len(stab))} | {_rate(sum(nul), len(nul))} "
                 f"| {_fmt(statistics.mean(rnd) if rnd else None, '{:.1%}')} "
                 f"| {_fmt(statistics.mean(rnd_ctx) if rnd_ctx else None, '{:.1%}')} "
                 f"(n={len(rnd_ctx)}) "
                 f"| {_rate(sum(f['control_notarget']['hallucinated'] for f in fs), len(fs))} |")
    for k in floors:
        fs = [(r, r[f"F_{k}"]) for r in ok if f"F_{k}" in r]
        nul = [f["control_null"]["ok"] for _, f in fs]
        if nul and sum(nul) / len(nul) >= 0.9:
            L += ["", f"Note: F_{k}'s null view passes on {sum(nul)}/{len(nul)} steps, so the floor "
                  "is mostly the must-keep closure itself and the random control at the same size "
                  "is the same view. Such a floor says the model acts on the only candidate it is "
                  "shown, not which page content it needs."]
    if "ctx" in floors:
        fs = [(r, r["F_ctx"]) for r in ok if "F_ctx" in r]
        extra = [f["tokens"] - f["control_null"]["tokens"] for _, f in fs]
        share = [(f["tokens"] - f["control_null"]["tokens"])
                 / (r["start_tokens"] - f["control_null"]["tokens"])
                 for r, f in fs if r["start_tokens"] > f["control_null"]["tokens"]]
        need = [(r, f) for r, f in fs if not f["control_null"]["ok"]]
        L += ["", "F_ctx context beyond the interactive skeleton: median "
              f"{_fmt(_med(extra), '{:.0f}')} tokens kept (p90 {_fmt(_pct(extra, .9), '{:.0f}')}); "
              f"median share of the non-interactive content kept {_fmt(_med(share), '{:.1%}')} "
              f"(p90 {_fmt(_pct(share, .9), '{:.1%}')}). Steps where content is needed (null "
              f"fails): {len(need)}/{len(fs)}; on those, median F_ctx / compact_aria "
              f"{_fmt(_med([f['ratio_compact_aria'] for _, f in need]))} and median content "
              f"tokens kept {_fmt(_med([f['tokens'] - f['control_null']['tokens'] for _, f in need]), '{:.0f}')}."]
    to = [r.get("target_only_tokens") for r in ok]
    L += ["", f"Median target-only tokens (page line + target + ancestors): {_fmt(_med(to), '{:.0f}')}.",
          ""]

    L += ["## By task", "", "| task | steps | solvable | " + " | ".join(
        f"F_{k} median tok | F_{k} median / compact" for k in floors) + " |",
        "|---|---|---|" + "---|---|" * len(floors)]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    for t in sorted(by_task):
        rs = by_task[t]
        oks = [r for r in rs if r.get("status") == "ok"]
        cells = []
        for k in floors:
            fs = [r[f"F_{k}"] for r in oks if f"F_{k}" in r]
            cells += [_fmt(_med([f["tokens"] for f in fs]), "{:.0f}"),
                      _fmt(_med([f["ratio_compact_aria"] for f in fs]))]
        L.append(f"| {t} | {len(rs)} | {len(oks)} | " + " | ".join(cells) + " |")
    L.append("")

    for k in floors:
        fs = [(r, r[f"F_{k}"]) for r in ok if f"F_{k}" in r]
        methods = sorted({m for _, f in fs for m in f["coverage"]})
        L += [f"## Method coverage of F_{k}", "",
              "Coverage = share of floor lines whose text appears in the method's content "
              "(delta methods: anywhere in the history, so an upper bound). Efficiency = floor "
              "tokens / method tokens, over steps where coverage is 100%.", "",
              "| method | mean coverage | steps at 100% | median efficiency |", "|---|---|---|---|"]
        for m in methods:
            cs = [f["coverage"][m] for _, f in fs if m in f["coverage"]]
            full = [c for c in cs if c["coverage"] == 1.0]
            L.append(f"| {m} | {_fmt(statistics.mean(c['coverage'] for c in cs), '{:.1%}')} "
                     f"| {len(full)}/{len(cs)} | {_fmt(_med([c['efficiency'] for c in full]))} |")
        L.append("")

    def breakdown(title, keyf):
        L.extend([f"## By {title}", "", "| group | n | " + " | ".join(
            f"F_{k} median tokens | F_{k} median / compact_aria" for k in floors) + " |",
            "|---|---|" + "---|---|" * len(floors)])
        groups = defaultdict(list)
        for r in ok:
            groups[keyf(r)].append(r)
        for g in sorted(groups, key=str):
            rs = groups[g]
            cells = []
            for k in floors:
                fs = [r[f"F_{k}"] for r in rs if f"F_{k}" in r]
                cells += [_fmt(_med([f["tokens"] for f in fs]), "{:.0f}"),
                          _fmt(_med([f["ratio_compact_aria"] for f in fs]))]
            L.append(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
        L.append("")

    breakdown("step type", lambda r: "navigation" if r["navigation"] else "in-page")
    breakdown("action class", lambda r: r["action"])
    breakdown("target uniqueness (positional = one of several same-name lines; pass needs "
              "the exact line)", lambda r: "positional" if r.get("positional") else "unique-name")

    L += ["## Steps", "", "| task | k | status | start | baseline | " + " | ".join(
        f"F_{k} tok | F_{k} calls | F_{k} flags" for k in floors) + " |",
        "|---|---|---|---|---|" + "---|---|---|" * len(floors)]
    for r in sorted(rows, key=lambda r: (r["task"], r["k"])):
        cells = []
        for k in floors:
            f = r.get(f"F_{k}")
            if not f:
                cells += ["", "", ""]
                continue
            flags = [x for x, on in (("upper_bound", f["upper_bound"]),
                                     ("unstable", f.get("stable") is False),
                                     ("null_pass", f["control_null"]["ok"]),
                                     (f"rand={f['control_random_pass']:.2f}", True),
                                     ("halluc", f["control_notarget"]["hallucinated"])) if on]
            cells += [str(f["tokens"]), str(f["search_calls"]), ",".join(flags)]
        L.append(f"| {r['task']} | {r['k']} | {r.get('status')} | {r.get('start')} "
                 f"| {r.get('baseline_passes', '')} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    path.write_text(text)
    return text


def load_rows(path: Path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["task"], r["k"])] = r
    return rows


def save_rows(path: Path, rows: dict) -> None:
    path.write_text("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)))


# ---------------------------------------------------------------- per-(task, step, floor) state
#
# Done-state lives in one file per (task, step, part), part in {base, all, ctx}:
#   results/floor/state/<task>__<k>__base.json   step info + baseline (solvable at full view?)
#   results/floor/state/<task>__<k>__<floor>.json  one floor's search, recheck and controls
# A part counts as done only if its goal_version matches the current goals, so a run of one
# floor never marks the other floor done, and results from older prompts are never reused.
# steps.jsonl is a merged view rebuilt from the state files.

FLOOR_PARTS = ("all", "ctx")


def _state_path(state: Path, task: str, k: int, part: str) -> Path:
    return state / f"{task}__{k}__{part}.json"


def _goal_version() -> str:
    from .floor_goals import GOAL_VERSION
    return GOAL_VERSION


def state_done(state: Path, task: str, k: int, part: str) -> bool:
    p = _state_path(state, task, k, part)
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("goal_version") == _goal_version()
    except json.JSONDecodeError:
        return False


def write_state(state: Path, rec: dict) -> None:
    state.mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in rec.items() if not (k.startswith("F_") and k[2:] in FLOOR_PARTS)}
    _state_path(state, rec["task"], rec["k"], "base").write_text(json.dumps(base))
    for part in FLOOR_PARTS:
        if f"F_{part}" in rec:
            body = {"task": rec["task"], "k": rec["k"], "goal_version": rec.get("goal_version"),
                    f"F_{part}": rec[f"F_{part}"]}
            _state_path(state, rec["task"], rec["k"], part).write_text(json.dumps(body))


def merge_state(state: Path) -> dict:
    """(task, k) -> merged row from the base and floor files of the current goal version."""
    rows: dict = {}
    if not state.exists():
        return rows
    gv = _goal_version()
    for p in sorted(state.glob("*__base.json")):
        r = json.loads(p.read_text())
        if r.get("goal_version") == gv:
            rows[(r["task"], r["k"])] = r
    for part in FLOOR_PARTS:
        for p in sorted(state.glob(f"*__{part}.json")):
            r = json.loads(p.read_text())
            key = (r["task"], r["k"])
            if r.get("goal_version") == gv and key in rows:
                rows[key][f"F_{part}"] = r[f"F_{part}"]
    return rows


def import_rows(state: Path, steps_path: Path) -> int:
    """Split rows of an older merged steps.jsonl into per-floor state files, keeping only rows
    whose goal_version matches the current goals (rows without one predate task-level goals)."""
    n = 0
    for (task, k), r in load_rows(steps_path).items():
        if r.get("goal_version") != _goal_version():
            continue
        if any(not state_done(state, task, k, p) for p in ("base", *FLOOR_PARTS)):
            write_state(state, r)
            n += 1
    return n


# ============================================================================ CLI


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Perception floor: minimal observation for the next action.")
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tasks", help="comma-separated task names")
    ap.add_argument("--steps-file", type=Path, help="file of 'task:k' lines")
    ap.add_argument("--phase", choices=["A", "B", "all"], default="all",
                    help="A = stratified 40 steps, B = the rest, all = every eligible step")
    ap.add_argument("--max-calls", type=int, default=50, help="search calls per floor")
    ap.add_argument("--recheck", action=argparse.BooleanOptionalAction, default=True,
                    help="re-ask the final view 5 ways (default on)")
    ap.add_argument("--max-readds", type=int, default=4, help="recheck: max chunk re-additions")
    ap.add_argument("--floors", default="all,ctx")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--max-start-tokens", type=int, default=12000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute parts already done")
    ap.add_argument("--baseline-only", action="store_true",
                    help="only the solvable-at-full-view check (no floor search)")
    ap.add_argument("--heldout", action="store_true",
                    help="use the held-out ho_* tasks: registers their targets and goals "
                         "(floor_targets_heldout, floor_goals_heldout); use with --out results/heldout")
    a = ap.parse_args(argv)
    if a.heldout:
        from .floor_goals_heldout import register as register_goals
        from .floor_targets_heldout import register as register_targets
        register_targets()
        register_goals()
    a.floors = [f.strip() for f in a.floors.split(",") if f.strip()]
    if any(f not in ("all", "ctx") for f in a.floors):
        ap.error("--floors must be a subset of all,ctx")

    out_dir = a.out / "floor"
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_path = out_dir / "steps.jsonl"
    report_path = a.out / "floor_report.md"
    state = out_dir / "state"
    import_rows(state, steps_path)
    rows = merge_state(state)
    if a.report_only:
        save_rows(steps_path, rows)
        write_report(list(rows.values()), report_path)
        print(f"wrote {report_path} ({len(rows)} steps)")
        return

    tasks = [t.strip() for t in a.tasks.split(",")] if a.tasks else None
    if a.heldout and tasks is None:
        from .tasks_heldout import HELDOUT_TASKS
        tasks = [t.name for t in HELDOUT_TASKS]
    elig = eligible(a.dataset, tasks)
    if a.steps_file:
        want = set()
        for line in a.steps_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                t, k = line.rsplit(":", 1)
                want.add((t.strip(), int(k)))
        elig = [s for s in elig if s in want]
    info = {s: step_info(a.dataset, *s) for s in elig}
    if a.phase != "all":
        all_elig = eligible(a.dataset, None)
        all_info = {s: info.get(s) or step_info(a.dataset, *s) for s in all_elig}
        phase_a = set(stratified(all_elig, all_info, 40))
        elig = [s for s in elig if (s in phase_a) == (a.phase == "A")]

    nf = len(a.floors)
    per_floor_max = a.max_calls + (1 + len(RECHECK_VARIANTS)) * (1 + a.max_readds) * a.recheck + 2 + RANDOM_SEEDS
    per_floor_typ = a.max_calls + (1 + len(RECHECK_VARIANTS)) * a.recheck + 2 + RANDOM_SEEDS
    if a.dry_run:
        from .represent import _compact_snap
        print(f"{len(elig)} eligible steps (phase {a.phase}); floors {a.floors}")
        n_view = 0
        for s in elig:
            r = info[s]
            ct = tokens(_compact_snap(a.dataset / s[0], s[1] - 1, "aria.txt", "short"))
            start = "viewport" if ct > a.max_start_tokens else "full"
            n_view += start == "viewport"
            fl = [f for f in a.floors if state_done(state, *s, f)]
            done = f" [done: {','.join(fl)}]" if fl and not a.force else ""
            print(f"  {s[0]}:{s[1]}  {r['action']:6s} {'nav ' if r['navigation'] else 'page'} "
                  f"compact={ct:>6,} start={start}  step={r['instruction']!r}{done}")
        todo = [s for s in elig if a.force or any(not state_done(state, *s, f) for f in a.floors)]
        print(f"{n_view} steps start from the viewport snapshot (> {a.max_start_tokens:,} tokens)")
        print(f"estimated model calls for {len(todo)} steps to run: "
              f"<= {len(todo) * (len(BASELINE_VARIANTS) + nf * per_floor_typ):,} with stable rechecks "
              f"({len(BASELINE_VARIANTS)} baseline + {nf} x [{a.max_calls} search + {(1 + len(RECHECK_VARIANTS)) * a.recheck} recheck + "
              f"{2 + RANDOM_SEEDS} controls]); "
              f"worst case {len(todo) * (len(BASELINE_VARIANTS) + nf * per_floor_max):,} with {a.max_readds} re-adds; "
              "actual search usually stops below --max-calls, cached calls are free")
        return

    client = ModelClient(a.model, a.out / "floor_cache", a.num_ctx)
    for n, (task, k) in enumerate(elig, 1):
        todo = [f for f in a.floors if a.force or not state_done(state, task, k, f)]
        base_done = state_done(state, task, k, "base") and not a.force
        if a.baseline_only:
            todo = []
            if base_done:
                continue
        elif not todo:
            continue
        if base_done:
            b = json.loads(_state_path(state, task, k, "base").read_text())
            if b.get("status") != "ok":
                continue                      # unsolvable at full view etc.: reported, not searched
        print(f"[{n}/{len(elig)}] {task}:{k} {info[(task, k)]['instruction']!r} floors={todo}",
              flush=True)
        t0 = time.time()
        rec = run_step(a.dataset, task, k, a, client, out_dir=out_dir, floors=todo)
        rec["seconds"] = round(time.time() - t0, 1)
        write_state(state, rec)
        summ = " ".join(f"F_{f}={rec[f'F_{f}']['tokens']}tok" for f in todo if f"F_{f}" in rec)
        print(f"  -> {rec['status']} {summ} ({rec['seconds']}s, {client.sent} sent, "
              f"{client.hits} cached)", flush=True)
    rows = merge_state(state)
    save_rows(steps_path, rows)
    write_report(list(rows.values()), report_path, client.model)
    print(f"wrote {steps_path} and {report_path}")


if __name__ == "__main__":
    main()
