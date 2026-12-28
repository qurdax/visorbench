"""E2: score change predictions against the real page changes ("surprises").

Protocol under test: before acting, the agent predicts what will change. The environment then
replies "✓" if everything was predicted, or sends ONLY the unpredicted change units.

Ground truth for step i is the line diff between compact(step i-1) and compact(step i). Contiguous
diff ops (separated by at most --merge-gap unchanged lines) form one CHANGE UNIT. A URL change adds
a "navigation" unit. If the delta is no cheaper than the new snapshot (new page), the whole
snapshot is one "keyframe" unit.

Scorers:
  lexical (model-free): a unit is covered if a predicted phrase shares enough distinctive content
      tokens with the unit's text (see `phrase_covers`). Navigation units are covered if the
      prediction says navigates=true and new_url's path (and fragment, if given) matches.
  judge (optional, --judge ollama:MODEL): one LLM call per step returns the covered unit numbers.

Cost per step = prediction output tokens + residual (sum of uncovered units' tokens, or 2 for
"✓"), compared with the compact delta (measure.observation) and the full compact snapshot.
Reads results/e2_predictions.jsonl (from predict.py); writes results/e2_report.md, results/e2.json.
"""
import argparse
import difflib
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from .compact import ROLE, compact
from .measure import observation, tokens

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results"
CHECK_TOKENS = 2           # cost of replying "✓"
JUDGE_UNIT_TOKENS = 300    # per-unit truncation in the judge prompt
JUDGE_MAX_UNITS = 40
JUDGE_NUM_CTX = 32768     # same as predict.py/score.py, so Ollama does not reload the model

STOP = set("""a an the of to in on at for from by with and or but is are be been being was were it
its this that these those as into onto than then there here will would should can could may might
shall do does did done has have had not no yes new now after before when while page shows show
showing shown appears appear displays display displayed becomes become updated update updates
changes change changed gets get got still also only just which who what where all any each some
more most item element text label value one via""".split())
# Role words that say nothing about WHICH element changed. Dropped from predicted phrases; in
# snapshot lines the leading compact role token is dropped instead (so "Dropdown List" keeps "list").
GENERIC = {"a", "li", "btn", "link", "button", "element", "text", "label", "field", "icon",
           "image", "img", "heading", "section", "g", "generic", "listitem", "paragraph", "url"}
ROLE_ABBR = {v for v in ROLE.values() if v}
ATTR_NOISE = re.compile(r"\[(?:level|ref)=[^\]]*\]")
WORD = re.compile(r"[^\W_]+", re.UNICODE)
# Padding phrases that predict no change ("footer remains unchanged"); they never cover a unit.
NOOP = re.compile(r"\b(remains?|remaining|unchanged|stays?|staying|same|no change|not change|"
                  r"unaffected|persists?)\b", re.I)


def real_phrases(pred: dict | None) -> list[str]:
    return [str(p) for p in (pred or {}).get("changes") or [] if not NOOP.search(str(p))]

DECISION_RULE = ("Pre-registered decision rule: if >= 60% of change units are predicted (lexical "
                 "scorer) the hypothesis has a strong signal; if < 30% it fails; in between it is "
                 "inconclusive.")


# --- ground truth ----------------------------------------------------------------------------

def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("xes", "ses", "ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _words(text: str, drop: set[str]) -> set[str]:
    out = set()
    for w in WORD.findall(text.casefold()):
        if w in STOP or w in drop or (len(w) == 1 and not w.isdigit()):
            continue
        out.add(stem(w))
    return out


# Tiny state-word synonym map (phrase side -> snapshot attribute word).
SYNONYM = {"check": "checked", "tick": "checked", "ticked": "checked", "marked": "checked",
           "uncheck": "unchecked", "unticked": "unchecked", "expand": "expanded",
           "collapse": "collapsed", "disable": "disabled", "enable": "enabled"}


def phrase_tokens(text: str) -> set[str]:
    return {SYNONYM.get(w, w) for w in _words(text, GENERIC)}


def snap_tokens(text: str) -> set[str]:
    """Content tokens of compact snapshot lines: leading role token and level/ref attrs dropped."""
    out = set()
    for line in text.splitlines():
        line = ATTR_NOISE.sub(" ", line.strip())
        first, _, rest = line.partition(" ")
        if first in ROLE_ABBR:
            line = rest
        out |= _words(line, {"url"})
    return out


def is_num(w: str) -> bool:
    return w.isdigit()


def url_key(u: str | None) -> tuple[str, str]:
    p = urlsplit(u or "")
    return (p.path.rstrip("/") or "/"), p.fragment.strip("/")


def depth(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def subtrees(lines: list[str]) -> list[tuple[int, int]]:
    """Split an inserted/deleted block into top-level subtrees (a min-depth line plus its deeper
    followers). Consecutive childless top-level lines (e.g. 'b "1"' + 'item left') stay together."""
    if not lines:
        return []
    d0 = min(depth(x) for x in lines)
    starts = [k for k, x in enumerate(lines) if depth(x) == d0] or [0]
    if starts[0] != 0:
        starts.insert(0, 0)
    spans = [(s, e) for s, e in zip(starts, starts[1:] + [len(lines)])]
    out = []
    for s_, e_ in spans:
        leaf = e_ - s_ == 1
        if out and leaf and out[-1][2]:
            out[-1] = (out[-1][0], e_, True)
        else:
            out.append((s_, e_, leaf))
    return [(s_, e_) for s_, e_, _ in out]


def split_replace(a: list[str], b: list[str], op: tuple, ctx: list[str]) -> list[dict]:
    """Split a replace op into one unit per top-level subtree of the new lines. Each removed line
    goes with the new chunk holding its most similar line (ratio >= 0.6); leftovers form a
    deletion unit. The '-i1:i2' reference is charged once, to the first unit that removes lines."""
    _, i1, i2, j1, j2 = op
    new, old = b[j1:j2], a[i1:i2]
    spans = subtrees(new)
    if len(spans) <= 1:
        return [{"kind": "diff", "added": "\n".join(new), "removed": "\n".join(old),
                 "context": "\n".join(ctx),
                 "tokens": tokens("\n".join([f"-{i1}:{i2}"] + [f"+{i1} {x}" for x in new]))}]
    owner = [-1] * len(old)
    for k, x in enumerate(old):
        best, best_r = -1, 0.6
        for c, (lo, hi) in enumerate(spans):
            for y in new[lo:hi]:
                r = difflib.SequenceMatcher(None, x.strip(), y.strip()).ratio()
                if r > best_r:
                    best, best_r = c, r
        owner[k] = best
    units, charged = [], False
    chunks = [(new[lo:hi], [x for x, o in zip(old, owner) if o == c]) for c, (lo, hi) in enumerate(spans)]
    left = [x for x, o in zip(old, owner) if o == -1]
    if left:   # unmatched removals first, so they carry the '-i1:i2' reference cost
        chunks.insert(0, ([], left))
    for added, removed in chunks:
        ops = [f"+{i1} {x}" for x in added]
        if removed and not charged:
            ops.insert(0, f"-{i1}:{i2}")
            charged = True
        units.append({"kind": "diff", "added": "\n".join(added), "removed": "\n".join(removed),
                      "context": "\n".join(ctx), "tokens": tokens("\n".join(ops))})
    return units


def change_units(prev: str, cur: str, prev_url: str, cur_url: str, merge_gap: int) -> dict:
    a, b = prev.splitlines(), cur.splitlines()
    kind, obs = observation(prev, cur)
    units = []
    if prev_url != cur_url:
        line = f"@url {cur_url}"
        units.append({"kind": "navigation", "added": line, "removed": "", "tokens": tokens(line)})
    if kind == "keyframe":
        units.append({"kind": "keyframe", "added": cur, "removed": "", "tokens": tokens(cur)})
    else:
        groups, last_end = [], None
        for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op[0] == "equal":
                continue
            if groups and op[1] - last_end <= merge_gap:
                groups[-1].append(op)
            else:
                groups.append([op])
            last_end = op[2]
        for g in groups:
            ctx = a[max(g[0][1] - 1, 0):g[0][1]] + a[g[-1][2]:g[-1][2] + 1]
            if len(g) == 1 and g[0][0] in ("insert", "delete"):
                tag, i1, i2, j1, j2 = g[0]
                lines = b[j1:j2] if tag == "insert" else a[i1:i2]
                for lo, hi in subtrees(lines):
                    chunk = lines[lo:hi]
                    if tag == "insert":
                        ops = [f"+{i1} {x}" for x in chunk]
                        added, removed = chunk, []
                    else:
                        ops = [f"-{i1 + lo}:{i1 + hi}"]
                        added, removed = [], chunk
                    near = lines[max(lo - 1, 0):lo] + lines[hi:hi + 1]
                    units.append({"kind": "diff", "added": "\n".join(added),
                                  "removed": "\n".join(removed),
                                  "context": "\n".join(ctx + near), "tokens": tokens("\n".join(ops))})
                continue
            if len(g) == 1 and g[0][0] == "replace":
                units += split_replace(a, b, g[0], ctx)
                continue
            added, removed, ops = [], [], []
            for tag, i1, i2, j1, j2 in g:
                if tag in ("delete", "replace"):
                    removed += a[i1:i2]
                    ops.append(f"-{i1}:{i2}")
                if tag in ("insert", "replace"):
                    added += b[j1:j2]
                    ops.extend(f"+{i1} {line}" for line in b[j1:j2])
            units.append({"kind": "diff", "added": "\n".join(added), "removed": "\n".join(removed),
                          "context": "\n".join(ctx), "tokens": tokens("\n".join(ops))})
    return {"obs_kind": kind, "delta_tokens": tokens(obs), "full_tokens": tokens(cur),
            "units": units}


def load_steps(task: str):
    task_dir = DATASET / task
    meta = json.loads((task_dir / "meta.json").read_text())
    return {s["step"]: s for s in meta["steps"]}, task_dir


_snap_cache: dict = {}


def compact_step(task_dir: Path, step: int, url: str) -> str:
    key = (task_dir, step)
    if key not in _snap_cache:
        raw = (task_dir / f"step_{step:02d}" / "aria.txt").read_text()
        _snap_cache[key] = compact(raw, urlsplit(url or "").netloc, "short")
    return _snap_cache[key]


# --- lexical scorer ----------------------------------------------------------------------------

def phrase_covers(phrase: str, unit: dict) -> bool:
    """Phrase covers unit if it shares >= min(2, ceil(50% of the unit's changed tokens)) content
    tokens with the changed lines plus one unchanged context line on each side (so "buy milk
    checkbox checked" can match a changed "cb Toggle Todo [checked]" under the "buy milk" line),
    at least one shared token comes from the changed lines, and any numbers in the phrase agree
    with the numbers in the unit's new text."""
    ta, tr = snap_tokens(unit["added"]), snap_tokens(unit["removed"])
    n_add, n_rem = len(unit["added"].splitlines()), len(unit["removed"].splitlines())
    # For a small in-place edit (same line count), match only the tokens that actually changed.
    ut = ((ta ^ tr) if n_add == n_rem <= 3 else set()) or (ta | tr)
    pt = phrase_tokens(phrase)
    if not ut or not pt:
        return False
    need = max(1, min(2, math.ceil(0.5 * len(ut))))
    shared_changed = ut & pt
    shared = (ut | (ta & tr) | snap_tokens(unit.get("context", ""))) & pt
    if not shared_changed or len(shared) < need:
        return False
    p_nums = {w for w in pt if is_num(w)}
    if p_nums:
        u_nums = {w for w in snap_tokens(unit["added"] or unit["removed"]) if is_num(w)}
        if u_nums and not (p_nums & u_nums):
            return False
    return any(not is_num(w) for w in shared) or len(shared) >= 2


def lexical_cover(pred: dict | None, units: list[dict], real_url: str,
                  keyframe_coverable: bool = False) -> tuple[list[bool], list[bool]]:
    """Returns (covered per unit, matched per predicted phrase)."""
    phrases = real_phrases(pred)
    matched = [False] * len(phrases)
    covered = []
    for u in units:
        if u["kind"] == "navigation":
            ok = bool(pred and pred.get("navigates") and pred.get("new_url"))
            if ok:
                pp, pf = url_key(pred["new_url"])
                rp, rf = url_key(real_url)
                ok = pp == rp and (not pf or pf == rf)
            covered.append(ok)
            continue
        if u["kind"] == "keyframe" and not keyframe_coverable:
            covered.append(False)
            continue
        hit = False
        for k, ph in enumerate(phrases):
            if phrase_covers(ph, u):
                hit, matched[k] = True, True
        covered.append(hit)
    return covered, matched


# --- LLM judge ---------------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You check predictions of web page changes against the actual changes. A unit is covered only "
    "if some prediction states that specific change (same element and same new state/text; "
    "numbers must match). Vague predictions do not cover specific changes. Lines starting with + "
    "were added, - removed. Reply with strict JSON only: {\"covered\": [unit numbers]}"
)


def head(text: str, max_tokens: int) -> str:
    out, used = [], 0
    for line in text.splitlines():
        t = tokens(line) + 1
        if used + t > max_tokens:
            out.append("...")
            break
        out.append(line)
        used += t
    return "\n".join(out)


def unit_text(u: dict, max_tokens: int = JUDGE_UNIT_TOKENS) -> str:
    if u["kind"] == "navigation":
        return f"URL changes to {u['added'][5:]}"
    lines = [f"- {x}" for x in u["removed"].splitlines()] + [f"+ {x}" for x in u["added"].splitlines()]
    if u["kind"] == "keyframe":
        lines = ["(new page)"] + [f"+ {x}" for x in u["added"].splitlines()]
    return head("\n".join(lines), max_tokens)


def judge_cover(model: str, pred: dict | None, units: list[dict], action: str,
                cache_dir: Path) -> tuple[list[bool] | None, str | None]:
    from .score import ollama_chat
    phrases = real_phrases(pred)
    if pred and pred.get("navigates"):
        phrases.append(f"navigates to {pred.get('new_url') or '(unknown URL)'}")
    if not phrases:
        return [False] * len(units), None
    shown = units[:JUDGE_MAX_UNITS]
    user = (f"Action: {action}\n\nPredicted changes:\n" + "\n".join(f"- {p}" for p in phrases)
            + "\n\nActual change units:\n"
            + "\n\n".join(f"[{n}]\n{unit_text(u)}" for n, u in enumerate(shown, 1))
            + "\n\nWhich unit numbers are covered by the predictions? JSON only.")
    payload = {"model": model, "stream": False, "think": False, "format": "json",
               "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                            {"role": "user", "content": user}],
               "options": {"temperature": 0, "num_ctx": JUDGE_NUM_CTX, "num_predict": 256}}
    key = hashlib.sha256(json.dumps([model, JUDGE_SYSTEM, user]).encode()).hexdigest()[:32]
    path = cache_dir / f"{key}.json"
    if path.exists():
        rec = json.loads(path.read_text())
    else:
        try:
            r = ollama_chat(payload)
        except Exception as ex:
            return None, f"{type(ex).__name__}: {ex}"
        rec = {"raw": r.get("message", {}).get("content", ""), "eval_count": r.get("eval_count")}
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec))
    try:
        txt = rec["raw"]
        d = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        nums = {int(x) for x in d.get("covered", []) if str(x).strip().isdigit()}
    except (ValueError, AttributeError):
        return None, "judge parse error"
    return [n in nums for n in range(1, len(units) + 1)], None


# --- protocol cost and aggregation -----------------------------------------------------------

def residual(units: list[dict], covered: list[bool]) -> int:
    miss = sum(u["tokens"] for u, c in zip(units, covered) if not c)
    return CHECK_TOKENS if miss == 0 else miss


def summarize(rows: list[dict], scorer: str) -> dict:
    n_units = sum(len(r["units"]) for r in rows)
    cov = sum(sum(r[scorer]["covered"]) for r in rows)
    unit_tok = sum(u["tokens"] for r in rows for u in r["units"])
    cov_tok = sum(u["tokens"] for r in rows for u, c in zip(r["units"], r[scorer]["covered"]) if c)
    proto = sum(r[scorer]["protocol_tokens"] for r in rows)
    dlt = sum(r["delta_tokens"] for r in rows)
    full = sum(r["full_tokens"] for r in rows)
    pred = sum(r["prediction_tokens"] for r in rows)
    n = len(rows)
    return {"steps": n, "units": n_units, "units_covered": cov,
            "unit_coverage_pct": round(100 * cov / n_units, 1) if n_units else None,
            "token_coverage_pct": round(100 * cov_tok / unit_tok, 1) if unit_tok else None,
            "steps_check_pct": round(100 * sum(r[scorer]["check"] for r in rows) / n, 1) if n else None,
            "mean_prediction_tokens": round(pred / n, 1) if n else None,
            "mean_protocol_tokens": round(proto / n, 1) if n else None,
            "mean_delta_tokens": round(dlt / n, 1) if n else None,
            "mean_full_tokens": round(full / n, 1) if n else None,
            "saving_vs_delta_pct": round(100 * (1 - proto / dlt), 1) if dlt else None,
            "saving_vs_full_pct": round(100 * (1 - proto / full), 1) if full else None}


def score_rows(rows: list[dict], scorer: str) -> None:
    for r in rows:
        s = r.get(scorer)
        if not s:
            continue
        res = residual(r["units"], s["covered"])
        s["residual_tokens"] = res
        s["check"] = res == CHECK_TOKENS
        s["protocol_tokens"] = r["prediction_tokens"] + res


def fmt(v, suffix=""):
    return "n/a" if v is None else f"{v:,}{suffix}" if isinstance(v, int) else f"{v}{suffix}"


def table(groups: dict[str, dict]) -> list[str]:
    lines = ["| Group | Steps | Units | Units predicted | Token-weighted | Steps ✓ | Pred tok | "
             "Protocol tok | Delta tok | Full tok | Saving vs delta | Saving vs full |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in groups.items():
        lines.append(f"| {name} | {s['steps']} | {s['units']} | {fmt(s['unit_coverage_pct'], '%')} "
                     f"| {fmt(s['token_coverage_pct'], '%')} | {fmt(s['steps_check_pct'], '%')} "
                     f"| {fmt(s['mean_prediction_tokens'])} | {fmt(s['mean_protocol_tokens'])} "
                     f"| {fmt(s['mean_delta_tokens'])} | {fmt(s['mean_full_tokens'])} "
                     f"| {fmt(s['saving_vs_delta_pct'], '%')} | {fmt(s['saving_vs_full_pct'], '%')} |")
    return lines


def verdict(pct: float | None) -> str:
    if pct is None:
        return "no data"
    return "STRONG SIGNAL" if pct >= 60 else "FAILS" if pct < 30 else "INCONCLUSIVE"


def build_report(rows, scorers, notes) -> tuple[str, dict]:
    out = {"decision_rule": DECISION_RULE, "notes": notes, "scorers": {}}
    lines = ["# E2: predicted change vs surprises", "", f"**{DECISION_RULE}**", ""]
    for scorer in scorers:
        sub = [r for r in rows if r.get(scorer)]
        overall = summarize(sub, scorer)
        by_type = {t: summarize([r for r in sub if r["step_type"] == t], scorer)
                   for t in ("in_page", "navigation") if any(r["step_type"] == t for r in sub)}
        by_task = {t: summarize([r for r in sub if r["task"] == t], scorer)
                   for t in sorted({r["task"] for r in sub})}
        out["scorers"][scorer] = {"overall": overall, "by_step_type": by_type, "by_task": by_task}
        lines += [f"## Scorer: {scorer}", "",
                  f"Verdict ({scorer}): **{verdict(overall['unit_coverage_pct'])}** "
                  f"({fmt(overall['unit_coverage_pct'], '%')} of {overall['units']} change units predicted)",
                  "", *table({"ALL": overall, **{f"type: {k}": v for k, v in by_type.items()}}), "",
                  "By task:", "", *table(by_task), ""]
    # biggest surprises under the primary scorer
    primary = scorers[0]
    surprises = []
    for r in rows:
        for u, c in zip(r["units"], r[primary]["covered"]):
            if not c:
                txt = (u["added"] or ("REMOVED: " + u["removed"])).replace("\n", " | ")
                surprises.append({"task": r["task"], "step": r["step"], "action": r["action"],
                                  "kind": u["kind"], "tokens": u["tokens"], "head": txt[:160]})
    surprises.sort(key=lambda s: -s["tokens"])
    out["top_surprises"] = surprises[:10]
    lines += [f"## 10 biggest surprises ({primary})", "",
              "| Task | Step | Action | Kind | Tokens | Unit text (head) |", "|---|---|---|---|---|---|"]
    for s in surprises[:10]:
        h = s["head"].replace("|", "\\|")
        lines.append(f"| {s['task']} | {s['step']} | {s['action']} | {s['kind']} | {s['tokens']:,} | `{h}` |")
    lines += ["", "## Notes", "", *[f"- {n}" for n in notes], ""]
    out["steps"] = [{k: v for k, v in r.items() if k != "units"} |
                    {"units": [{"kind": u["kind"], "tokens": u["tokens"],
                                "added_head": u["added"][:200], "removed_head": u["removed"][:200]}
                               for u in r["units"]]} for r in rows]
    return "\n".join(lines), out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="E2: score change predictions against actual changes.")
    ap.add_argument("--predictions", type=Path, default=RESULTS / "e2_predictions.jsonl")
    ap.add_argument("--judge", help="optional LLM judge, e.g. ollama:qwen3-vl:8b-instruct")
    ap.add_argument("--judge-limit", type=int, help="max judge calls not already cached")
    ap.add_argument("--merge-gap", type=int, default=0,
                    help="merge diff ops separated by <= this many unchanged lines (default 0)")
    ap.add_argument("--keyframe-coverable", action="store_true",
                    help="let a prediction cover a keyframe (new page) unit; off by default because "
                         "a predicted page type does not supply the new page's content")
    ap.add_argument("--tasks", help="comma-separated task filter")
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    a = ap.parse_args(argv)

    tasks = {t.strip() for t in a.tasks.split(",")} if a.tasks else None
    preds = [json.loads(l) for l in a.predictions.read_text().splitlines() if l.strip()]
    rows, notes, skipped, bad = [], [], 0, 0
    for p in preds:
        task, i = p["task"], p["step"]
        if (tasks and task not in tasks) or i < 1:
            continue
        try:
            steps, task_dir = load_steps(task)
            prev_s, cur_s = steps[i - 1], steps[i]
            prev = compact_step(task_dir, i - 1, prev_s["url"])
            cur = compact_step(task_dir, i, cur_s["url"])
        except (KeyError, FileNotFoundError):
            skipped += 1
            continue
        pred = p.get("prediction")
        bad += pred is None
        gt = change_units(prev, cur, prev_s["url"], cur_s["url"], a.merge_gap)
        ptok = p.get("eval_count")
        if ptok is None:
            ptok = tokens(json.dumps(pred)) if pred else 0
        nav = prev_s["url"] != cur_s["url"]
        cov, matched = lexical_cover(pred, gt["units"], cur_s["url"], a.keyframe_coverable)
        rows.append({"task": task, "step": i, "action": cur_s["action"],
                     "step_type": "navigation" if nav else "in_page", "obs_kind": gt["obs_kind"],
                     "prediction": pred, "prediction_tokens": ptok,
                     "delta_tokens": gt["delta_tokens"], "full_tokens": gt["full_tokens"],
                     "units": gt["units"],
                     "noop_phrases": len((pred or {}).get("changes") or []) - len(real_phrases(pred)),
                     "lexical": {"covered": cov,
                                 "phrase_precision_pct": round(100 * sum(matched) / len(matched), 1)
                                 if matched else None}})
    scorers = ["lexical"]
    if a.judge:
        if not a.judge.startswith("ollama:"):
            raise SystemExit("--judge must be ollama:MODEL")
        model = a.judge.split(":", 1)[1]
        cache = a.out_dir / "e2_judge_cache"
        calls, errors = 0, 0
        for r in rows:
            if a.judge_limit is not None and calls >= a.judge_limit:
                break
            cov, err = judge_cover(model, r["prediction"], r["units"], r["action"], cache)
            calls += 1
            if err:
                errors += 1
                print(f"judge {r['task']}#{r['step']}: {err}")
                continue
            if not a.keyframe_coverable:
                cov = [c and u["kind"] != "keyframe" for c, u in zip(cov, r["units"])]
            r["judge"] = {"covered": cov}
        scored = [r for r in rows if r.get("judge")]
        notes.append(f"judge {a.judge}: {len(scored)} of {len(rows)} steps judged ({errors} errors); "
                     f"judge tables cover only judged steps.")
        scorers.append("judge")
    for s in scorers:
        score_rows(rows, s)
    notes += [f"{len(rows)} steps scored from {a.predictions}; {skipped} prediction records skipped "
              f"(no matching dataset step); {bad} had no parsable prediction (scored as predicting nothing).",
              "Change units: line diff of compact snapshots (urls='short'); ops separated by "
              f"<= {a.merge_gap} unchanged line(s) are one unit. A URL change adds a 'navigation' unit; "
              "a delta not cheaper than the new snapshot makes the snapshot one 'keyframe' unit.",
              "Protocol tokens = prediction output tokens + residual (uncovered units' delta tokens, "
              f"or {CHECK_TOKENS} for '✓'). Delta = measure.observation on compact snapshots; "
              "full = compact snapshot.",
              "Inserted/deleted blocks are split into top-level subtrees (consecutive childless "
              "lines stay together), so e.g. a new footer is its own unit.",
              "Keyframe units are " + ("coverable" if a.keyframe_coverable else
              "never covered by the lexical scorer (a predicted page type does not supply the page "
              "content); use --keyframe-coverable to change this") + ".",
              "Steps with no change and no URL change have zero units and count as '✓'.",
              "Lexical: phrase covers a unit if it shares >= min(2, ceil(50% of unit's distinctive "
              "tokens)) content tokens (stopwords and role words dropped); numbers in the phrase "
              "must appear in the unit. Coverage is all-or-nothing per unit. No-op phrases "
              "(remains/unchanged/stays/same/no change) are dropped before matching but still paid "
              "for in prediction tokens (eval_count). The confidence field is ignored."]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report, data = build_report(rows, scorers, notes)
    (a.out_dir / "e2_report.md").write_text(report)
    (a.out_dir / "e2.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(report)


if __name__ == "__main__":
    main()
