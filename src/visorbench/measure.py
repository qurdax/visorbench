"""Measure how much of an agent's per-step observation is redundant.

For every step we record three ways of showing the page to an agent:
  full     - the whole accessibility snapshot (what Playwright MCP sends today)
  delta    - only the snapshot lines added/removed since the previous step
  screen   - estimated image tokens for one viewport screenshot

`delta` is a conservative LOWER bound on waste: anything unchanged is
certainly predictable, and a real agent could predict some changes too.
"""

import difflib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import tiktoken
from playwright.sync_api import Page, sync_playwright

from .tasks import TASKS, Task
from .tasks_extra import EXTRA_TASKS

VIEWPORT = {"width": 1280, "height": 800}
# Vendor-documented image estimate: tokens ~= (width * height) / 750
SCREEN_TOKENS = round(VIEWPORT["width"] * VIEWPORT["height"] / 750)

# Model tokenizers differ; o200k_base is used as a common proxy (+/- ~20%).
_enc = tiktoken.get_encoding("o200k_base")


def tokens(text: str) -> int:
    return len(_enc.encode(text, disallowed_special=()))


def snapshot(page: Page) -> str:
    return page.locator("body").aria_snapshot()


def delta(prev: str, cur: str) -> str:
    """Compact line delta the receiver can apply to the previous snapshot.

    Removed lines are referenced by line range (the agent already has their text),
    added/replaced lines are sent in full. Format, one op per line:
      -12:40           delete previous lines 12..40
      +12 <text>       insert <text> before previous line 12
    """
    a, b = prev.splitlines(), cur.splitlines()
    ops = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag in ("delete", "replace"):
            ops.append(f"-{i1}:{i2}")
        if tag in ("insert", "replace"):
            ops.extend(f"+{i1} {line}" for line in b[j1:j2])
    return "\n".join(ops)


def observation(prev: str, cur: str) -> tuple[str, str]:
    """What a delta protocol would send: the delta, or a new keyframe if that is cheaper."""
    d = delta(prev, cur)
    if tokens(d) >= tokens(cur):
        return "keyframe", cur
    return "delta", d


def observation_cached(history: list[str], cur: str) -> tuple[str, str]:
    """Like `observation`, but the delta may be taken against ANY snapshot the agent
    has already seen (e.g. 'go back' returns to a known page). Header names the base."""
    best_kind, best = "keyframe", cur
    for idx, base in enumerate(history):
        d = f"@base {idx}\n" + delta(base, cur)
        if tokens(d) < tokens(best):
            best_kind, best = "delta", d
    return best_kind, best


@dataclass
class StepResult:
    step: int
    action: str
    url: str
    full_tokens: int
    delta_tokens: int
    screen_tokens: int
    error: str | None = None
    kind: str = "keyframe"
    cached_tokens: int = 0  # delta against any previously seen snapshot


def settle(page: Page) -> None:
    try:
        page.wait_for_load_state("networkidle", timeout=8000)
    except Exception:
        pass
    page.wait_for_timeout(400)


def run_task(page: Page, task: Task, out_dir: Path) -> list[StepResult]:
    snap_dir = out_dir / "snapshots" / task.name
    snap_dir.mkdir(parents=True, exist_ok=True)

    page.goto(task.url)
    settle(page)
    prev = snapshot(page)
    (snap_dir / "step_00.txt").write_text(prev)
    results = [StepResult(0, "initial load", page.url, tokens(prev), tokens(prev), SCREEN_TOKENS,
                          cached_tokens=tokens(prev))]
    history = [prev]

    for i, (desc, act) in enumerate(task.steps, start=1):
        err = None
        try:
            act(page)
        except Exception as e:  # keep measuring even if a site changed
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        settle(page)
        cur = snapshot(page)
        kind, d = observation(prev, cur)
        _, dc = observation_cached(history, cur)
        (snap_dir / f"step_{i:02d}.txt").write_text(cur)
        (snap_dir / f"step_{i:02d}.{kind}.txt").write_text(d)
        results.append(StepResult(i, desc, page.url, tokens(cur), tokens(d), SCREEN_TOKENS, err, kind,
                                  tokens(dc)))
        history.append(cur)
        prev = cur
    return results


def loop_cost(per_step: list[int]) -> int:
    """Input tokens for a naive agent loop that keeps every observation in history."""
    total, history = 0, 0
    for t in per_step:
        history += t
        total += history
    return total


def summarize(name: str, rs: list[StepResult]) -> dict:
    after = rs[1:]
    full = sum(r.full_tokens for r in after)
    dlt = sum(r.delta_tokens for r in after)
    full_series = [r.full_tokens for r in rs]
    delta_series = [rs[0].full_tokens] + [r.delta_tokens for r in after]
    cached = sum(r.cached_tokens for r in after)
    return {
        "avg_cached_per_step": round(cached / max(len(after), 1)),
        "redundant_cached_pct": round(100 * (1 - cached / full), 1) if full else 0.0,
        "loop_cached": loop_cost([rs[0].full_tokens] + [r.cached_tokens for r in after]),
        "task": name,
        "steps": len(after),
        "errors": sum(1 for r in rs if r.error),
        "avg_full_per_step": round(full / max(len(after), 1)),
        "avg_delta_per_step": round(dlt / max(len(after), 1)),
        "redundant_pct": round(100 * (1 - dlt / full), 1) if full else 0.0,
        "loop_full": loop_cost(full_series),
        "loop_delta": loop_cost(delta_series),
        "loop_screen": loop_cost([r.screen_tokens for r in rs]),
    }


def write_report(summaries: list[dict], out_dir: Path) -> str:
    lines = [
        "# Perception waste: first measurement",
        "",
        f"Viewport {VIEWPORT['width']}x{VIEWPORT['height']}; screenshot = {SCREEN_TOKENS} tokens/step (estimate).",
        "Tokens counted with o200k_base as a common tokenizer proxy.",
        "",
        "| Task | Steps | Avg full | Avg delta (prev) | Redundant | Avg delta (any seen) | Redundant | Loop: full | Loop: cached delta | Saving | Loop: screenshots |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        saving = s["loop_full"] / s["loop_cached"] if s["loop_cached"] else 0
        lines.append(
            f"| {s['task']} | {s['steps']}{' (' + str(s['errors']) + ' err)' if s['errors'] else ''} "
            f"| {s['avg_full_per_step']:,} | {s['avg_delta_per_step']:,} | {s['redundant_pct']}% "
            f"| {s['avg_cached_per_step']:,} | {s['redundant_cached_pct']}% "
            f"| {s['loop_full']:,} | {s['loop_cached']:,} | {saving:.1f}x | {s['loop_screen']:,} |"
        )
    tf = sum(s["loop_full"] for s in summaries)
    td = sum(s["loop_delta"] for s in summaries)
    tc = sum(s["loop_cached"] for s in summaries)
    fs = sum(s["avg_full_per_step"] * s["steps"] for s in summaries)
    ds = sum(s["avg_delta_per_step"] * s["steps"] for s in summaries)
    cs = sum(s["avg_cached_per_step"] * s["steps"] for s in summaries)
    lines += [
        "",
        f"**Redundant share of per-step snapshots: {100 * (1 - ds / fs):.1f}% (delta vs previous), "
        f"{100 * (1 - cs / fs):.1f}% (delta vs any seen snapshot)**  ",
        f"**Agent-loop saving vs full history: {tf / td:.1f}x (prev), {tf / tc:.1f}x (any seen)**",
        "",
        "Redundant = tokens in full snapshots that were identical to the previous step.",
        "This is a lower bound on predictable content: it ignores changes an agent could have predicted.",
    ]
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report)
    return report


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    summaries, raw = [], {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for task in TASKS + EXTRA_TASKS:
            ctx = browser.new_context(viewport=VIEWPORT)
            page = ctx.new_page()
            print(f"running {task.name} ...", flush=True)
            try:
                rs = run_task(page, task, out_dir)
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                ctx.close()
                continue
            for r in rs:
                if r.error:
                    print(f"  step {r.step} ({r.action}): {r.error}")
            raw[task.name] = [asdict(r) for r in rs]
            summaries.append(summarize(task.name, rs))
            ctx.close()
        browser.close()
    (out_dir / "steps.json").write_text(json.dumps(raw, indent=2))
    print()
    print(write_report(summaries, out_dir))
