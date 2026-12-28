"""CAPTURE stage: run every task trace live once and save per-step artifacts + probe ground truth.

Writes the dataset layout described in schema.py:
  dataset/<task>/meta.json
  dataset/<task>/step_XX/{aria.txt, aria_viewport.txt, screenshot.png}
  dataset/<task>/probes.json

Usage:
  uv run visorbench-capture                       # all tasks
  uv run visorbench-capture --tasks todomvc,wikipedia --out dataset
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from playwright.sync_api import Browser, Page, sync_playwright

from .measure import VIEWPORT, settle, snapshot
from .schema import Probe, ProbeRecord
from .tasks import TASKS, Task
from .tasks_extra import EXTRA_TASKS
from .tasks_heldout import HELDOUT_TASKS

DEFAULT_TIMEOUT_MS = 30000   # Playwright's default; restored after probe evaluation
PROBE_TIMEOUT_MS = 5000

# Marks the topmost elements lying entirely outside the visible area with aria-hidden="true"
# and remembers original attribute values in window.__plVpSaved so they can be restored exactly.
# An element counts as visible if its own box (clipped by overflow-clipping ancestors and the
# viewport) is non-empty, if any of its direct text nodes is, or if any descendant is visible.
# Zero-size boxes (display:contents, collapsed wrappers, absolutely positioned children) never
# disqualify a subtree on their own: visibility is decided bottom-up from the descendants.
_HIDE_OFFSCREEN_JS = r"""
() => {
  const W = window.innerWidth, H = window.innerHeight;
  const VIEW = {l: 0, t: 0, r: W, b: H};
  const inter = (a, b) => ({l: Math.max(a.l, b.l), t: Math.max(a.t, b.t),
                            r: Math.min(a.r, b.r), b: Math.min(a.b, b.b)});
  const nonEmpty = (c) => c.r > c.l && c.b > c.t;
  const hits = (rect, clip) => rect.width > 0 && rect.height > 0 &&
      nonEmpty(inter({l: rect.left, t: rect.top, r: rect.right, b: rect.bottom}, clip));
  const range = document.createRange();
  const candidates = [];   // [element, visible]

  const childrenOf = (el) => {
    const kids = [...el.children];
    if (el.shadowRoot) kids.push(...el.shadowRoot.children);
    if (el.tagName === 'SLOT') kids.push(...el.assignedElements({flatten: true}));
    return kids;
  };

  // returns true if `el` or anything under it is visible; collects invisible children.
  const visit = (el, clip) => {
    const cs = getComputedStyle(el);
    if (cs.position === 'fixed') clip = VIEW;  // escapes ancestor scroll/overflow clipping
    const rect = el.getBoundingClientRect();
    let visible = hits(rect, clip);
    if (!visible) {
      for (const n of el.childNodes) {
        if (n.nodeType === 3 && n.textContent.trim()) {
          range.selectNodeContents(n);
          for (const r of range.getClientRects()) { if (hits(r, clip)) { visible = true; break; } }
          if (visible) break;
        }
      }
    }
    let childClip = clip;
    const clips = (v) => v !== 'visible' && v !== '';
    if ((clips(cs.overflowX) || clips(cs.overflowY)) && rect.width > 0 && rect.height > 0) {
      childClip = inter(clip, {l: rect.left, t: rect.top, r: rect.right, b: rect.bottom});
    }
    const kids = childrenOf(el).map((k) => [k, visit(k, childClip)]);
    if (kids.some(([, v]) => v)) visible = true;
    // Childless zero-size elements (<br>, <wbr>, empty spans) hide nothing but hiding them would
    // drop the whitespace they contribute to the parent's accessible text, so leave them alone.
    const worthHiding = (k) => k.childNodes.length > 0 || k.shadowRoot ||
        (() => { const r = k.getBoundingClientRect(); return r.width > 0 && r.height > 0; })();
    if (visible) for (const kv of kids) if (!kv[1] && worthHiding(kv[0])) candidates.push(kv[0]);
    return visible;
  };

  const saved = [];
  const root = document.body;
  if (visit(root, VIEW)) {
    for (const el of candidates) {
      saved.push([el, el.hasAttribute('aria-hidden'), el.getAttribute('aria-hidden')]);
      el.setAttribute('aria-hidden', 'true');
    }
  }
  window.__plVpSaved = saved;
  return saved.length;
}
"""

_RESTORE_JS = r"""
() => {
  const saved = window.__plVpSaved || [];
  for (const [el, had, val] of saved) {
    if (had) el.setAttribute('aria-hidden', val); else el.removeAttribute('aria-hidden');
  }
  delete window.__plVpSaved;
  return saved.length;
}
"""


def viewport_snapshot(page: Page) -> tuple[str, int]:
    """Aria snapshot restricted to elements intersecting the viewport. Returns (text, n_hidden)."""
    n = page.evaluate(_HIDE_OFFSCREEN_JS)
    try:
        return snapshot(page), n
    finally:
        page.evaluate(_RESTORE_JS)


def _err(e: BaseException) -> str:
    lines = str(e).splitlines() or [""]
    return f"{type(e).__name__}: {lines[0][:200]}"


def _recover(page: Page, url: str) -> None:
    """Best-effort return to `url` after a probe navigated away (go back first to keep state)."""
    try:
        page.go_back(timeout=10000)
    except Exception:
        pass
    if page.url != url:
        try:
            page.goto(url, timeout=15000)
        except Exception:
            pass
    settle(page)


def eval_probe(page: Page, probe: Probe) -> ProbeRecord:
    url_before = page.url
    answer, error = None, None
    page.set_default_timeout(PROBE_TIMEOUT_MS)
    page.set_default_navigation_timeout(PROBE_TIMEOUT_MS)
    t0 = time.monotonic()
    try:
        out = probe.truth(page)
        if not isinstance(out, str):
            raise TypeError(f"truth() returned {type(out).__name__}, expected str")
        if probe.answer_type == "choice" and probe.choices and out not in probe.choices:
            raise ValueError(f"answer {out!r} not in choices {probe.choices}")
        answer = out
    except Exception as e:
        error = _err(e)
    finally:
        page.set_default_timeout(DEFAULT_TIMEOUT_MS)
        page.set_default_navigation_timeout(DEFAULT_TIMEOUT_MS)
    if page.url != url_before:
        answer, error = None, f"probe navigated page: {url_before} -> {page.url}"
        _recover(page, url_before)
    elapsed = time.monotonic() - t0
    if elapsed > 3 * PROBE_TIMEOUT_MS / 1000:
        print(f"  warning: probe {probe.id} took {elapsed:.1f}s")
    return ProbeRecord(probe.id, probe.step, probe.question, probe.kind, probe.answer_type,
                       answer, probe.choices, error)


def capture_step(page: Page, step_dir: Path, probes: list[Probe]) -> tuple[dict, list[ProbeRecord]]:
    """Save artifacts for the current page state, then evaluate this step's probes."""
    step_dir.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    full = snapshot(page)
    (step_dir / "aria.txt").write_text(full)
    try:
        vp, n_hidden = viewport_snapshot(page)
        info["viewport_hidden_roots"] = n_hidden
    except Exception as e:
        vp = full
        info["viewport_error"] = _err(e)
    (step_dir / "aria_viewport.txt").write_text(vp)
    after = snapshot(page)
    if after != full:  # restore failed or page changed on its own (live content, timers)
        info["restore_mismatch"] = True
    page.screenshot(path=str(step_dir / "screenshot.png"))

    records = [eval_probe(page, p) for p in probes]
    if probes and snapshot(page) != after:
        info["probe_mutated_page"] = True
    return info, records


def run_task(browser: Browser, task: Task, out_root: Path, probes: list[Probe]) -> dict:
    task_dir = out_root / task.name
    task_dir.mkdir(parents=True, exist_ok=True)
    by_step: dict[int, list[Probe]] = {}
    for p in probes:
        by_step.setdefault(p.step, []).append(p)

    meta = {"task": task.name, "url": task.url, "steps": []}
    records: list[ProbeRecord] = []
    ctx = browser.new_context(viewport=VIEWPORT)
    page = ctx.new_page()
    page.set_default_timeout(DEFAULT_TIMEOUT_MS)
    try:
        plan = [("initial load", lambda p: p.goto(task.url))] + list(task.steps)
        for i, (desc, act) in enumerate(plan):
            err = None
            try:
                act(page)
            except Exception as e:  # keep capturing even if a site changed
                err = _err(e)
            settle(page)
            entry = {"step": i, "action": desc, "url": page.url, "error": err}
            try:
                info, recs = capture_step(page, task_dir / f"step_{i:02d}", by_step.get(i, []))
                entry.update(info)
                records.extend(recs)
            except Exception as e:
                entry["capture_error"] = _err(e)
                records.extend(ProbeRecord(p.id, p.step, p.question, p.kind, p.answer_type, None,
                                           p.choices, f"capture failed: {_err(e)}")
                               for p in by_step.get(i, []))
            meta["steps"].append(entry)
    finally:
        captured = {s["step"] for s in meta["steps"]}
        for p in probes:  # probes for steps never reached (task crashed or step index too high)
            if p.step not in captured:
                records.append(ProbeRecord(p.id, p.step, p.question, p.kind, p.answer_type, None,
                                           p.choices, "step not captured"))
        (task_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (task_dir / "probes.json").write_text(json.dumps([asdict(r) for r in records], indent=2))
        ctx.close()
    return {"task": task.name, "meta": meta, "records": records}


def load_probes(modules: tuple[str, ...] = ("probes_a", "probes_b")) -> dict[str, list[Probe]]:
    merged: dict[str, list[Probe]] = {}
    for mod in modules:
        try:
            m = __import__(f"visorbench.{mod}", fromlist=["PROBES"])
        except Exception as e:
            print(f"warning: could not import {mod}: {_err(e)}")
            continue
        for task, ps in getattr(m, "PROBES", {}).items():
            merged.setdefault(task, []).extend(ps)
    for task, ps in merged.items():
        ids = [p.id for p in ps]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            print(f"warning: duplicate probe ids in {task}: {sorted(dup)}")
    return merged


def capture(tasks: list[Task], out_root: Path, probes: dict[str, list[Probe]]) -> list[dict]:
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for task in tasks:
            print(f"capturing {task.name} ...", flush=True)
            try:
                res = run_task(browser, task, out_root, probes.get(task.name, []))
            except Exception as e:
                print(f"  FAILED: {_err(e)}")
                res = {"task": task.name, "meta": None, "records": [], "failed": _err(e)}
            results.append(res)
            for s in (res["meta"] or {}).get("steps", []):
                notes = [f"{k}={s[k]}" for k in ("error", "capture_error", "viewport_error",
                                                  "restore_mismatch", "probe_mutated_page") if s.get(k)]
                if notes:
                    print(f"  step {s['step']} ({s['action']}): " + "; ".join(map(str, notes)))
            for r in res["records"]:
                if r.error:
                    print(f"  probe {r.id}: {r.error}")
        browser.close()
    print_summary(results)
    return results


def print_summary(results: list[dict]) -> None:
    print()
    print(f"{'task':<22} {'steps':>5} {'step_err':>8} {'probes_ok':>9} {'probes_fail':>11}")
    for res in results:
        steps = res["meta"]["steps"] if res["meta"] else []
        ok = sum(1 for r in res["records"] if r.answer is not None)
        fail = len(res["records"]) - ok
        serr = sum(1 for s in steps if s.get("error") or s.get("capture_error"))
        tag = "  (TASK FAILED)" if res.get("failed") else ""
        print(f"{res['task']:<22} {len(steps):>5} {serr:>8} {ok:>9} {fail:>11}{tag}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture perception-benchmark dataset.")
    ap.add_argument("--tasks", help="comma-separated task names (default: all)")
    ap.add_argument("--out", default="dataset", help="output directory (default: dataset)")
    ap.add_argument("--heldout", action="store_true",
                    help="capture the held-out ho_* tasks (tasks_heldout.py, probes_heldout.py) "
                         "instead of the original tasks")
    args = ap.parse_args()
    all_tasks = HELDOUT_TASKS if args.heldout else TASKS + EXTRA_TASKS
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        known = {t.name for t in all_tasks}
        unknown = [w for w in wanted if w not in known]
        if unknown:
            ap.error(f"unknown tasks: {unknown}; known: {sorted(known)}")
        all_tasks = [t for t in all_tasks if t.name in wanted]
    probe_mods = ("probes_heldout",) if args.heldout else ("probes_a", "probes_b")
    capture(all_tasks, Path(args.out), load_probes(probe_mods))


if __name__ == "__main__":
    main()
