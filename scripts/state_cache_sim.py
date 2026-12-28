"""Shared page states (Page Change Protocol, SPEC.rst): what content-derived state IDs would save
on the recorded traces.

  uv run python scripts/state_cache_sim.py              # offline, recorded dataset only
  uv run python scripts/state_cache_sim.py --live-check # also reload each start page live and
                                                        # check whether its state ID is unchanged

(a) revisits: steps whose state ID was already seen earlier in the same trace.
(b) tokens per policy, all replayed through visorbench.visor on the recorded snapshots:
      semantic_current   the measured format (represent.semantic_current)
      pcp                same content with state-ID headers, no cache
      pcp+cache          a revisited state is sent as "state <id> (cached)"
      pcp+cache+cheapest also picks the cheapest already-sent base for each change list
    plus how often the keyframe rule (change list >= view) would fire.
(c) cross-session: an ILLUSTRATIVE model, not a measurement. Every trace is treated as one of
    many agents starting from the same start page; if a receiver already held the start state,
    its keyframe would become a cached reference.

Writes results/state_cache_sim.json and results/state_cache_sim.txt.
"""
import argparse
import json
from pathlib import Path

from visorbench import represent as R
from visorbench.measure import tokens
from visorbench.visor import Visor, compact_view, offline, state_id

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
OUT = ROOT / "results"


def trace(td: Path) -> dict:
    steps = R.list_steps(td)
    base = [R.semantic_current(td, s).tokens for s in steps]
    pcp = offline(td)
    hit = offline(td, cache={})
    cheap = offline(td, cache={}, base="cheapest")
    ids = [o.state_id for o in pcp]
    seen: set[str] = set()
    unchanged = returned = 0
    for i, sid in enumerate(ids):
        if sid in seen:
            if sid == ids[i - 1]:
                unchanged += 1
            else:
                returned += 1
        seen.add(sid)
    kf_rule = sum(1 for o in pcp if o.kind == "delta"
                  and tokens("\n".join([o.page or ""] + o.events)) >= tokens(o.view or ""))
    return {
        "task": td.name, "heldout": td.name.startswith("ho_"), "steps": len(steps),
        "distinct_states": len(seen), "revisit_unchanged": unchanged, "revisit_return": returned,
        "keyframe_rule_fires": kf_rule,
        "tokens": {"semantic_current": sum(base), "pcp": sum(o.tokens for o in pcp),
                   "pcp+cache": sum(o.tokens for o in hit),
                   "pcp+cache+cheapest": sum(o.tokens for o in cheap)},
        "step0_tokens": pcp[0].tokens, "start_state": ids[0],
        "cached_ref_tokens": tokens(f"## state {ids[0]} (cached)"),
        "state_ids": ids,
    }


def live_check(rows: list[dict]) -> dict:
    """Reload each trace's start URL once and compare the start-state ID with the recording."""
    from playwright.sync_api import sync_playwright

    from visorbench.measure import VIEWPORT, settle
    out = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for r in rows:
            meta = json.loads((DATA / r["task"] / "meta.json").read_text())
            url = meta["steps"][0]["url"]
            ctx = browser.new_context(viewport=VIEWPORT)
            page = ctx.new_page()
            try:
                page.goto(url, timeout=30000)
                settle(page)
                sid = state_id(compact_view(page.locator("body").aria_snapshot(), page.url))
                out[r["task"]] = {"recorded": r["start_state"], "live": sid,
                                  "same": sid == r["start_state"]}
            except Exception as e:
                out[r["task"]] = {"recorded": r["start_state"], "error": str(e).splitlines()[0][:120]}
            finally:
                ctx.close()
        browser.close()
    return out


def pct(a: int, b: int) -> str:
    """Relative token change from a to b (negative = fewer tokens)."""
    return f"{100 * (b - a) / a:+.1f}%" if a else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-check", action="store_true")
    args = ap.parse_args()

    rows = [trace(td) for td in sorted(DATA.iterdir()) if (td / "meta.json").exists()]
    pols = ["semantic_current", "pcp", "pcp+cache", "pcp+cache+cheapest"]
    lines = []
    w = lines.append
    w("Shared page states: offline replay of the recorded traces")
    w("token counts: o200k_base; every policy carries the full current compact view except a cached reference")
    w("")
    hdr = f"{'task':22} {'steps':>5} {'ids':>4} {'same':>4} {'back':>4} " + \
        " ".join(f"{p:>18}" for p in pols)
    w(hdr)
    w("-" * len(hdr))
    for r in rows:
        w(f"{r['task']:22} {r['steps']:5} {r['distinct_states']:4} {r['revisit_unchanged']:4} "
          f"{r['revisit_return']:4} " + " ".join(f"{r['tokens'][p]:18,}" for p in pols))
    tot = {p: sum(r["tokens"][p] for r in rows) for p in pols}
    n_steps = sum(r["steps"] for r in rows)
    same = sum(r["revisit_unchanged"] for r in rows)
    back = sum(r["revisit_return"] for r in rows)
    w("-" * len(hdr))
    w(f"{'TOTAL':22} {n_steps:5} {sum(r['distinct_states'] for r in rows):4} {same:4} {back:4} "
      + " ".join(f"{tot[p]:18,}" for p in pols))
    w(f"{'change vs semantic_current':42} " + " ".join(f"{pct(tot['semantic_current'], tot[p]):>18}" for p in pols))
    w("")
    w("columns: ids = distinct state IDs; same = step identical to the previous step;")
    w("         back = step returns to an older state seen earlier in the trace")
    w("")
    w(f"(a) revisits: {same + back} of {n_steps} steps ({100 * (same + back) / n_steps:.1f}%) repeat a state "
      f"already seen in the trace ({same} unchanged after the action, {back} returns to an older state); "
      f"{sum(1 for r in rows if r['revisit_unchanged'] + r['revisit_return'])} of {len(rows)} traces have one.")
    kf = sum(r["keyframe_rule_fires"] for r in rows)
    w(f"(b) tokens vs semantic_current: pcp {pct(tot['semantic_current'], tot['pcp'])} (ID headers), "
      f"+cache {pct(tot['semantic_current'], tot['pcp+cache'])}, "
      f"+cache+cheapest base {pct(tot['semantic_current'], tot['pcp+cache+cheapest'])}. "
      f"The keyframe rule (change list >= view) would fire on {kf} delta steps.")
    s0 = sum(r["step0_tokens"] - r["cached_ref_tokens"] for r in rows)
    w(f"(c) ILLUSTRATIVE MODEL, NOT A MEASUREMENT: if every agent's receiver already held its start "
      f"state, each trace would save its step-0 keyframe: {s0:,} of {tot['pcp+cache']:,} tokens "
      f"({100 * s0 / tot['pcp+cache']:.1f}%) on top of pcp+cache. Per trace the share ranges "
      f"{min(100 * (r['step0_tokens'] - r['cached_ref_tokens']) / r['tokens']['pcp+cache'] for r in rows):.1f}%"
      f"-{max(100 * (r['step0_tokens'] - r['cached_ref_tokens']) / r['tokens']['pcp+cache'] for r in rows):.1f}%. "
      f"This assumes the start page is identical across agents (no personalisation, ads, clocks) and that "
      f"the receiver (a harness or a provider prompt cache) can resolve the ID; neither is measured here.")

    live = live_check(rows) if args.live_check else None
    if live:
        ok = sum(1 for v in live.values() if v.get("same"))
        err = sum(1 for v in live.values() if "error" in v)
        w(f"live check: start-state ID reloaded live equals the recorded one on {ok} of {len(live)} start "
          f"pages ({err} failed to load).")
        for t, v in live.items():
            w(f"  {t:22} {'same' if v.get('same') else ('error' if 'error' in v else 'different')}")
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(exist_ok=True)
    (OUT / "state_cache_sim.txt").write_text(text + "\n")
    (OUT / "state_cache_sim.json").write_text(json.dumps(
        {"note": "(a),(b) replay the recorded dataset; (c) is an illustrative model, not a measurement",
         "totals": tot, "steps": n_steps, "revisit_unchanged": same, "revisit_return": back,
         "keyframe_rule_fires": kf, "live_check": live, "traces": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
