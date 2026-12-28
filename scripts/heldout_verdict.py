"""Apply the pre-registered decision rules (results/heldout_prereg.json) to the held-out results.

Reads results/heldout/action.jsonl (visorbench-action --heldout) and results/heldout/fidelity.json
(visorbench-score --heldout --llm ...), prints the action and question tables, and writes
results/heldout/verdict.json.

Usage: uv run python scripts/heldout_verdict.py
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from visorbench.action_eval import mcnemar_exact, wilson

ROOT = Path(__file__).resolve().parent.parent
PREREG = ROOT / "results" / "heldout_prereg.json"
OUT = ROOT / "results" / "heldout"


def verdict(acc_a: float, acc_ref: float, w: int, l: int, margin_pts: float) -> dict:
    """Pre-registered rule: 'matches' if the view is at most `margin_pts` points below the
    reference and exact McNemar p >= 0.05; 'better' if it is more than `margin_pts` points above
    with p < 0.05; 'worse' otherwise."""
    diff = 100 * (acc_a - acc_ref)
    p = mcnemar_exact(w, l)
    if diff > margin_pts and p < 0.05:
        v = "better"
    elif diff >= -margin_pts and p >= 0.05:
        v = "matches"
    else:
        v = "worse"
    return {"diff_pts": round(diff, 2), "wins": w, "losses": l, "mcnemar_p": round(p, 4),
            "margin_pts": margin_pts, "verdict": v}


def actions(pre: dict) -> dict:
    recs = [json.loads(l) for l in (OUT / "action.jsonl").read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs:
        by[r["view"]][(r["task"], r["k"])] = r
    views = pre["actions"]["views"]
    ref = pre["actions"]["reference"]
    keys = sorted(by[ref])
    solv = [k for k in keys if by[ref][k]["solvable"]]
    rows = {}
    for v in views:
        rs = by[v]
        missing = [k for k in keys if k not in rs]
        if missing:
            raise SystemExit(f"{v}: missing {len(missing)} steps")
        row = {}
        for label, ks in (("all", keys), ("solvable", solv)):
            c = sum(rs[k]["ok"] for k in ks)
            lo, hi = wilson(c, len(ks))
            w = sum(rs[k]["ok"] and not by[ref][k]["ok"] for k in ks)
            l = sum(by[ref][k]["ok"] and not rs[k]["ok"] for k in ks)
            row[label] = {"correct": c, "n": len(ks), "acc": c / len(ks) if ks else None,
                          "wilson95": [round(lo, 3), round(hi, 3)], "wins": w, "losses": l,
                          "mcnemar_p": round(mcnemar_exact(w, l), 4)}
        toks = [rs[k]["tokens"] for k in keys]
        row["mean_tokens"] = round(statistics.mean(toks), 1)
        row["median_tokens"] = statistics.median(toks)
        rows[v] = row
    rule = pre["actions"]["rule"]
    a, r = rows[rule["view"]]["solvable"], rows[ref]["solvable"]
    out = {"n_steps": len(keys), "n_solvable": len(solv), "views": rows,
           "rule": verdict(a["acc"], r["acc"], a["wins"], a["losses"], rule["margin_pts"])}
    out["secondary"] = {}
    for v in views:
        if v != ref:
            s, rr = rows[v]["solvable"], rows[ref]["solvable"]
            out["secondary"][v] = verdict(s["acc"], rr["acc"], s["wins"], s["losses"],
                                          rule["margin_pts"])
    return out


def questions(pre: dict) -> dict:
    d = json.loads((OUT / "fidelity.json").read_text())
    llm = d["llm"]
    rows = defaultdict(dict)
    for r in llm["rows"]:
        rows[r["method"]][r["probe"]] = r["ok"]
    o_rows = defaultdict(list)
    for r in d["oracle"]["rows"]:
        o_rows[r["method"]].append(r)
    q = pre["questions"]
    res = {}
    for m in q["methods"]:
        s = llm["summary"][m]
        o = d["oracle"]["summary"][m]
        res[m] = {"llm_correct": s["hit"], "llm_n": s["applicable"], "llm_acc": s["recall"],
                  "oracle_hit": o["hit"], "oracle_n": o["applicable"], "oracle_recall": o["recall"],
                  "mean_tokens_llm_steps": s["mean_tokens_per_step"],
                  "mean_tokens_all_probed_steps": o["mean_tokens_per_step"]}
    out = {"skipped_steps": llm.get("skipped_steps"), "methods": res, "rules": []}
    for rule in q["rules"]:
        a, ref = rows[rule["view"]], rows[rule["reference"]]
        keys = sorted(set(a) & set(ref))
        w = sum(a[k] and not ref[k] for k in keys)
        l = sum(ref[k] and not a[k] for k in keys)
        acc_a = sum(a[k] for k in keys) / len(keys)
        acc_r = sum(ref[k] for k in keys) / len(keys)
        out["rules"].append({"view": rule["view"], "reference": rule["reference"],
                             "n_probes": len(keys), "acc_view": round(acc_a, 4),
                             "acc_reference": round(acc_r, 4),
                             **verdict(acc_a, acc_r, w, l, rule["margin_pts"])})
    return out


def main() -> None:
    pre = json.loads(PREREG.read_text())
    res = {"prereg_sha256": __import__("hashlib").sha256(PREREG.read_bytes()).hexdigest()}
    if (OUT / "action.jsonl").exists():
        res["actions"] = actions(pre)
    if (OUT / "fidelity.json").exists() and json.loads((OUT / "fidelity.json").read_text()).get("llm"):
        res["questions"] = questions(pre)
    (OUT / "verdict.json").write_text(json.dumps(res, indent=2))
    json.dump(res, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
