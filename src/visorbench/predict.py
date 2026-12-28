"""E2: can a model predict what an action will change on the page before the agent acts?

For each task and step i >= 1 the model sees the page after step i-1 (compact ARIA), the current
URL and the action about to be taken, and predicts the change as strict JSON. Prediction output
tokens are a cost in this protocol, so the output is kept short. Writes
results/e2_predictions.jsonl (read by surprise.py); responses are cached by content hash in
results/e2_cache/<model>/<hash>.json.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

from .compact import compact
from .measure import tokens
from .score import ollama_chat

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results"
MAX_BEFORE_TOKENS = 12000
NUM_CTX = 32768
NUM_PREDICT = 512

SYSTEM = (
    "You are the expectation module of a browser agent. Before the agent acts, you predict what "
    "the action will change on the page, so that only surprises need to be reported back. "
    "The page is given as a compact accessibility tree (role name, indented children, @url). "
    "Be concise: prediction tokens are a cost. Reply with strict JSON only:\n"
    '{"navigates": true|false, "new_url": string|null, "changes": [up to 8 short phrases], '
    '"confidence": 0-1}\n'
    "Each change names a concrete UI element and its new state or text, e.g. "
    "\"todo list gains item 'buy milk'\", \"items-left counter becomes 2\", \"cart badge shows 1\". "
    "navigates is true if the URL changes (including the fragment); new_url is the expected URL "
    "or null if unknown or unchanged. confidence is your probability that the changes are right "
    "and complete."
)


def host(url: str) -> str:
    return urlsplit(url).netloc


def step_dir(task_dir: Path, step: int) -> Path:
    return task_dir / f"step_{step:02d}"


def build_items(tasks: list[str] | None, limit: int | None) -> list[dict]:
    items = []
    for task_dir in sorted(p for p in DATASET.iterdir() if (p / "meta.json").exists()):
        if tasks and task_dir.name not in tasks:
            continue
        if not tasks and task_dir.name.startswith("ho_"):  # held-out tasks only when named
            continue
        meta = json.loads((task_dir / "meta.json").read_text())
        steps = {s["step"]: s for s in meta["steps"]}
        n = 0
        for i in sorted(steps):
            if i < 1 or (i - 1) not in steps:
                continue
            if limit is not None and n >= limit:
                break
            prev, cur = steps[i - 1], steps[i]
            d = step_dir(task_dir, i - 1)
            if not (d / "aria.txt").exists():
                continue
            h = host(prev["url"])
            before, kind = compact((d / "aria.txt").read_text(), h, "short"), "full"
            if tokens(before) > MAX_BEFORE_TOKENS:
                before, kind = compact((d / "aria_viewport.txt").read_text(), h, "short"), "viewport"
            items.append({"task": task_dir.name, "step": i, "action": cur["action"],
                          "url": prev["url"], "before": before, "before_kind": kind,
                          "before_tokens": tokens(before)})
            n += 1
    return items


def build_request(model: str, it: dict) -> tuple[dict, str]:
    scope = "the visible viewport only" if it["before_kind"] == "viewport" else "the full page"
    user = (f"Current URL: {it['url']}\n"
            f"Page before the action ({scope}):\n{it['before']}\n\n"
            f"Action about to be taken: {it['action']}\n\n"
            "Predict what will change. JSON only.")
    payload = {"model": model, "stream": False, "think": False, "format": "json",
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": user}],
               "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}}
    key = hashlib.sha256(json.dumps([model, NUM_CTX, NUM_PREDICT, SYSTEM, user]).encode())
    return payload, key.hexdigest()[:32]


def parse(text: str) -> tuple[dict | None, str | None]:
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e < s:
        return None, "no JSON object"
    try:
        d = json.loads(text[s:e + 1])
    except json.JSONDecodeError as ex:
        return None, f"JSONDecodeError: {ex}"
    if not isinstance(d, dict):
        return None, "not an object"
    changes = d.get("changes") or []
    if not isinstance(changes, list):
        changes = [str(changes)]
    try:
        conf = float(d.get("confidence")) if d.get("confidence") is not None else None
    except (TypeError, ValueError):
        conf = None
    new_url = d.get("new_url")
    return {"navigates": bool(d.get("navigates", False)),
            "new_url": new_url if isinstance(new_url, str) and new_url else None,
            "changes": [str(c) for c in changes][:8],
            "confidence": conf}, None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="E2: predict page changes before each action.")
    ap.add_argument("--tasks", help="comma-separated task names (default: all)")
    ap.add_argument("--limit", type=int, help="max steps per task")
    ap.add_argument("--model", default="qwen3-vl:8b-instruct", help="Ollama model name")
    ap.add_argument("--out", type=Path, default=RESULTS / "e2_predictions.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="count requests and tokens, no calls")
    a = ap.parse_args(argv)

    tasks = [t.strip() for t in a.tasks.split(",")] if a.tasks else None
    items = build_items(tasks, a.limit)
    cache_dir = RESULTS / "e2_cache" / a.model.replace("/", "_").replace(":", "_")
    reqs = [(it, *build_request(a.model, it)) for it in items]
    cached = sum((cache_dir / f"{k}.json").exists() for _, _, k in reqs)

    if a.dry_run:
        prompt_tok = sum(tokens(p["messages"][0]["content"]) + tokens(p["messages"][1]["content"])
                         for _, p, _ in reqs)
        n_vp = sum(it["before_kind"] == "viewport" for it in items)
        print(f"tasks: {len({it['task'] for it in items})}  requests: {len(reqs)}  "
              f"cached: {cached}  to call: {len(reqs) - cached}  viewport fallbacks: {n_vp}")
        print(f"estimated prompt tokens (o200k): {prompt_tok}  "
              f"(mean {prompt_tok // max(len(reqs), 1)})  max output: {len(reqs) * NUM_PREDICT}")
        return

    cache_dir.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for n, (it, payload, key) in enumerate(reqs, 1):
            path = cache_dir / f"{key}.json"
            if path.exists():
                rec = json.loads(path.read_text())
            else:
                t0 = time.time()
                try:
                    r = ollama_chat(payload)
                    rec = {"raw": r.get("message", {}).get("content", ""),
                           "prompt_eval_count": r.get("prompt_eval_count"),
                           "eval_count": r.get("eval_count"),
                           "seconds": round(time.time() - t0, 2)}
                    path.write_text(json.dumps(rec))
                except Exception as ex:  # not cached, so a rerun retries
                    rec = {"raw": "", "prompt_eval_count": None, "eval_count": None,
                           "seconds": round(time.time() - t0, 2),
                           "call_error": f"{type(ex).__name__}: {ex}"}
            pred, err = parse(rec["raw"]) if rec["raw"] else (None, rec.get("call_error", "empty"))
            out = {"task": it["task"], "step": it["step"], "action": it["action"],
                   "url": it["url"], "before_kind": it["before_kind"],
                   "before_tokens": it["before_tokens"],
                   "prompt_eval_count": rec["prompt_eval_count"], "eval_count": rec["eval_count"],
                   "seconds": rec["seconds"], "raw": rec["raw"],
                   "prediction": pred, "parse_error": err}
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(f"[{n}/{len(reqs)}] {it['task']} s{it['step']} {it['action']!r}: "
                  f"{rec['seconds']}s out={rec['eval_count']} "
                  f"{'ERR ' + err if err else pred['changes']}")


if __name__ == "__main__":
    main()
