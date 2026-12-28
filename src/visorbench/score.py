"""SCORE stage: how much probe-relevant information survives each representation, per token.

  1. ORACLE (model-free, always runs): is the ground-truth answer string recoverable from the
     observation text? Only meaningful for free-text/int answers; bool/choice/state -> n/a.
  2. LLM READER (optional, --llm MODEL): one request per (task, step, method) with every probe
     for that step; answers scored against ground truth. --dry-run only estimates cost.

Usage:
  uv run visorbench-score [--dataset dataset] [--out results] [--methods a,b]
                          [--llm ollama:qwen3-vl:8b-instruct] [--dry-run] [--effort low]
"""

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from .compact import ROLE_LEGEND
from .measure import tokens
from .represent import DELTA_METHODS, METHODS, list_steps
from .schema import Observation, ProbeRecord

DEFAULT_MODEL = "ollama:qwen3-vl:8b-instruct"
# $/1M tokens (input, output), first-party list prices; cache effects ignored in estimates.
PRICES: dict[str, tuple[float, float]] = {}  # model -> (USD per 1M input, per 1M output), for --dry-run estimates
EST_OUTPUT_PER_PROBE = 25     # answer JSON tokens per probe (dry-run estimate)
EST_OUTPUT_OVERHEAD = 300     # thinking/formatting slack per request (dry-run estimate)


# ============================================================================ normalization

_CURRENCY = re.compile(r"[$€£¥₹]|\b(?:usd|eur|gbp|jpy|inr)\b")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d{3}\b)")


def norm(s: str) -> str:
    """casefold, NFKC, unescape aria quotes, unify quotes/dashes, collapse whitespace."""
    s = unicodedata.normalize("NFKC", s).replace('\\"', '"')
    s = s.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                   "–": "-", "—": "-", " ": " "}))
    return re.sub(r"\s+", " ", s.casefold()).strip()


def money_norm(s: str) -> str:
    """Strip currency symbols/codes and thousands separators (applied to BOTH sides)."""
    s = _DIGIT_COMMA.sub("", _CURRENCY.sub("", s))
    return re.sub(r"\s+", " ", s).strip()


def contains_string(answer: str, text: str) -> bool:
    a, t = norm(answer), norm(text)
    if not a:
        return False
    if a in t:
        return True
    # Only fall back to the money variant when the answer looks numeric/price-like; otherwise
    # stripping e.g. "usd" from prose could create spurious matches.
    if re.search(r"\d", a):
        ma, mt = money_norm(a), money_norm(t)
        return bool(ma) and ma in mt
    return False


def int_value(s: str) -> int | None:
    m = re.search(r"-?\d+", _DIGIT_COMMA.sub("", s))
    return int(m.group()) if m else None


def contains_int(answer: str, text: str) -> bool:
    n = int_value(answer)
    if n is None:
        return False
    t = _DIGIT_COMMA.sub("", text)
    return re.search(rf"(?<![\d.]){n}(?![\d]|[.,]\d)", t) is not None


def oracle_applicable(p: ProbeRecord) -> bool:
    return p.answer_type in ("string", "int") and p.kind != "state"


_PROTOCOL_LINE = re.compile(r"^(?:## step \d+ \(.*\)|@base \d+|-\d+:\d+)$")
_INSERT_PREFIX = re.compile(r"^\+\d+ ")


def page_text(text: str) -> str:
    """Strip delta-protocol syntax (step headers, '@base k', '-i:j', '+i ' prefixes) so the
    oracle only matches page content, not line numbers. No-op for plain ARIA snapshots."""
    out = []
    for line in text.splitlines():
        if _PROTOCOL_LINE.match(line):
            continue
        out.append(_INSERT_PREFIX.sub("", line))
    return "\n".join(out)


def oracle_hit(p: ProbeRecord, text: str) -> bool:
    text = page_text(text)
    return contains_int(p.answer, text) if p.answer_type == "int" else contains_string(p.answer, text)


_BOOL = {"true": True, "yes": True, "y": True, "1": True,
         "false": False, "no": False, "n": False, "0": False}


def llm_correct(p: ProbeRecord, pred) -> bool:
    if pred is None:
        return False
    pred = str(pred).strip()
    if not pred or norm(pred) in ("unknown", "n/a", "none", "null"):
        return False
    if p.answer_type == "bool":
        word = re.split(r"[\s.,;:!]", norm(pred), maxsplit=1)[0]
        return word in _BOOL and _BOOL[word] == _BOOL.get(norm(p.answer))
    if p.answer_type == "int":
        return int_value(pred) is not None and int_value(pred) == int_value(p.answer)
    if p.answer_type == "choice":
        np_, na = norm(pred).strip(" .\"'"), norm(p.answer)
        if np_ == na:
            return True
        hits = [c for c in (p.choices or []) if re.search(rf"\b{re.escape(norm(c))}\b", np_)]
        return len(hits) == 1 and norm(hits[0]) == na
    # string: exact after normalization, or answer contained in a (short-ish) prediction
    a, q = norm(p.answer), norm(pred).strip(" .\"'")
    if a == q or money_norm(a) == money_norm(q):
        return True
    return len(q) <= 3 * len(a) + 20 and contains_string(p.answer, pred)


# ============================================================================ dataset

def load_probes(task_dir: Path) -> list[ProbeRecord]:
    path = task_dir / "probes.json"
    if not path.exists():
        return []
    fields = ProbeRecord.__dataclass_fields__
    return [ProbeRecord(**{k: v for k, v in d.items() if k in fields}) for d in json.loads(path.read_text())]


HELDOUT_PREFIX = "ho_"
# Task set read from the dataset: the original tasks (default) or only the held-out "ho_" tasks
# (--heldout). Held-out tasks never enter the default set.
TASK_SET = {"heldout": False}


def tasks(dataset: Path) -> list[Path]:
    return sorted(p for p in dataset.iterdir() if p.is_dir() and (p / "meta.json").exists()
                  and p.name.startswith(HELDOUT_PREFIX) == TASK_SET["heldout"])


def collect(dataset: Path, methods: list[str]):
    """Yield (task_dir, step, probes_for_step, {method: Observation | None})."""
    for td in tasks(dataset):
        probes = [p for p in load_probes(td) if p.answer is not None]
        steps = set(list_steps(td))
        by_step = defaultdict(list)
        for p in probes:
            by_step[p.step].append(p)
        for step in sorted(by_step):
            if step not in steps:
                print(f"warn: {td.name} probes at missing step {step}", file=sys.stderr)
                continue
            obs = {}
            for m in methods:
                try:
                    obs[m] = METHODS[m](td, step)
                except (FileNotFoundError, ValueError) as e:
                    print(f"warn: {td.name} step {step} {m}: {e}", file=sys.stderr)
                    obs[m] = None
            yield td, step, by_step[step], obs


# ============================================================================ aggregation

def summarize(rows: list[dict], methods: list[str], token_rows: dict) -> dict:
    """rows: {method, kind, ok: bool|None}. ok=None means n/a. token_rows: method -> [tokens]."""
    out = {}
    for m in methods:
        mr = [r for r in rows if r["method"] == m]
        appl = [r for r in mr if r["ok"] is not None]
        hit = sum(r["ok"] for r in appl)
        toks = token_rows.get(m, [])
        mean_tok = sum(toks) / len(toks) if toks else 0
        recall = hit / len(appl) if appl else None
        kinds = {}
        for k in sorted({r["kind"] for r in mr}):
            ka = [r for r in appl if r["kind"] == k]
            kinds[k] = {"n": len(ka), "hit": sum(r["ok"] for r in ka),
                        "na": sum(1 for r in mr if r["kind"] == k and r["ok"] is None),
                        "recall": (sum(r["ok"] for r in ka) / len(ka)) if ka else None}
        out[m] = {"applicable": len(appl), "hit": hit, "na": len(mr) - len(appl),
                  "recall": recall, "mean_tokens_per_step": round(mean_tok, 1),
                  "recall_per_1k_tokens": (recall * 1000 / mean_tok) if recall is not None and mean_tok else None,
                  "by_kind": kinds}
    return out


# ============================================================================ oracle

def run_oracle(items, methods):
    rows, token_rows = [], defaultdict(list)
    for td, step, probes, obs in items:
        for m in methods:
            o = obs.get(m)
            if o is None:
                continue
            token_rows[m].append(o.tokens)
            for p in probes:
                ok = None
                if o.modality == "text" and oracle_applicable(p):
                    ok = oracle_hit(p, o.content)
                rows.append({"task": td.name, "step": step, "method": m, "probe": p.id,
                             "kind": p.kind, "ok": ok})
    return rows, token_rows


# ============================================================================ LLM reader

SYSTEM = (
    "You answer questions about a web page using ONLY the observation provided. The observation "
    "is what a browser agent received at one step of a task: an accessibility (ARIA) snapshot, a "
    "delta protocol log, or a screenshot. Do not guess from general knowledge. If an answer cannot "
    "be determined from the observation, answer \"UNKNOWN\".\n\n"
    "Reply with a single JSON object mapping each probe id to a short answer string, and nothing "
    "else. Answer formats: bool -> \"yes\" or \"no\"; int -> digits only; choice -> exactly one of "
    "the listed options; string -> the exact text as it appears on the page."
)

DELTA_PREAMBLE = {
    "delta_prev": (
        "Observation format: a sequence of '## step N' sections. Step 0 is a full ARIA snapshot "
        "(keyframe). Each later section is either a new keyframe or a line delta against the "
        "PREVIOUS step's snapshot: '-i:j' deletes previous lines i..j-1 (0-based line numbers), "
        "'+i <text>' inserts <text> before previous line i. Reconstruct the CURRENT (last step) "
        "page state before answering."),
    "delta_any": (
        "Observation format: a sequence of '## step N' sections. Step 0 is a full ARIA snapshot "
        "(keyframe). Each later section is a new keyframe or a line delta whose first line "
        "'@base k' names the earlier step's snapshot it applies to: '-i:j' deletes base lines "
        "i..j-1 (0-based), '+i <text>' inserts <text> before base line i. Reconstruct the CURRENT "
        "(last step) page state before answering."),
    "latest_delta_only": (
        "Observation format: only the CURRENT step's update. If it is a keyframe it is a full ARIA "
        "snapshot; otherwise it is a line delta against a previous snapshot you have NOT been "
        "shown: '-i:j' deletes previous lines i..j-1, '+i <text>' inserts <text> before previous "
        "line i. Answer what you can; use UNKNOWN for anything not determinable."),
    "full_aria_history": (
        "Observation format: a sequence of '## step N' sections, each a full ARIA snapshot of the "
        "page after that step. The LAST section is the current page state."),
    "viewport_aria_history": (
        "Observation format: a sequence of '## step N' sections, each an ARIA snapshot of the "
        "viewport after that step. The LAST section is the current page state."),
    "full_aria": "Observation format: full ARIA snapshot of the current page.",
    "viewport_aria": "Observation format: ARIA snapshot limited to elements visible in the viewport.",
    "screenshot": "Observation format: a screenshot of the current viewport.",
}

_COMPACT_SYNTAX = (
    "Snapshots use a COMPACT accessibility-tree syntax: one element per line as "
    "'<role> <accessible name> <attributes>' with no quotes; indentation (1 space per level) "
    "shows nesting, so an element belongs to the nearest less-indented line above it. Role "
    f"abbreviations: {ROLE_LEGEND}. Attributes such as [checked] or [level=2] are kept as-is.")
_COMPACT_URLS = {
    "short": (" A line '@<url>' is the URL (href) of the link it is nested under; URLs on the "
              "same site as the current page are written as relative paths (e.g. '@/docs/intro')."),
    "full": " A line '@<url>' is the URL (href) of the link it is nested under, written in full.",
    "drop": " Link URLs (hrefs) are OMITTED from these snapshots; links show only their text.",
}
_COMPACT_DELTA = (
    "Observation format: a sequence of '## step N' sections. Step 0 is a full {what} "
    "(keyframe). Each later section is a new keyframe or a line delta whose first line "
    "'@base k' names the earlier step's snapshot it applies to: '-i:j' deletes base lines "
    "i..j-1 (0-based), '+i <text>' inserts <text> before base line i. Reconstruct the CURRENT "
    "(last step) page state before answering. ")
DELTA_PREAMBLE.update({
    "compact_aria": ("Observation format: full accessibility snapshot of the current page. "
                     + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
    "compact_delta_any": (_COMPACT_DELTA.format(what="page snapshot")
                          + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
    "compact_delta_nourls": (_COMPACT_DELTA.format(what="page snapshot")
                             + _COMPACT_SYNTAX + _COMPACT_URLS["drop"]),
    "viewport_compact_delta": (_COMPACT_DELTA.format(
        what="snapshot of the elements visible in the viewport")
        + _COMPACT_SYNTAX + _COMPACT_URLS["full"]),
})

_SEMANTIC = (
    "Step 0 is a full page snapshot (keyframe). Each later step is either a new keyframe or a "
    "plain-words list of what changed since the PREVIOUS step: 'page: same' or 'page: navigated "
    "<old url> -> <new url>', then lines 'changed (<where>): <element>: <old> -> <new>', "
    "'added (<where>):' followed by the new elements indented below it, 'removed (<where>): ...' "
    "and 'moved (<where>): ...'. <where> names the containing elements; '(none)' means no "
    "value/state. Apply the changes in order: the page is the last keyframe plus every later "
    "change. ")
DELTA_PREAMBLE.update({
    "semantic_delta": ("Observation format: a sequence of '## step N' sections. " + _SEMANTIC
                       + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
    "semantic_delta_state": (
        "Observation format: a sequence of '## step N' sections. " + _SEMANTIC
        + "A final '(current state)' section, when present, lists the CURRENT page's headings, "
        "form fields with their values (= ...), and checked/selected/expanded/pressed/disabled "
        "elements, each with the item it belongs to in parentheses. "
        + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
    "semantic_delta_any": (
        "Observation format: a sequence of '## step N' sections. " + _SEMANTIC.replace(
            "since the PREVIOUS step: ", "since the PREVIOUS step (or, when a line says \"the page "
            "is now step K's page with these changes\", since step K, e.g. after going back): ")
        + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
    "semantic_current": (
        "Observation format: '## step N (changes since step N-1)' lists in plain words what the "
        "last action changed ('changed (<where>): <element>: <old> -> <new>', 'added (<where>):' "
        "with the new elements indented below, 'removed', 'moved'; 'page: navigated <old> -> "
        "<new>' if the URL changed). '## step N (current page)' is the full CURRENT page "
        "snapshot. " + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
})


_CONTROLS = (
    "The CONTROLS view of a page lists only its interactive and stateful elements (links, "
    "buttons, inputs with their current value, checkboxes, options, tabs, menu items, tree "
    "items, and anything marked [checked], [selected], [expanded], [pressed], [disabled] or "
    "[active]) inside the containers they belong to; other text, images and link URLs are left "
    "out. A checkbox, radio or switch without [checked] is unchecked. A quoted label after a "
    "container role (e.g. li \"buy milk\") is text taken from that container's content, to say "
    "which item its controls belong to. ")
_CHANGES = (
    "'## step N (changes since step N-1)' lists in plain words what that step's action changed: "
    "'page: same' or 'page: navigated <old url> -> <new url>', then 'changed (<where>): "
    "<element>: <old> -> <new>', 'added (<where>):' with the new elements indented below, "
    "'removed (<where>): ...' and 'moved (<where>): ...'. <where> names the containing elements; "
    "'(none)' means no value/state. Added elements are shown in full, including text. ")
DELTA_PREAMBLE.update({
    "controls_only": ("Observation format: the CONTROLS view of the current page. " + _CONTROLS
                      + _COMPACT_SYNTAX),
    "controls_headings": ("Observation format: the CONTROLS view of the current page, plus every "
                          "heading (h). " + _CONTROLS + _COMPACT_SYNTAX),
    "controls_changes": (
        "Observation format: " + _CHANGES + "'## step N (current controls)' is the CONTROLS view "
        "of the CURRENT page. " + _CONTROLS + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
    "controls_changes_history": (
        "Observation format: a sequence of '## step N' sections. '## step 0 (controls)' is the "
        "CONTROLS view of the first page; each later step is a change list. " + _CHANGES
        + "The final '(current controls)' section is the CONTROLS view of the CURRENT page. "
        "Earlier change lists also carry text that the controls view leaves out; use the latest "
        "information. " + _CONTROLS + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
    "controls_changes_text": (
        "Observation format: " + _CHANGES + "'## step N (current controls)' is the CONTROLS view "
        "of the CURRENT page. " + _CONTROLS + "'## step N (visible text)' lists the other text "
        "visible in the current viewport (headings as 'h ...'), one item per line; text below the "
        "fold is not listed. " + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
})

_LABELED = (
    "The LABELED CONTROLS view of a page lists its interactive and stateful elements (links, "
    "buttons, inputs with their current value, checkboxes, options, tabs, menu items, tree "
    "items, and anything marked [checked], [selected], [expanded], [pressed], [disabled] or "
    "[active]) and every heading, inside the containers they belong to, plus the text that tells "
    "similar controls apart: the label text next to a field, the first text of the list item, "
    "row or article a control sits in (or, for repeated controls, the text just before them), "
    "and short hint or instruction text inside forms and dialogs. Other text, images and link "
    "URLs are left out; a long kept text is shortened in the middle with ' … '. A checkbox, "
    "radio or switch without [checked] is unchecked. ")
DELTA_PREAMBLE.update({
    "controls_labeled": ("Observation format: the LABELED CONTROLS view of the current page. "
                         + _LABELED + _COMPACT_SYNTAX),
    "controls_labeled_changes": (
        "Observation format: " + _CHANGES + "'## step N (current controls)' is the LABELED "
        "CONTROLS view of the CURRENT page. " + _LABELED + _COMPACT_SYNTAX + _COMPACT_URLS["short"]),
})


def probe_text(probes: list[ProbeRecord]) -> str:
    lines = ["Questions (answer every probe id):"]
    for i, p in enumerate(probes, 1):
        extra = f" Options: {', '.join(p.choices)}." if p.choices else ""
        lines.append(f"{i}. [{p.id}] ({p.answer_type}) {p.question}{extra}")
    return "\n".join(lines)


def build_request(model: str, effort: str, o: Observation, probes: list[ProbeRecord]) -> tuple[dict, str]:
    """Return (kwargs for messages.create, cache key)."""
    blocks: list[dict] = [{"type": "text", "text": DELTA_PREAMBLE[o.method]}]
    key_parts: list = [model, effort, SYSTEM, DELTA_PREAMBLE[o.method]]
    if o.modality == "image":
        raw = Path(o.content).read_bytes()
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                   "data": base64.standard_b64encode(raw).decode()}})
        key_parts.append(hashlib.sha256(raw).hexdigest())
    elif o.method in DELTA_METHODS:
        # One block per step section so the growing history prefix is shared across steps.
        for sec in re.split(r"\n\n(?=## step \d+ )", o.content):
            blocks.append({"type": "text", "text": sec})
            key_parts.append(sec)
    else:
        blocks.append({"type": "text", "text": o.content})
        key_parts.append(o.content)
    blocks[-1]["cache_control"] = {"type": "ephemeral"}   # cache the observation prefix
    q = probe_text(probes)
    blocks.append({"type": "text", "text": q})
    key_parts.append(q)
    kwargs = {"model": model, "max_tokens": 4096, "system": SYSTEM,
              "output_config": {"effort": effort},
              "messages": [{"role": "user", "content": blocks}]}
    key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()[:32]
    return kwargs, key


OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL


def is_ollama(model: str) -> bool:
    return model.startswith("ollama:")


def build_ollama_request(model: str, o: Observation, probes: list[ProbeRecord],
                         num_ctx: int) -> tuple[dict, str]:
    """Local open-weight model via Ollama /api/chat. Same prompt content as the API path."""
    name = model.split(":", 1)[1]
    images, key_parts = [], [model, num_ctx, SYSTEM, DELTA_PREAMBLE[o.method]]
    if o.modality == "image":
        raw = Path(o.content).read_bytes()
        images.append(base64.standard_b64encode(raw).decode())
        body = DELTA_PREAMBLE[o.method]
        key_parts.append(hashlib.sha256(raw).hexdigest())
    else:
        body = DELTA_PREAMBLE[o.method] + "\n\n" + o.content
        key_parts.append(o.content)
    q = probe_text(probes)
    key_parts.append(q)
    user = {"role": "user", "content": body + "\n\n" + q}
    if images:
        user["images"] = images
    payload = {"model": name, "stream": False, "think": False, "format": "json",
               "messages": [{"role": "system", "content": SYSTEM}, user],
               "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 2048}}
    key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()[:32]
    return payload, key


def ollama_chat(payload: dict, timeout: int = 900) -> dict:
    import urllib.request
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_answers(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group())
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}


def run_llm(items, methods, model, effort, cache_dir: Path, dry_run: bool,
            num_ctx: int = 32768, max_obs_tokens: int = 24000):
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = is_ollama(model)
    if not local:
        raise SystemExit("this release runs the LLM reader on local models: use --llm ollama:<model>")
    skipped_steps = []
    if local:
        # Fairness: a step is scored only if EVERY method's observation fits the local context,
        # so all methods are compared on the identical set of probes.
        kept = []
        for it in items:
            td, step, probes, obs = it
            if all(obs[m].tokens <= max_obs_tokens for m in methods if m in obs):
                kept.append(it)
            else:
                skipped_steps.append(f"{td.name}#{step}")
        items = kept
        print(f"local model: {len(items)} steps kept, {len(skipped_steps)} skipped "
              f"(some observation > {max_obs_tokens:,} tokens)")
    plan = []
    for td, step, probes, obs in items:
        for m in methods:
            o = obs.get(m)
            if o is not None:
                if local:
                    kwargs, key = build_ollama_request(model, o, probes, num_ctx)
                else:
                    kwargs, key = build_request(model, effort, o, probes)
                plan.append((td, step, probes, o, kwargs, key))

    cached = [x for x in plan if (cache_dir / f"{x[5]}.json").exists()]
    todo = [x for x in plan if not (cache_dir / f"{x[5]}.json").exists()]
    est_in = sum(x[3].tokens + tokens(SYSTEM + DELTA_PREAMBLE[x[3].method] + probe_text(x[2])) for x in todo)
    est_out = sum(EST_OUTPUT_OVERHEAD + EST_OUTPUT_PER_PROBE * len(x[2]) for x in todo)
    price = (0.0, 0.0) if local else PRICES.get(model)
    cost = f"${(est_in * price[0] + est_out * price[1]) / 1e6:.4f}" if price else "unknown (no price for model)"
    print(f"LLM reader {model} (effort={effort}): {len(plan)} requests, {len(cached)} cached, "
          f"{len(todo)} to send; est. input {est_in:,} tok, est. output {est_out:,} tok; est. cost {cost}")
    by_method = defaultdict(lambda: [0, 0])
    for x in todo:
        by_method[x[3].method][0] += 1
        by_method[x[3].method][1] += x[3].tokens
    for m, (n, t) in by_method.items():
        print(f"  {m:18s} {n:4d} requests  {t:>9,} observation tok")
    if dry_run:
        return None

    client = None

    rows, token_rows, usage_tot = [], defaultdict(list), defaultdict(int)
    done = 0
    for td, step, probes, o, kwargs, key in plan:
        path = cache_dir / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text())
        elif local:
            t0 = time.time()
            try:
                resp = ollama_chat(kwargs)
                text, err = resp.get("message", {}).get("content", ""), None
            except Exception as e:  # keep going; a failed request scores as all-wrong
                resp, text, err = {}, "", f"{type(e).__name__}: {e}"
            rec = {"task": td.name, "step": step, "method": o.method, "model": model, "text": text,
                   "error": err, "seconds": round(time.time() - t0, 1),
                   "usage": {"input_tokens": resp.get("prompt_eval_count") or 0,
                             "output_tokens": resp.get("eval_count") or 0}}
            if err is None:
                path.write_text(json.dumps(rec, indent=2))
            done += 1
            print(f"  [{done}/{len(todo)}] {td.name}#{step} {o.method}: {rec['seconds']}s"
                  f"{' ERROR ' + err if err else ''}", flush=True)
        else:
            resp = client.messages.create(**kwargs)
            text = "".join(b.text for b in resp.content if b.type == "text")
            rec = {"task": td.name, "step": step, "method": o.method, "model": model,
                   "stop_reason": resp.stop_reason, "text": text,
                   "usage": resp.usage.to_dict() if hasattr(resp.usage, "to_dict") else dict(resp.usage)}
            path.write_text(json.dumps(rec, indent=2))
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            usage_tot[k] += (rec.get("usage") or {}).get(k) or 0
        answers = parse_answers(rec.get("text", ""))
        token_rows[o.method].append(o.tokens)
        for i, p in enumerate(probes, 1):
            # Models sometimes key answers by the question's list number ("1", "2", ...) instead
            # of its probe id; probe_text() numbers questions in this same order.
            pred = answers.get(p.id, answers.get(str(i)))
            rows.append({"task": td.name, "step": step, "method": o.method, "probe": p.id,
                         "kind": p.kind, "answer_type": p.answer_type, "truth": p.answer,
                         "pred": pred, "ok": llm_correct(p, pred)})
    return rows, token_rows, dict(usage_tot), skipped_steps


# ============================================================================ report

def _f(x, fmt="{:.1%}"):
    return "n/a" if x is None else fmt.format(x)


def method_table(summary: dict, label: str) -> list[str]:
    lines = [f"| Method | Applicable | Correct | {label} | n/a | Mean tok/step | {label} per 1k tok |",
             "|---|---|---|---|---|---|---|"]
    for m, s in summary.items():
        lines.append(f"| {m} | {s['applicable']} | {s['hit']} | {_f(s['recall'])} | {s['na']} "
                     f"| {s['mean_tokens_per_step']:,.0f} | {_f(s['recall_per_1k_tokens'], '{:.3f}')} |")
    return lines


def kind_table(summary: dict) -> list[str]:
    kinds = sorted({k for s in summary.values() for k in s["by_kind"]})
    lines = ["| Method | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for m, s in summary.items():
        cells = []
        for k in kinds:
            c = s["by_kind"].get(k)
            cells.append("-" if not c else ("n/a" if c["n"] == 0 else f"{c['recall']:.0%} ({c['hit']}/{c['n']})"))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return lines


def write_report(out: Path, meta: dict, oracle: dict, llm: dict | None) -> str:
    L = ["# Perception fidelity", "",
         f"Dataset: `{meta['dataset']}` - {meta['tasks']} tasks, {meta['probed_steps']} probed steps, "
         f"{meta['probes_total']} probes ({meta['probes_dropped']} dropped: no ground truth at capture), "
         f"{meta['probes_scored']} scored.", "",
         "Probes by kind: " + ", ".join(f"{k} {v}" for k, v in sorted(meta["by_kind"].items())) + "  ",
         "Probes by answer type: " + ", ".join(f"{k} {v}" for k, v in sorted(meta["by_type"].items())), "",
         "Headline metric: **recall per 1k tokens** = recall / (mean observation tokens per probed step / 1000).", "",
         "## 1. Oracle (model-free answer presence)", "",
         "Is the ground-truth answer string present in the observation text? Applies to string/int "
         f"probes that are not `state` ({meta['oracle_applicable']} of {meta['probes_scored']} probes); "
         "bool/choice/state probes and the screenshot are n/a (they need a reader).", ""]
    L += method_table(oracle, "Recall") + ["", "### Oracle recall by probe kind", ""] + kind_table(oracle)
    if llm:
        u = llm["usage"]
        L += ["", f"## 2. LLM reader ({llm['model']}, effort={llm['effort']})", "",
              f"{llm['requests']} requests; actual usage: input {u.get('input_tokens', 0):,}, "
              f"cache read {u.get('cache_read_input_tokens', 0):,}, cache write "
              f"{u.get('cache_creation_input_tokens', 0):,}, output {u.get('output_tokens', 0):,} tokens.", ""]
        L += method_table(llm["summary"], "Accuracy") + ["", "### LLM accuracy by probe kind", ""] + kind_table(llm["summary"])
    else:
        L += ["", "## 2. LLM reader", "", "Not run (use `--llm MODEL`)."]
    L += ["", "## Caveats", "",
          "- Text tokens are counted with tiktoken `o200k_base` as a common tokenizer proxy "
          "(not public; expect +/- ~20-35%). Screenshot tokens use the vendor-documented estimate "
          "ceil(w*h/750) for the PNG as stored; actual billing may differ after server-side resizing.",
          "- Mean tokens/step is averaged over the steps where probes are asked. For `delta_prev` / "
          "`delta_any` it is the whole context held at that step (step-0 keyframe + all deltas), "
          "which grows with the step index; it excludes the LLM reader's instruction text.",
          "- Oracle = string presence, an upper bound on what a reader could extract: it does not "
          "check that the model can find/interpret it. For delta histories it can also match stale "
          "text from an earlier step that was later deleted (false positive), and for `int` probes a "
          "bare number may appear elsewhere on the page (count probes are a weak oracle).",
          "- Oracle normalization: NFKC + casefold + whitespace collapse + quote/dash unification; "
          "for answers containing digits, currency symbols/codes and thousands separators are also "
          "stripped from both sides. Ints use whole-number token matching.",
          "- LLM scoring: bool accepts yes/no/true/false; int compares the first integer; choice is a "
          "casefold match (or exactly one option mentioned); string is a normalized exact match or "
          "answer contained in a short prediction. UNKNOWN counts as wrong. Per-request responses "
          "are cached, so reruns are free and deterministic.",
          "- `latest_delta_only` is deliberately lossy: it shows what an agent loses if it does not "
          "keep delta history (its deltas reference lines the reader never saw)."]
    report = "\n".join(L) + "\n"
    (out / "fidelity_report.md").write_text(report)
    return report


# ============================================================================ main

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score perception fidelity of observation methods.")
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: results, or results/heldout with --heldout)")
    ap.add_argument("--heldout", action="store_true",
                    help="score only the held-out ho_* tasks (default: only the original tasks)")
    ap.add_argument("--methods", default=",".join(METHODS), help="comma-separated subset of: " + ",".join(METHODS))
    ap.add_argument("--llm", metavar="MODEL", nargs="?", const=DEFAULT_MODEL, default=None,
                    help=f"also run the LLM reader (default model {DEFAULT_MODEL})")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--dry-run", action="store_true", help="with --llm: build requests, print count/cost, no API calls")
    ap.add_argument("--num-ctx", type=int, default=32768, help="local models: context window (tokens)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="LLM response cache root (default: OUT/llm_cache)")
    ap.add_argument("--max-obs-tokens", type=int, default=24000,
                    help="local models: skip steps where any observation exceeds this many tokens")
    a = ap.parse_args(argv)
    TASK_SET["heldout"] = a.heldout
    if a.out is None:
        a.out = Path("results/heldout") if a.heldout else Path("results")

    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        ap.error(f"unknown methods: {bad}")
    if not a.dataset.is_dir():
        ap.error(f"dataset not found: {a.dataset}")
    a.out.mkdir(parents=True, exist_ok=True)

    all_probes = [p for td in tasks(a.dataset) for p in load_probes(td)]
    scored = [p for p in all_probes if p.answer is not None]
    items = list(collect(a.dataset, methods))
    meta = {"dataset": str(a.dataset), "tasks": len(tasks(a.dataset)), "probed_steps": len(items),
            "probes_total": len(all_probes), "probes_dropped": len(all_probes) - len(scored),
            "probes_scored": len(scored), "oracle_applicable": sum(oracle_applicable(p) for p in scored),
            "by_kind": dict(sorted(_count(p.kind for p in scored).items())),
            "by_type": dict(sorted(_count(p.answer_type for p in scored).items())),
            "methods": methods}

    o_rows, o_tok = run_oracle(items, methods)
    oracle = summarize(o_rows, methods, o_tok)

    llm = None
    if a.llm:
        cache = (a.cache_dir or a.out / "llm_cache") / a.llm.replace(":", "_")
        res = run_llm(items, methods, a.llm, a.effort, cache, a.dry_run, a.num_ctx, a.max_obs_tokens)
        if res is not None:
            l_rows, l_tok, usage, skipped = res
            llm = {"model": a.llm, "effort": a.effort, "requests": sum(len(v) for v in l_tok.values()),
                   "usage": usage, "skipped_steps": skipped,
                   "summary": summarize(l_rows, methods, l_tok), "rows": l_rows}

    (a.out / "fidelity.json").write_text(json.dumps(
        {"meta": meta, "oracle": {"summary": oracle, "rows": o_rows}, "llm": llm}, indent=2))
    print(write_report(a.out, meta, oracle, llm))
    print(f"wrote {a.out / 'fidelity_report.md'} and {a.out / 'fidelity.json'}")


def _count(it):
    d = defaultdict(int)
    for x in it:
        d[x] += 1
    return d


if __name__ == "__main__":
    main()
