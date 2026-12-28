"""REPRESENT stage: turn saved per-step artifacts into what an agent would receive.

Every method has the signature `observe(task_dir: Path, step: int) -> Observation` and is
registered in METHODS. Text tokens use measure.tokens() (o200k_base proxy); screenshot tokens
use the vendor-documented estimate ceil(w*h/750).
"""

import json
import math
import struct
from functools import lru_cache
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from .compact import compact
from .measure import observation, observation_cached, tokens
from .schema import Observation


def step_dir(task_dir: Path, step: int) -> Path:
    return task_dir / f"step_{step:02d}"


def list_steps(task_dir: Path) -> list[int]:
    return sorted(int(p.name[5:]) for p in task_dir.glob("step_[0-9]*") if p.is_dir())


@lru_cache(maxsize=4096)
def _read(path: Path) -> str:
    return path.read_text()


def aria(task_dir: Path, step: int) -> str:
    return _read(step_dir(task_dir, step) / "aria.txt")


def _text(method: str, content: str) -> Observation:
    return Observation(method=method, modality="text", content=content, tokens=tokens(content))


# --- full snapshots -------------------------------------------------------------------------

def full_aria(task_dir: Path, step: int) -> Observation:
    return _text("full_aria", aria(task_dir, step))


def viewport_aria(task_dir: Path, step: int) -> Observation:
    return _text("viewport_aria", _read(step_dir(task_dir, step) / "aria_viewport.txt"))


# --- delta protocols ------------------------------------------------------------------------
# Delta format (from measure.delta): "-i:j" deletes previous lines i..j-1 (0-based),
# "+i <text>" inserts <text> before previous line i. "@base k" (delta_any) names the base step.

@lru_cache(maxsize=1024)
def _chunks(task_dir: Path, upto: int, any_base: bool) -> tuple[tuple[str, str], ...]:
    """Per-step (header, body) the agent received under a delta protocol, steps 0..upto."""
    out, history = [], []
    for s in range(upto + 1):
        cur = aria(task_dir, s)
        if s == 0:
            kind, body = "keyframe", cur
        elif any_base:
            kind, body = observation_cached(history, cur)
        else:
            kind, body = observation(history[-1], cur)
        label = "keyframe" if kind == "keyframe" else ("delta" if any_base else f"delta vs step {s - 1}")
        out.append((f"## step {s} ({label})", body))
        history.append(cur)
    return tuple(out)


def _join(chunks) -> str:
    return "\n\n".join(f"{h}\n{b}" for h, b in chunks)


def delta_prev(task_dir: Path, step: int) -> Observation:
    """Context held at `step`: step-0 keyframe + every later delta vs its previous step."""
    return _text("delta_prev", _join(_chunks(task_dir, step, False)))


def delta_any(task_dir: Path, step: int) -> Observation:
    """Like delta_prev, but each delta may be against ANY earlier snapshot (@base k)."""
    return _text("delta_any", _join(_chunks(task_dir, step, True)))


def latest_delta_only(task_dir: Path, step: int) -> Observation:
    """Only the current step's delta/keyframe (no history): shows what is lost without it."""
    return _text("latest_delta_only", _join(_chunks(task_dir, step, False)[-1:]))


# --- history baselines: what today's agents actually keep -----------------------------------
# A typical agent loop keeps every observation in context, so the fair baseline for the
# delta-history methods is the full (or viewport) snapshot of every step 0..step.

def _history(task_dir: Path, step: int, fname: str, label: str) -> str:
    return "\n\n".join(f"## step {s} ({label})\n{_read(step_dir(task_dir, s) / fname)}"
                       for s in range(step + 1))


def full_aria_history(task_dir: Path, step: int) -> Observation:
    """Full ARIA snapshot of every step 0..step (naive agent loop)."""
    return _text("full_aria_history", _history(task_dir, step, "aria.txt", "full snapshot"))


def viewport_aria_history(task_dir: Path, step: int) -> Observation:
    """Viewport ARIA snapshot of every step 0..step."""
    return _text("viewport_aria_history",
                 _history(task_dir, step, "aria_viewport.txt", "viewport snapshot"))


# --- screenshot -----------------------------------------------------------------------------

def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"not a PNG: {path}")
    return struct.unpack(">II", head[16:24])


def screenshot(task_dir: Path, step: int) -> Observation:
    path = step_dir(task_dir, step) / "screenshot.png"
    w, h = png_size(path)
    return Observation(method="screenshot", modality="image", content=str(path),
                       tokens=math.ceil(w * h / 750))


METHODS: dict[str, Callable[[Path, int], Observation]] = {
    "full_aria": full_aria,
    "viewport_aria": viewport_aria,
    "delta_prev": delta_prev,
    "delta_any": delta_any,
    "latest_delta_only": latest_delta_only,
    "full_aria_history": full_aria_history,
    "viewport_aria_history": viewport_aria_history,
    "screenshot": screenshot,
}

# Methods whose content is a sequence of '## step N (...)' sections.
DELTA_METHODS = {"delta_prev", "delta_any", "latest_delta_only",
                 "full_aria_history", "viewport_aria_history"}


# --- compact encodings (compact.py): same content, shorter syntax ---------------------------
# compact() abbreviates roles, drops quotes/colons, uses 1-space indentation and writes link
# URLs as '@<url>' lines. urls="short" makes same-host URLs relative, "drop" removes them.


@lru_cache(maxsize=256)
def _hosts(task_dir: Path) -> dict[int, str]:
    meta = json.loads((task_dir / "meta.json").read_text())
    return {s["step"]: urlsplit(s.get("url") or "").netloc for s in meta.get("steps", [])}


def _urls(task_dir: Path) -> dict[int, str]:
    meta = json.loads((task_dir / "meta.json").read_text())
    return {s["step"]: s.get("url") or "" for s in meta.get("steps", [])}


@lru_cache(maxsize=4096)
def _compact_snap(task_dir: Path, step: int, fname: str, urls: str) -> str:
    # The page URL header lets the reader rebuild absolute links from relative ones ("short"
    # mode), and makes navigations visible as a one-line change in deltas.
    body = compact(_read(step_dir(task_dir, step) / fname), _hosts(task_dir).get(step, ""), urls)
    return f"# page {_urls(task_dir).get(step, '')}\n{body}"


@lru_cache(maxsize=1024)
def _compact_chunks(task_dir: Path, upto: int, fname: str, urls: str) -> tuple[tuple[str, str], ...]:
    """delta_any-style history (deltas vs ANY earlier snapshot) over compact snapshots."""
    out, history = [], []
    for s in range(upto + 1):
        cur = _compact_snap(task_dir, s, fname, urls)
        kind, body = ("keyframe", cur) if s == 0 else observation_cached(history, cur)
        out.append((f"## step {s} ({'keyframe' if kind == 'keyframe' else 'delta'})", body))
        history.append(cur)
    return tuple(out)


def compact_aria(task_dir: Path, step: int) -> Observation:
    """Full ARIA snapshot of the current step in compact syntax (same-host URLs relative)."""
    return _text("compact_aria", _compact_snap(task_dir, step, "aria.txt", "short"))


def compact_delta_any(task_dir: Path, step: int) -> Observation:
    """delta_any over compact full snapshots (same-host URLs relative)."""
    return _text("compact_delta_any", _join(_compact_chunks(task_dir, step, "aria.txt", "short")))


def compact_delta_nourls(task_dir: Path, step: int) -> Observation:
    """compact_delta_any with link URLs removed."""
    return _text("compact_delta_nourls", _join(_compact_chunks(task_dir, step, "aria.txt", "drop")))


def viewport_compact_delta(task_dir: Path, step: int) -> Observation:
    """delta_any over compact viewport snapshots (URLs kept in full)."""
    return _text("viewport_compact_delta",
                 _join(_compact_chunks(task_dir, step, "aria_viewport.txt", "full")))


METHODS.update({
    "compact_aria": compact_aria,
    "compact_delta_any": compact_delta_any,
    "compact_delta_nourls": compact_delta_nourls,
    "viewport_compact_delta": viewport_compact_delta,
})
DELTA_METHODS |= {"compact_delta_any", "compact_delta_nourls", "viewport_compact_delta"}


# --- semantic deltas (semantic.py): changes in plain words, no line numbers -----------------
# Step 0 is a compact keyframe; each later step is a change list vs the PREVIOUS step
# ("page: same", "changed (...): ...", "added (...):", "removed (...)", "moved (...)"), or a new
# compact keyframe when the change list would cost at least as many tokens as the snapshot.

from . import semantic as _sem  # noqa: E402


@lru_cache(maxsize=1024)
def _sem_tree(task_dir: Path, step: int) -> "_sem.Node":
    return _sem.parse(aria(task_dir, step), _hosts(task_dir).get(step, ""))


@lru_cache(maxsize=4096)
def _sem_step(task_dir: Path, step: int) -> tuple[str, str]:
    """(kind, body) for one step: a compact keyframe or a change list vs step-1."""
    cur = _compact_snap(task_dir, step, "aria.txt", "short")
    if step == 0:
        return "keyframe", cur
    urls = _urls(task_dir)
    body = _sem.change_list(_sem_tree(task_dir, step - 1), _sem_tree(task_dir, step),
                            urls.get(step - 1, ""), urls.get(step, ""))
    if tokens(body) >= tokens(cur):
        return "keyframe", cur
    return "changes", body


def _sem_chunks(task_dir: Path, upto: int) -> list[tuple[str, str]]:
    out = []
    for s in range(upto + 1):
        kind, body = _sem_step(task_dir, s)
        label = "keyframe" if kind == "keyframe" else f"changes since step {s - 1}"
        out.append((f"## step {s} ({label})", body))
    return out


def semantic_delta(task_dir: Path, step: int) -> Observation:
    """Step-0 compact keyframe + a plain-words change list per later step (vs previous step)."""
    return _text("semantic_delta", _join(_sem_chunks(task_dir, step)))


def semantic_delta_state(task_dir: Path, step: int) -> Observation:
    """semantic_delta plus a 'current state' footer (stateful/interactive elements) at the
    latest step, unless that step is itself a keyframe."""
    chunks = _sem_chunks(task_dir, step)
    if _sem_step(task_dir, step)[0] != "keyframe":
        chunks.append((f"## step {step} (current state)", _sem.state_footer(_sem_tree(task_dir, step))))
    return _text("semantic_delta_state", _join(chunks))


def semantic_current(task_dir: Path, step: int) -> Observation:
    """No history: the latest change list (vs previous step) followed by the current compact
    snapshot. Targets change questions at roughly compact_aria's cost."""
    cur = _compact_snap(task_dir, step, "aria.txt", "short")
    chunks = []
    if step > 0:
        urls = _urls(task_dir)
        chunks.append((f"## step {step} (changes since step {step - 1})",
                       _sem.change_list(_sem_tree(task_dir, step - 1), _sem_tree(task_dir, step),
                                        urls.get(step - 1, ""), urls.get(step, ""))))
    chunks.append((f"## step {step} (current page)", cur))
    return _text("semantic_current", _join(chunks))


@lru_cache(maxsize=4096)
def _sem_any_step(task_dir: Path, step: int) -> tuple[str, str]:
    """Like _sem_step, but an earlier step's page may serve as the base when that is much
    cheaper (going back, closing a dialog): the change list then says which step it builds on."""
    kind, body = _sem_step(task_dir, step)
    if step < 2:
        return kind, body
    urls, cur_tree = _urls(task_dir), _sem_tree(task_dir, step)
    best = tokens(body)
    for k in range(step - 1):
        alt = _sem.change_list_vs(_sem_tree(task_dir, k), cur_tree, urls.get(step - 1, ""),
                                  urls.get(step, ""), k)
        t = tokens(alt)
        if 2 * t < best:     # only switch base for a clear saving; vs-previous reads easier
            kind, body, best = "changes", alt, t
    return kind, body


def semantic_delta_any(task_dir: Path, step: int) -> Observation:
    """semantic_delta whose change lists may build on any earlier step's page."""
    out = []
    for s in range(step + 1):
        kind, body = _sem_any_step(task_dir, s)
        out.append((f"## step {s} ({'keyframe' if kind == 'keyframe' else 'changes'})", body))
    return _text("semantic_delta_any", _join(out))


METHODS.update({
    "semantic_delta_any": semantic_delta_any,
    "semantic_delta": semantic_delta,
    "semantic_delta_state": semantic_delta_state,
    "semantic_current": semantic_current,
})
DELTA_METHODS |= {"semantic_delta", "semantic_delta_state", "semantic_current", "semantic_delta_any"}


# --- controls skeleton (controls.py): interactive/stateful elements plus their structure -----
# The skeleton keeps the '# page' line, every interactive or stateful line and its ancestors
# (nameless item containers labelled from their content, e.g. li "buy milk"); link URLs and other
# content are dropped. The change lists are the semantic ones above (vs the previous step).

from . import controls as _ctl  # noqa: E402


@lru_cache(maxsize=4096)
def _controls(task_dir: Path, step: int, headings: bool = False) -> str:
    return _ctl.skeleton_tree(_sem_tree(task_dir, step), _urls(task_dir).get(step, ""), headings)


def _change_chunk(task_dir: Path, step: int) -> tuple[str, str]:
    urls = _urls(task_dir)
    return (f"## step {step} (changes since step {step - 1})",
            _sem.change_list(_sem_tree(task_dir, step - 1), _sem_tree(task_dir, step),
                             urls.get(step - 1, ""), urls.get(step, "")))


def controls_only(task_dir: Path, step: int) -> Observation:
    """Controls skeleton of the current step."""
    return _text("controls_only", _controls(task_dir, step))


def controls_headings(task_dir: Path, step: int) -> Observation:
    """Controls skeleton of the current step plus every heading."""
    return _text("controls_headings", _controls(task_dir, step, True))


def _controls_changes_chunks(task_dir: Path, step: int) -> list[tuple[str, str]]:
    chunks = [_change_chunk(task_dir, step)] if step > 0 else []
    chunks.append((f"## step {step} (current controls)", _controls(task_dir, step)))
    return chunks


def controls_changes(task_dir: Path, step: int) -> Observation:
    """Latest plain-words change list (vs previous step) + current controls skeleton."""
    return _text("controls_changes", _join(_controls_changes_chunks(task_dir, step)))


def controls_changes_history(task_dir: Path, step: int) -> Observation:
    """Step-0 controls skeleton + every change list 1..step (never a full keyframe) + the current
    controls skeleton."""
    chunks = [("## step 0 (controls)", _controls(task_dir, 0))]
    chunks += [_change_chunk(task_dir, s) for s in range(1, step + 1)]
    if step > 0:
        chunks.append((f"## step {step} (current controls)", _controls(task_dir, step)))
    return _text("controls_changes_history", _join(chunks))


@lru_cache(maxsize=1024)
def _viewport_text(task_dir: Path, step: int) -> str:
    tree = _sem.parse(_read(step_dir(task_dir, step) / "aria_viewport.txt"), _hosts(task_dir).get(step, ""))
    return _ctl.visible_text(tree)


def controls_changes_text(task_dir: Path, step: int) -> Observation:
    """controls_changes plus the non-interactive text visible in the viewport."""
    chunks = _controls_changes_chunks(task_dir, step)
    chunks.append((f"## step {step} (visible text)", _viewport_text(task_dir, step)))
    return _text("controls_changes_text", _join(chunks))


METHODS.update({
    "controls_only": controls_only,
    "controls_headings": controls_headings,
    "controls_changes": controls_changes,
    "controls_changes_history": controls_changes_history,
    "controls_changes_text": controls_changes_text,
})
DELTA_METHODS |= {"controls_changes", "controls_changes_history", "controls_changes_text"}


# --- labeled controls skeleton (controls.labeled_tree): controls + headings + the text that
# tells look-alike controls apart (field labels, item/row text, hints inside forms and dialogs).

@lru_cache(maxsize=4096)
def _labeled(task_dir: Path, step: int) -> str:
    return _ctl.labeled_tree(_sem_tree(task_dir, step), _urls(task_dir).get(step, ""))


def controls_labeled(task_dir: Path, step: int) -> Observation:
    """Labeled controls skeleton of the current step."""
    return _text("controls_labeled", _labeled(task_dir, step))


def controls_labeled_changes(task_dir: Path, step: int) -> Observation:
    """Latest plain-words change list (vs previous step) + current labeled controls skeleton."""
    chunks = [_change_chunk(task_dir, step)] if step > 0 else []
    chunks.append((f"## step {step} (current controls)", _labeled(task_dir, step)))
    return _text("controls_labeled_changes", _join(chunks))


METHODS.update({
    "controls_labeled": controls_labeled,
    "controls_labeled_changes": controls_labeled_changes,
})
DELTA_METHODS |= {"controls_labeled_changes"}
