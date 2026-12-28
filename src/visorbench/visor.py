"""Page Change Protocol (PCP) v0.1 reference emitter.

See SPEC.rst for the format. In short, every observation of a page is one of:

  keyframe   the current page in compact syntax (compact.py), with its state ID
  delta      a base state ID, a plain-words change list vs that base (semantic.py),
             and the current page in compact syntax (the measured `semantic_current` content)
  cached     only "state <id> (cached)": the receiver already holds that exact state

A state ID is a short content hash of the normalized compact view (see `state_id`), so two
observations of the same page content get the same ID in any session, like an HTTP ETag.

Live use (Playwright sync API):

    from visorbench.visor import Visor
    visor = Visor(page)               # page: playwright.sync_api.Page
    obs = visor.observe()             # call after every action
    obs.text, obs.tokens, obs.state_id, obs.base_id, obs.json

Offline use (recorded dataset steps, no network):

    from visorbench.visor import offline
    for obs in offline("dataset/todomvc"):
        print(obs.text)
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import semantic as sem
from .compact import compact
from .measure import tokens

VERSION = "0.1"
ID_LEN = 12          # hex characters of the SHA-256 digest shown as the state ID (48 bits)

# One-time legend for the model's system prompt (not repeated per observation).
PREAMBLE = (
    "Page observations use the Page Change Protocol. Each starts with '## state <id> (...)'.\n"
    "(keyframe) / (current page): the whole page in compact syntax.\n"
    "(changes since <base>): what changed vs state <base>, in plain words.\n"
    "(cached): the page is exactly state <id>, shown to you earlier.")


# --------------------------------------------------------------------------- state IDs

def normalize(view: str) -> str:
    """Canonical form of a compact view: NFC, LF line ends, no trailing spaces, no blank lines."""
    view = unicodedata.normalize("NFC", view).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in view.split("\n") if line.strip())


def state_digest(compact_text: str) -> str:
    """Full SHA-256 hex digest of the normalized compact view (for shared stores)."""
    return hashlib.sha256(normalize(compact_text).encode("utf-8")).hexdigest()


def state_id(compact_text: str) -> str:
    """Short state ID: the first ID_LEN hex characters of `state_digest`."""
    return state_digest(compact_text)[:ID_LEN]


def compact_view(aria: str, url: str) -> str:
    """The compact view of a page as used by represent.py: '# page <url>' + compact snapshot."""
    return f"# page {url}\n{compact(aria, urlsplit(url).netloc, 'short')}"


# --------------------------------------------------------------------------- observations

@dataclass
class VisorObservation:
    kind: str                       # "keyframe" | "delta" | "cached"
    state_id: str
    base_id: str | None
    url: str
    text: str                       # model-facing text form
    events: list[str] = field(default_factory=list)
    view: str | None = None         # compact view sent (full or viewport), None if cached
    view_scope: str = "full"
    page: str | None = None         # "page: same" or "page: navigated A -> B" (delta only)
    tokens: int = 0

    @property
    def json(self) -> dict[str, Any]:
        """Tool-facing JSON envelope (see SPEC.rst, 'JSON envelope')."""
        return {
            "pcp": VERSION,
            "kind": self.kind,
            "state": self.state_id,
            "base": self.base_id,
            "url": self.url,
            "page": self.page.removeprefix("page: ") if self.page else None,
            "events": [{"type": e.split(" ", 1)[0].rstrip(":"), "text": e} for e in self.events],
            "view": self.view,
            "view_scope": self.view_scope,
            "tokens": self.tokens,
        }

    def dumps(self) -> str:
        return json.dumps(self.json, ensure_ascii=False)


@dataclass
class _State:
    tree: sem.Node
    url: str
    view: str


class Visor:
    """Turns successive page snapshots into PCP observations.

    page        a Playwright sync `Page`, or None when snapshots are fed in with `observe_snapshot`
    cache       optional mapping "<scope>/<state_id>" -> compact view: the states the receiver already holds.
                A state found in it is sent as "(cached)". The Visor adds every state it sends.
                Pass one dict to several Visors to model a shared cache. None disables cached refs.
    base        "previous" (default; the measured semantic_current behaviour) or "cheapest": use
                whichever state already sent in this session gives the shortest change list.
    keyframe_rule  if True, drop the change list when it costs at least as many tokens as the
                current view (send a keyframe instead). Off by default to match semantic_current.
    scope       key prefix for `cache` entries ("public", or a per-user/session name). States with
                user-specific content must only go to a cache scoped to that user; see SPEC.rst.
    view        "full" or "viewport" (live: capture.viewport_snapshot; offline: aria_viewport.txt).
                The state ID is always taken from the full view.
    """

    def __init__(self, page=None, cache: MutableMapping[str, str] | None = None,
                 base: str = "previous", keyframe_rule: bool = False, view: str = "full",
                 scope: str = "session"):
        if base not in ("previous", "cheapest") or view not in ("full", "viewport"):
            raise ValueError("base must be 'previous'|'cheapest', view must be 'full'|'viewport'")
        self.page = page
        self.cache = cache
        self.base = base
        self.keyframe_rule = keyframe_rule
        self.view = view
        self.scope = scope
        self.prev_id: str | None = None
        self.seen: dict[str, _State] = {}      # states sent in this session, by ID

    def observe(self) -> VisorObservation:
        """Snapshot the live page (same call as capture.py) and return the next observation."""
        aria = self.page.locator("body").aria_snapshot()
        vp = None
        if self.view == "viewport":
            from .capture import viewport_snapshot
            vp, _ = viewport_snapshot(self.page)
        return self.observe_snapshot(aria, self.page.url, vp)

    def observe_snapshot(self, aria: str, url: str, viewport_aria: str | None = None) -> VisorObservation:
        host = urlsplit(url).netloc
        view = compact_view(aria, url)
        sid = state_id(view)
        sent_view = view if viewport_aria is None else compact_view(viewport_aria, url)
        scope = "full" if viewport_aria is None else "viewport"

        key = f"{self.scope}/{sid}"
        if self.cache is not None and key in self.cache:
            text = f"## state {sid} (cached)"
            obs = VisorObservation("cached", sid, None, url, text, view_scope=scope)
        else:
            tree = sem.parse(aria, host)
            base_id, events = self._pick_base(tree, url)
            if base_id is not None and self.keyframe_rule and \
                    tokens("\n".join(events)) >= tokens(sent_view):
                base_id, events = None, []
            if base_id is None:
                text = f"## state {sid} (keyframe)\n{sent_view}"
                obs = VisorObservation("keyframe", sid, None, url, text, [], sent_view, scope)
            else:
                text = (f"## state {sid} (changes since {base_id})\n" + "\n".join(events)
                        + f"\n\n## state {sid} (current page)\n{sent_view}")
                obs = VisorObservation("delta", sid, base_id, url, text,
                                       [e for e in events[1:] if e != "no changes"], sent_view, scope,
                                       page=events[0])
            self.seen.setdefault(sid, _State(tree, url, view))
            if self.cache is not None:
                self.cache[key] = view
        if sid not in self.seen:      # a hit from a shared cache: keep it as a base for later
            self.seen[sid] = _State(sem.parse(aria, host), url, view)
        self.prev_id = sid
        obs.tokens = tokens(obs.text)
        return obs

    def _pick_base(self, tree: sem.Node, url: str) -> tuple[str | None, list[str]]:
        """(base ID, change-list lines incl. the 'page:' line), or (None, []) for a keyframe."""
        if self.prev_id is None or self.prev_id not in self.seen:
            return None, []
        cands = [self.prev_id] if self.base == "previous" else \
            [self.prev_id] + [k for k in self.seen if k != self.prev_id]
        best = None
        for k in cands:
            b = self.seen[k]
            body = sem.change_list(b.tree, tree, b.url, url)
            t = tokens(body)
            if best is None or t < best[0]:
                best = (t, k, body)
        return best[1], _split_events(best[2])


def _split_events(change_list: str) -> list[str]:
    """Split a change list into its 'page:' line and one string per event (an 'added' event
    keeps its indented subtree lines). 'no changes' stays as an event-free marker line."""
    out: list[str] = []
    for line in change_list.split("\n"):
        if out and line.startswith(" "):
            out[-1] += "\n" + line
        else:
            out.append(line)
    return out


# --------------------------------------------------------------------------- offline replay

def offline(task_dir: str | Path, steps: list[int] | None = None, visor: Visor | None = None,
            **kwargs) -> list[VisorObservation]:
    """Replay recorded steps (dataset/<task>/step_XX/aria.txt + meta.json URLs) through a Visor.
    Extra keyword arguments go to Visor(...) when no `visor` is given."""
    task_dir = Path(task_dir)
    meta = json.loads((task_dir / "meta.json").read_text())
    urls = {s["step"]: s.get("url") or "" for s in meta.get("steps", [])}
    if steps is None:
        steps = sorted(int(p.name[5:]) for p in task_dir.glob("step_[0-9]*") if p.is_dir())
    v = visor or Visor(None, **kwargs)
    out = []
    for s in steps:
        d = task_dir / f"step_{s:02d}"
        vp = (d / "aria_viewport.txt").read_text() if v.view == "viewport" else None
        out.append(v.observe_snapshot((d / "aria.txt").read_text(), urls.get(s, ""), vp))
    return out
