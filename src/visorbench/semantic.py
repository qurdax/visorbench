"""Semantic deltas: page changes written as plain-words statements instead of line-number edits.

A line-number diff ("-12:40", "+12 text") asks the reader to rebuild the new page in its head.
A semantic change list states each change directly, with no line numbers:

  page: same                                    (or: page: navigated <old url> -> <new url>)
  changed (in ul > li "buy milk"): cb "Toggle Todo": (none) -> [checked]
  changed (in main): text "1 item left" -> "2 items left"
  added (in ul, after li "write spec"):
   li
    cb Toggle Todo
    ship v0.1
  removed (in ul): li "buy milk"
  moved (in main): btn "Sauce Labs Onesie" now after btn "Sauce Labs Backpack"

Added subtrees are written in the compact syntax of compact.py (1 space per nesting level),
indented under their "added" line. Every added or changed text appears verbatim, so a
string-presence oracle can still credit it.

The encoder is deterministic: the two snapshots are parsed into trees and children are aligned
by subtree signature (difflib), then unmatched siblings are paired by role/similarity.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from .compact import LINE, ROLE, compact

_QUOTED = re.compile(r"^(\s*)- '(.*)'(:?)$")
_ATTR = re.compile(r"\[([^\]]*)\]")
_REST = re.compile(r"^((?:\s*\[[^\]]*\])*)\s*:?\s*(.*)$")
# Roles that name an element well enough to identify a container they sit in.
_LABEL_PREF = {"heading": 0, "link": 1, "text": 2, "paragraph": 2, "cell": 2, "button": 3,
               "checkbox": 4, "radio": 4, "img": 5}
_LONG_TEXT = 80        # texts longer than this rank below buttons as labels
_SMALL = 14            # containers up to this many lines get a label derived from their content
_LABEL_MAX = 48        # max characters of a derived label
_MAX_LISTED = 12       # removed/moved entries listed per parent before summarising
STATE_ROLES = {"checkbox", "radio", "switch", "textbox", "combobox", "searchbox", "slider",
               "spinbutton", "tab", "option", "menuitemcheckbox", "menuitemradio", "treeitem"}
STATE_ATTRS = {"checked", "selected", "expanded", "pressed", "disabled", "active"}


@dataclass(eq=False)
class Node:
    role: str = "root"
    name: str | None = None
    attrs: tuple[str, ...] = ()
    value: str = ""
    line: str = ""                      # the element's own line in compact syntax
    children: list[Node] = field(default_factory=list)
    parent: Node | None = None
    _sig: str | None = None
    _size: int | None = None

    @property
    def sig(self) -> str:
        """Identity of the whole subtree (own line + children), used to align siblings."""
        if self._sig is None:
            self._sig = self.line + "\x00" + "\x01".join(c.sig for c in self.children) + "\x02"
        return self._sig

    @property
    def size(self) -> int:
        if self._size is None:
            self._size = 1 + sum(c.size for c in self.children)
        return self._size

    @property
    def short_role(self) -> str:
        if self.role == "/url":
            return "url"
        return ROLE.get(self.role, self.role) or "text"

    @property
    def ident(self) -> str | None:
        """What identifies the element: its accessible name, or its text for nameless nodes."""
        if self.name is not None:
            return self.name
        return self.value or None

    @property
    def state(self) -> str:
        """Everything but the identity: attributes, plus the value of a named element."""
        parts = [f"[{a}]" for a in self.attrs]
        if self.name is not None and self.value:
            parts.append(self.value)
        return " ".join(parts)

    def lines(self, depth: int = 0) -> list[tuple[int, str]]:
        out = [(depth, self.line)]
        for c in self.children:
            out += c.lines(depth + 1)
        return out


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] == '"':
        s = s[1:-1]
    return s.replace('\\"', '"')


def parse(aria: str, host: str) -> Node:
    """Parse a Playwright ARIA snapshot into a tree; each node keeps its compact line."""
    root = Node()
    stack: list[tuple[int, Node]] = [(-1, root)]
    for raw in aria.splitlines():
        if not raw.strip():
            continue
        q = _QUOTED.match(raw)
        if q:   # YAML-quoted item, e.g. - 'row "a: b"':  -> - row "a: b":
            raw = f"{q.group(1)}- {q.group(2).replace(chr(39) * 2, chr(39))}{q.group(3)}"
        m = LINE.match(raw)
        if m:
            ind, role, name, rest, _ = m.groups()
            depth = len(ind) // 2
            rm = _REST.match(rest.strip())
            attrs = tuple(a for a in _ATTR.findall(rm.group(1)) if not a.startswith("ref="))
            value = _unquote(rm.group(2)) if role != "/url" else rm.group(2).strip()
            name = name.replace('\\"', '"') if name is not None else None
            node = Node(role=role, name=name, attrs=attrs, value=value,
                        line=compact(raw.strip(), host, "short").strip())
        else:   # continuation text that is not an ARIA list item
            depth = (len(raw) - len(raw.lstrip())) // 2
            node = Node(role="text", value=raw.strip(), line=raw.strip())
        while stack[-1][0] >= depth:
            stack.pop()
        parent = stack[-1][1]
        node.parent = parent
        parent.children.append(node)
        stack.append((depth, node))
    return root


# --------------------------------------------------------------------------- labels and context

def _clip(s: str, n: int = _LABEL_MAX) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def derived_label(node: Node) -> str | None:
    """Own name, or (for small nameless containers) the best name/text found inside."""
    if node.ident is not None and node.role != "/url":
        return node.ident
    if node.size > _SMALL:
        return None
    best, best_rank = None, 99
    stack = list(reversed(node.children))
    while stack:
        n = stack.pop()
        if n.role != "/url" and n.ident:
            rank = _LABEL_PREF.get(n.role, 6)
            if rank == 2 and len(n.ident) > _LONG_TEXT:
                rank = 5
            if rank < best_rank:
                best, best_rank = n.ident, rank
        stack.extend(reversed(n.children))
    return best


def show(node: Node, label: str | None = None, clip: bool = True) -> str:
    """Short reference to an element: role plus quoted name or derived label."""
    if node.role == "root":
        return "page"
    label = label if label is not None else derived_label(node)
    if not label:
        return node.short_role
    return f'{node.short_role} "{_clip(label) if clip else label}"'


def context(node: Node) -> str:
    """'in a > b "X"': up to two informative ancestors, nearest last."""
    chain, n = [], node.parent
    while n is not None and n.role != "root":
        chain.append(n)
        n = n.parent
    picked = []
    for a in chain:                       # nearest first
        lab = derived_label(a)
        if lab or a.role not in ("generic", "group", "none", "presentation"):
            picked.append(show(a, lab))
        if len(picked) == 2:
            break
    return "in " + " > ".join(reversed(picked)) if picked else "top level"


def has_labeled_ancestor(node: Node) -> bool:
    n = node.parent
    while n is not None and n.role != "root":
        if derived_label(n):
            return True
        n = n.parent
    return False


def anchor(node: Node) -> str | None:
    """Nearest preceding named sibling, used when ancestors do not identify the element."""
    sibs = node.parent.children if node.parent else []
    i = next((k for k, s in enumerate(sibs) if s is node), 0)
    fallback = None
    for s in reversed(sibs[max(0, i - 4):i]):
        if s.name:
            return show(s, s.name)
        if fallback is None and derived_label(s):
            fallback = show(s)
    return fallback


# --------------------------------------------------------------------------- diff

@dataclass
class _Ops:
    out: list[str] = field(default_factory=list)


def _keys(n: Node) -> list[tuple[str, str | None]]:
    out = []
    for c in n.children:
        out.append((c.role, c.ident))
        out += _keys(c)
    return out


def _similar(a: Node, b: Node) -> float:
    """Share of descendants with the same role and name/text (attributes and values ignored)."""
    la, lb = _keys(a), _keys(b)
    if not la and not lb:
        return 1.0
    return difflib.SequenceMatcher(None, la, lb, autojunk=False).ratio()


def _is_list(n: Node) -> bool:
    """A container whose children are mostly containers themselves (list, table, menu...):
    two such containers on the same line are compared item by item, never replaced whole."""
    return bool(n.children) and 2 * sum(1 for c in n.children if c.children) >= len(n.children)


def _fmt_state(s: str) -> str:
    return s if s else "(none)"


def _changed(old: Node, new: Node, ops: _Ops) -> None:
    where = context(new)
    if not has_labeled_ancestor(new):
        a = anchor(new)
        if a:
            where += f", after {a}"
    r = new.short_role
    if old.ident == new.ident:
        ident = f' "{new.ident}"' if new.ident is not None else ""
        ops.out.append(f"changed ({where}): {r}{ident}: {_fmt_state(old.state)} -> {_fmt_state(new.state)}")
    else:
        o = f'"{old.ident}"' if old.ident is not None else "(none)"
        n = f'"{new.ident}"' if new.ident is not None else "(none)"
        if old.state or new.state:
            o += f" {old.state}" if old.state else ""
            n += f" {new.state}" if new.state else ""
        ops.out.append(f"changed ({where}): {r} {o} -> {n}")


def _added(parent: Node, run: list[Node], prev: Node | None, ops: _Ops) -> None:
    where = context(run[0])
    if prev is not None:
        where += f", after {show(prev)}"
    elif parent.children and parent.children[0] is run[0] and len(parent.children) > len(run):
        where += ", at start"
    body = [" " * (d + 1) + l for n in run for d, l in n.lines()]
    ops.out.append(f"added ({where}):\n" + "\n".join(body))


def _removed(parent_old: Node, nodes: list[Node], ops: _Ops) -> None:
    if not nodes:
        return
    where = context(nodes[0])
    items = []
    for n in nodes[:_MAX_LISTED]:
        lab = derived_label(n)
        if lab is None and n.size <= 4:   # small nameless block: list its lines
            items.append(" / ".join(l for _, l in n.lines()))
        elif n.size > 4 and n.ident is None and all(derived_label(c) for c in n.children[:8]):
            # nameless container: say which labelled items went with it
            kids = ", ".join(show(c) for c in n.children[:8])
            more = f", +{len(n.children) - 8} more" if len(n.children) > 8 else ""
            items.append(f"{n.short_role} with {kids}{more}")
        else:
            items.append(show(n, lab) + (f" (+{n.size - 1} nested lines)" if n.size > 6 else ""))
    more = f"; and {len(nodes) - _MAX_LISTED} more" if len(nodes) > _MAX_LISTED else ""
    ops.out.append(f"removed ({where}): " + "; ".join(items) + more)


def _diff_children(old: Node, new: Node, ops: _Ops) -> None:
    a, b = old.children, new.children
    sm = difflib.SequenceMatcher(None, [x.sig for x in a], [y.sig for y in b], autojunk=False)
    blocks = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not blocks:
        return
    # Moves: a subtree that disappears in one place and reappears unchanged in another.
    gone = {id(x): x for t, i1, i2, _, _ in blocks for x in a[i1:i2]}
    came = [y for t, _, _, j1, j2 in blocks for y in b[j1:j2]]
    by_sig: dict[str, list[Node]] = {}
    for x in gone.values():
        by_sig.setdefault(x.sig, []).append(x)
    moved: set[int] = set()
    moved_new: list[Node] = []
    for y in came:
        cands = by_sig.get(y.sig)
        if cands:
            x = cands.pop(0)
            moved.add(id(x))
            moved.add(id(y))
            moved_new.append(y)

    added_nodes: list[Node] = []
    removed_nodes: list[Node] = []
    for _, i1, i2, j1, j2 in blocks:
        olds = [x for x in a[i1:i2] if id(x) not in moved]
        news = [y for y in b[j1:j2] if id(y) not in moved]
        _pair(olds, news, ops, added_nodes, removed_nodes)

    _removed(old, removed_nodes, ops)
    # Group added siblings into contiguous runs (in new-tree order) with a position anchor.
    if added_nodes:
        ids = {id(n) for n in added_nodes}
        run: list[Node] = []
        prev: Node | None = None
        last_kept: Node | None = None
        for y in b:
            if id(y) in ids:
                if not run:
                    prev = last_kept
                run.append(y)
            else:
                if run:
                    _added(new, run, prev, ops)
                    run = []
                last_kept = y
        if run:
            _added(new, run, prev, ops)
    if moved_new:
        # Report contiguous runs of moved siblings (e.g. a re-sorted product card) as one item.
        where = context(moved_new[0])
        ids = {id(y) for y in moved_new}
        runs: list[tuple[int, int]] = []
        for k, y in enumerate(b):
            if id(y) in ids:
                if runs and runs[-1][1] == k:
                    runs[-1] = (runs[-1][0], k + 1)
                else:
                    runs.append((k, k + 1))
        items = []
        for k0, k1 in runs[:_MAX_LISTED]:
            what = show(b[k0]) + (f" (+{k1 - k0 - 1} following siblings)" if k1 - k0 > 1 else "")
            after = f"now after {show(b[k0 - 1])}" if k0 > 0 else "now first"
            items.append(f"{what} {after}")
        more = f"; and {len(runs) - _MAX_LISTED} more" if len(runs) > _MAX_LISTED else ""
        ops.out.append(f"moved ({where}): " + "; ".join(items) + more)


def _pair(olds: list[Node], news: list[Node], ops: _Ops, added: list[Node], removed: list[Node]) -> None:
    """Pair unmatched old/new siblings: same line -> recurse; same role -> changed; else add/remove."""
    def key(n: Node) -> tuple[str, str]:
        # nameless containers (li, g, ...) are told apart by the label derived from their content
        return n.line, ("" if n.ident is not None else (derived_label(n) or ""))

    sm = difflib.SequenceMatcher(None, [key(x) for x in olds], [key(y) for y in news], autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        xs, ys = olds[i1:i2], news[j1:j2]
        if tag == "equal":
            for x, y in zip(xs, ys):
                # same own line: recurse if named, or unless the contents are unrelated
                if x.ident is not None or _similar(x, y) >= 0.25:
                    _diff_children(x, y, ops)
                else:
                    removed.append(x)
                    added.append(y)
            continue
        # Pair in order: each old node with the first remaining new node of the same role.
        used: set[int] = set()
        for x in xs:
            match = None
            for k, y in enumerate(ys):
                if k in used or y.role != x.role:
                    continue
                if (not x.children and not y.children) or (x.ident is not None and x.ident == y.ident) \
                        or _similar(x, y) >= 0.6 or (x.line == y.line and _is_list(x) and _is_list(y)):
                    match = k
                break
            if match is None:
                removed.append(x)
                continue
            used.add(match)
            y = ys[match]
            if x.line != y.line:
                _changed(x, y, ops)
            _diff_children(x, y, ops)
        added.extend(y for k, y in enumerate(ys) if k not in used)


def changes(prev: Node, cur: Node) -> list[str]:
    """The change statements from `prev` to `cur`, in document order."""
    ops = _Ops()
    _diff_children(prev, cur, ops)
    return ops.out


def change_list(prev: Node, cur: Node, prev_url: str, cur_url: str) -> str:
    """Plain-words list of what changed from `prev` to `cur` (no line numbers)."""
    head = "page: same" if prev_url == cur_url else f"page: navigated {prev_url} -> {cur_url}"
    return "\n".join([head] + (changes(prev, cur) or ["no changes"]))


def change_list_vs(base: Node, cur: Node, prev_url: str, cur_url: str, base_step: int) -> str:
    """Change list against an EARLIER step's page (e.g. after going back), stated as such."""
    head = "page: same url" if prev_url == cur_url else f"page: navigated {prev_url} -> {cur_url}"
    ops = changes(base, cur)
    if not ops:
        return f"{head}\nthe page is now identical to step {base_step}"
    return "\n".join([head, f"the page is now step {base_step}'s page with these changes:"] + ops)


# --------------------------------------------------------------------------- current-state footer

def state_footer(cur: Node, max_items: int = 40) -> str:
    """Interactive/stateful elements of the current page: checked, selected, expanded, pressed,
    disabled, input values and headings, each with the element that identifies it."""
    items: list[str] = []
    stack = list(reversed(cur.children))
    while stack:
        n = stack.pop()
        stack.extend(reversed(n.children))
        attrs = {a.split("=")[0] for a in n.attrs}
        if n.role == "option" and "selected" not in attrs:
            continue
        if n.role == "tab" and "selected" not in attrs:
            continue
        if not (n.role in STATE_ROLES or n.role == "heading" or attrs & STATE_ATTRS):
            continue
        st = " ".join(f"[{a}]" for a in n.attrs)
        if n.role in ("checkbox", "radio", "switch", "menuitemcheckbox", "menuitemradio") \
                and "checked" not in attrs:
            st = (st + " [unchecked]").strip()
        if n.role in ("textbox", "searchbox", "combobox", "spinbutton", "slider"):
            st = (st + f" = {n.value}" if n.value else st + " = (empty)").strip()
        line = f"{show(n, n.name, clip=False) if n.name else show(n)} {st}".rstrip()
        if n.role != "heading":
            # name the element's container when its own name is generic (e.g. 'Toggle Todo')
            p = n.parent
            lab = derived_label(p) if p is not None and p.role != "root" else None
            if lab and lab != n.name:
                line += f"  ({show(p, lab)})"
        items.append(line)
    if not items:
        return "(no interactive or stateful elements)"
    extra = f"\n... and {len(items) - max_items} more" if len(items) > max_items else ""
    return "\n".join(items[:max_items]) + extra
