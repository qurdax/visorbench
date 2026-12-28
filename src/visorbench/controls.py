"""Controls skeleton: the interactive and stateful elements of a page, with the structure they sit in.

  # page https://demo.playwright.dev/todomvc/#/
  input What needs to be done?
  cb ❯Mark all as complete
  ul
   li "buy milk"
    cb Toggle Todo [checked]
   li "write spec"
    cb Toggle Todo
  ul
   li
    a All
  ...

Kept, in document order and in the compact syntax of compact.py:
  - the '# page <url>' line;
  - every interactive line: floor.INTERACTIVE (link, button, textbox, checkbox, combobox,
    option, tab, radio, switch, menuitem, searchbox) plus slider, spinbutton, treeitem and the
    menuitemcheckbox/menuitemradio roles;
  - every line carrying a state attribute (checked, selected, expanded, pressed, disabled, active);
  - all ancestors of those lines. A nameless ancestor that is a small item container (list item,
    row, cell, group, generic, article...) is written with a label taken from its own
    non-interactive content in quotes, e.g. 'li "buy milk"', so repeated generic controls
    ('Toggle Todo', 'Add to cart') stay attributable to their item;
  - for a nameless interactive element, its small content subtree (that content is its label);
  - optionally (headings=True) every heading line;
  - optionally (urls=True) the '@<url>' line under each kept link.

Line roles come from the parsed ARIA tree (semantic.parse), not from the compact text, because a
compact text line has no role marker and could be mistaken for one (e.g. text starting "a ").
Everything here is deterministic.
"""
from __future__ import annotations

from .compact import ROLE
from .floor import INTERACTIVE as _FLOOR_INTERACTIVE
from .semantic import STATE_ATTRS, Node, _clip, parse

_SHORT_TO_ROLE = {v: k for k, v in ROLE.items() if v}
INTERACTIVE_ROLES = ({_SHORT_TO_ROLE.get(r, r) for r in _FLOOR_INTERACTIVE}
                     | {"slider", "spinbutton", "treeitem", "menuitemcheckbox", "menuitemradio"})
# Nameless ancestors of these roles get a derived label; list-like containers (ul, table, tree,
# menu) do not, since a label from their first item would misname the whole list.
LABELED_CONTAINERS = {"listitem", "row", "cell", "gridcell", "group", "generic", "article",
                      "region", "figure", "paragraph", "form", "dialog", "section", "none"}
_TEXT_ROLES = {"text", "paragraph", "cell", "gridcell", "strong", "emphasis", "columnheader",
               "rowheader", "term", "definition", "code", "status", "alert"}
_SMALL = 14              # containers up to this many lines get a derived label
_NAMELESS_KEEP = 8       # content lines kept under a nameless interactive element
_LONG_TEXT = 80


def _attr_names(n: Node) -> set[str]:
    return {a.split("=")[0] for a in n.attrs}


def is_control(n: Node) -> bool:
    return n.role in INTERACTIVE_ROLES or bool(_attr_names(n) & STATE_ATTRS)


def _walk(n: Node):
    stack = list(reversed(n.children))
    while stack:
        x = stack.pop()
        yield x
        stack.extend(reversed(x.children))


def _label(n: Node, kept: set[int]) -> str | None:
    """Best non-interactive text inside a small nameless container (heading > short text > img)."""
    if n.size > _SMALL:
        return None
    best, rank = None, 99
    for x in _walk(n):
        if id(x) in kept or x.role == "/url" or is_control(x):
            continue
        ident = x.name if x.name is not None else (x.value or None)
        if not ident:
            continue
        r = 0 if x.role == "heading" else 1 if x.role in _TEXT_ROLES else 2 if x.role == "img" else 3
        if r == 1 and len(ident) > _LONG_TEXT:
            r = 3
        if r < rank:
            best, rank = ident, r
    return best


def skeleton_tree(root: Node, page_url: str, headings: bool = False, urls: bool = False) -> str:
    keep: set[int] = set()            # ids of nodes whose own line is kept
    extra: set[int] = set()           # content kept under nameless controls / urls of links
    for n in _walk(root):
        if is_control(n) or (headings and n.role == "heading"):
            keep.add(id(n))
            p = n.parent
            while p is not None and p.role != "root" and id(p) not in keep:
                keep.add(id(p))
                p = p.parent
            if is_control(n) and n.name is None and not n.value:
                content = [x for x in _walk(n) if x.role != "/url"][:_NAMELESS_KEEP]
                extra.update(id(x) for x in content)
            if urls and n.role == "link":
                extra.update(id(c) for c in n.children if c.role == "/url")
    out = [f"# page {page_url}"]

    def emit(n: Node, depth: int, parent_label: str | None) -> None:
        for c in n.children:
            if id(c) in keep:
                line, lab = c.line, None
                if c.name is None and not c.value and c.role in LABELED_CONTAINERS:
                    lab = _label(c, keep)
                    if lab and lab != parent_label:
                        line = f'{c.line or ROLE.get(c.role, c.role)} "{_clip(lab)}"'
                    else:
                        lab = parent_label if lab == parent_label else None
                out.append(" " * depth + line)
                emit(c, depth + 1, lab)
            elif id(c) in extra:
                out.append(" " * depth + c.line)
                emit(c, depth + 1, None)

    emit(root, 0, None)
    return "\n".join(out)


def skeleton(aria: str, host: str, page_url: str, headings: bool = False, urls: bool = False) -> str:
    """Controls skeleton of one ARIA snapshot, in compact syntax with a '# page' header."""
    return skeleton_tree(parse(aria, host), page_url, headings, urls)


def visible_text(root: Node, max_items: int = 120) -> str:
    """Non-interactive text of a snapshot (meant for the viewport snapshot): headings, text,
    paragraphs, cells, status/alert messages, one per line, de-duplicated, in document order."""
    seen, out = set(), []
    for n in _walk(root):
        if n.role == "/url" or is_control(n):
            continue
        if n.role == "heading" and n.name:
            t = f"h {n.name}"
        elif n.role in _TEXT_ROLES and (n.name or n.value):
            t = n.value if n.role == "text" or not n.name else n.name
            if n.role in ("status", "alert"):
                t = f"{n.role} {t}"
        else:
            continue
        t = " ".join(t.split())
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    if not out:
        return "(no visible text)"
    more = f"\n... and {len(out) - max_items} more" if len(out) > max_items else ""
    return "\n".join(out[:max_items]) + more


# --------------------------------------------------------------------------- labeled skeleton
LABELED_VERSION = "labeled-v2"

LABELED_SPEC = """Labeled controls view, version labeled-v2.

The view adds back the text that tells look-alike controls apart. Lines are kept verbatim (no
derived container labels), so the selection is a set of line indices into the compact snapshot.
Kept, in document order:
  - the '# page <url>' line, every control line (interactive role or state attribute) and every
    heading line; for a nameless control, its first content lines (its content is its label);
  (a) labels. A label is a sibling of the control (same parent) whose text, or the joined text
      of a small control-free subtree, is at most 60 characters. Only adjacent siblings are
      candidates, so text separated from a control by another control never labels it.
      - A label line belongs to the control that follows it. Text-entry and other value
        controls (textbox, searchbox, combobox, spinbutton, slider, listbox) take the sibling
        directly before them, and it is kept even when it repeats the control's name, so every
        field shows its own label line and a neighbour's label is never the nearest text above
        an unlabeled field.
      - Checkbox, radio and switch take the sibling directly after them, unless that text
        directly precedes a text-entry control (then it is that control's label); otherwise
        they fall back to the sibling directly before them.
      - Any other nameless control takes the sibling directly before it.
      - Each label serves at most one control: text-entry controls claim first, then toggles
        (following, then preceding), then the other nameless controls. A label already
        claimed is not attached again.
      - Outside text-entry controls, a label equal to the control's name is claimed but not
        shown (it adds nothing).
  (b) row context: for a control inside an unnamed item container (li, row, article, figure),
      the container's first text lines (about 80 characters); by default for every control
      (rows="all"), or only when another control on the page has the same role and name
      (rows="dup"). A duplicated control with no such container, not under a heading, gets the
      nearest preceding substantial sibling text (at least 12 characters, within 10 siblings).
  (d) form context: in a form, dialog or group holding text fields (widened to the smallest
      enclosing block of at most 40 lines), up to 12 short non-interactive text lines (hints,
      instructions), each clipped to about 120 characters; open dialogs always count.
  - every ancestor of a kept line.
Long kept text lines are shortened in the middle ("head … tail") so trailing parts such as an
author or a price survive. Everything is deterministic.
"""

INPUT_ROLES = {"textbox", "searchbox", "combobox", "spinbutton", "slider", "listbox",
               "checkbox", "radio", "switch"}
_TOGGLES = {"checkbox", "radio", "switch"}
_FIELD_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
ITEM_CONTAINERS = {"listitem", "row", "article", "figure"}
FORM_CONTAINERS = {"form", "dialog", "alertdialog", "group"}
_LABEL_MAX_CHARS = 60      # longest sibling text accepted as a label
_ROW_CHARS = 80            # row context budget
_CTX_MIN = 12              # shortest preceding text accepted as context for a duplicate
_CTX_LOOKBACK = 10         # preceding siblings scanned for that context
_FORM_CHARS = 120          # per-line cap for form context
_ZONE = 40                 # largest block (lines) widened to for form context
_ZONE_LINES = 12           # form-context lines kept per zone


def _elide(s: str, n: int) -> str:
    s = " ".join(s.split())
    if len(s) <= n:
        return s
    tail = max(12, n // 4)
    return s[: n - tail - 3].rstrip() + " … " + s[-tail:].lstrip()


def _own_text(n: Node) -> str | None:
    if n.role == "/url" or is_control(n):
        return None
    t = n.name if n.name is not None else (n.value or None)
    return " ".join(t.split()) if t and t.strip() else None


def _inside_control(n: Node, stop: Node | None = None) -> bool:
    p = n.parent
    while p is not None and p is not stop and p.role != "root":
        if is_control(p):
            return True
        p = p.parent
    return False


def _texts(n: Node, budget: int, limit: int = 6) -> list[Node]:
    """First text-bearing, non-interactive nodes inside n (pruned below any text taken and
    below controls), until about `budget` characters."""
    out, used = [], 0
    stack = list(reversed(n.children))
    while stack and used < budget and len(out) < limit:
        x = stack.pop()
        if x.role == "/url" or is_control(x):
            continue
        t = _own_text(x)
        if t:
            out.append(x)
            used += len(t)
            continue
        stack.extend(reversed(x.children))
    return out


def _sib_text(n: Node) -> str | None:
    """Text of a sibling: its own text, or the joined text of a small nameless subtree."""
    t = _own_text(n)
    if t:
        return t
    if is_control(n) or n.size > 4 or any(is_control(x) for x in _walk(n)):
        return None
    parts = [_own_text(x) for x in _walk(n)]
    joined = " ".join(p for p in parts if p)
    return joined or None


def _under_heading(n: Node) -> bool:
    p = n.parent
    while p is not None and p.role != "root":
        if p.role == "heading":
            return True
        p = p.parent
    return False


def labeled_nodes(root: Node, rows: str = "all") -> tuple[set[int], dict[int, int]]:
    """Ids of the nodes kept in the labeled skeleton, and a per-node character cap for text
    lines that must be shortened."""
    nodes = list(_walk(root))
    controls = [n for n in nodes if is_control(n)]
    count: dict[tuple, int] = {}
    for c in controls:
        k = (c.role, c.name or c.value or "")
        count[k] = count.get(k, 0) + 1
    keep: set[int] = set()
    cap: dict[int, int] = {}

    def add(x: Node, limit: int | None = None, subtree: bool = False) -> None:
        targets = [x] + ([y for y in _walk(x) if y.role != "/url"] if subtree else [])
        for y in targets:
            keep.add(id(y))
            if limit and _own_text(y) and len(y.line) > limit:
                cap[id(y)] = min(cap.get(id(y), limit), limit)

    headings_kept = []
    for n in nodes:
        if is_control(n):
            add(n)
            if n.name is None and not n.value:     # nameless control: its content is its label
                for x in [x for x in _walk(n) if x.role != "/url"][:_NAMELESS_KEEP]:
                    add(x)
        elif n.role == "heading":
            add(n)
            headings_kept.append(n)

    # (a) labels, claimed so that each label line serves at most one control
    claimed: set[int] = set()

    def sib_index(c: Node) -> tuple[list[Node], int]:
        sibs = c.parent.children if c.parent is not None else []
        return sibs, next(j for j, s in enumerate(sibs) if s is c)

    def label_of(s: Node) -> str | None:
        t = _sib_text(s)
        return t if t and len(t) <= _LABEL_MAX_CHARS else None

    def claim(c: Node, s: Node, show: bool = True) -> bool:
        if id(s) in claimed or label_of(s) is None:
            return False
        claimed.add(id(s))
        if show:
            add(s, subtree=True)
        return True

    def cname(c: Node) -> str:
        return " ".join((c.name or "").split())

    entry = [c for c in controls if c.role in INPUT_ROLES and c.role not in _TOGGLES]
    toggles = [c for c in controls if c.role in _TOGGLES]
    nameless = [c for c in controls if c.role not in INPUT_ROLES and not cname(c) and not c.value]
    for c in entry:
        sibs, i = sib_index(c)
        if i > 0:
            claim(c, sibs[i - 1])
    for c in toggles:
        sibs, i = sib_index(c)
        nxt = sibs[i + 1] if i + 1 < len(sibs) else None
        if nxt is not None and not (i + 2 < len(sibs) and sibs[i + 2].role in INPUT_ROLES
                                    and sibs[i + 2].role not in _TOGGLES):
            if claim(c, nxt, show=label_of(nxt) != cname(c)):
                continue
        if i > 0:
            claim(c, sibs[i - 1], show=label_of(sibs[i - 1]) != cname(c))
    for c in nameless:
        sibs, i = sib_index(c)
        if i > 0:
            claim(c, sibs[i - 1])

    for c in controls:
        sibs, i = sib_index(c)
        # (b) row context
        dup = count[(c.role, c.name or c.value or "")] > 1
        if not (dup or rows == "all"):
            continue
        box = c.parent
        while box is not None and box.role != "root" and box.role not in ITEM_CONTAINERS:
            box = box.parent
        if box is not None and box.role in ITEM_CONTAINERS:
            if box.name is None:
                for x in _texts(box, _ROW_CHARS):
                    add(x, _ROW_CHARS)
            continue
        if not dup or _under_heading(c):
            continue
        for s in reversed(sibs[max(0, i - _CTX_LOOKBACK):i]):
            t = _sib_text(s)
            if t and len(t) >= _CTX_MIN:
                if _own_text(s):
                    add(s, _ROW_CHARS)
                else:
                    for x in _texts(s, _ROW_CHARS):
                        add(x, _ROW_CHARS)
                break

    # (d) form context
    zones: dict[int, Node] = {}
    for c in controls:
        if c.role not in _FIELD_ROLES:
            continue
        z = c.parent
        while z is not None and z.role != "root" and z.role not in FORM_CONTAINERS:
            z = z.parent
        if z is None or z.role == "root":
            z = c.parent
        while z is not None and z.parent is not None and z.parent.role != "root" \
                and z.parent.size <= _ZONE:
            z = z.parent
        if z is not None and z.role != "root":
            zones[id(z)] = z
    for n in nodes:
        if n.role in ("dialog", "alertdialog") and any(is_control(x) for x in _walk(n)):
            zones[id(n)] = n
    heading_ids = {id(h) for h in headings_kept}
    for z in zones.values():
        taken = 0
        stack = list(reversed(z.children))
        while stack and taken < _ZONE_LINES:
            x = stack.pop()
            if x.role in ("/url", "img") or is_control(x) or id(x) in heading_ids:
                continue
            if _own_text(x):
                add(x, _FORM_CHARS)
                taken += 1
                continue
            stack.extend(reversed(x.children))

    # ancestors of everything kept
    for n in nodes:
        if id(n) in keep:
            p = n.parent
            while p is not None and p.role != "root" and id(p) not in keep:
                keep.add(id(p))
                p = p.parent
    return keep, cap


def labeled_tree(root: Node, page_url: str, rows: str = "all") -> str:
    """Labeled controls skeleton (controls + headings + labels + row/form context)."""
    keep, cap = labeled_nodes(root, rows)
    out = [f"# page {page_url}"]

    def emit(n: Node, depth: int) -> None:
        for c in n.children:
            if id(c) in keep:
                line = _elide(c.line, cap[id(c)]) if id(c) in cap else c.line
                out.append(" " * depth + line)
                emit(c, depth + 1)

    emit(root, 0)
    return "\n".join(out)


def labeled_lines(aria: str, host: str, page_url: str = "",
                  rows: str = "all") -> tuple[list[str], frozenset[int]]:
    """Labeled skeleton as a line selection over the compact snapshot.

    Returns (lines, view): `lines` is "# page <page_url>" followed by compact(aria, host,
    "short") one line per raw line (the same indexing as action_eval.compact_snap(...)
    .splitlines()), with over-long kept text lines shortened in place; `view` is the set of
    kept line indices (0 included), ready for floor.render(floor.Tree.build(lines), view).
    """
    from .compact import compact as _compact
    lines = [f"# page {page_url}"] + _compact(aria, host, "short").splitlines()
    raw = aria.splitlines()
    nonblank = [j + 1 for j, r in enumerate(raw) if r.strip()]
    root = parse(aria, host)
    keep, cap = labeled_nodes(root, rows)
    view = {0}
    for k, n in enumerate(_walk(root)):
        idx = nonblank[k]
        if id(n) in keep:
            view.add(idx)
            if id(n) in cap:
                d = len(lines[idx]) - len(lines[idx].lstrip(" "))
                lines[idx] = " " * d + _elide(lines[idx][d:], cap[id(n)])
    return lines, frozenset(view)


def labeled_view(aria: str, host: str, page_url: str = "", rows: str = "all") -> str:
    """Labeled skeleton text of one raw ARIA snapshot ('# page' header, compact syntax)."""
    return labeled_tree(parse(aria, host), page_url, rows)
