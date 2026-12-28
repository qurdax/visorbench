"""Ground-truth NEXT-action targets for the perception-floor experiment.

For a scripted step k (1-based, as in meta.json) the observation is the compact ARIA snapshot
of step k-1 (represent._compact_snap(..., "aria.txt", "short"), first line "# page <url>").
A Target names the single compact line holding the element the scripted Playwright locator
acts on at step k.

Matching: a line is stripped of its indentation and split into a role token (first word) and
the rest; the line matches when the token equals `role` and `name_re` re.search-es the rest
(case-insensitive). `nth` picks among matches in document order. Names are anchored with ^
because bare text lines can start with a role-looking word (todomvc: "a real TodoMVC app.").
Lines that compact() leaves in quoted YAML form (names containing ": ", e.g.
`- 'link "Full Moon over Noah’s Ark: ..."':`) are parsed too, so they match by real role.

Targets come from two sources: `_auto()` parses get_by_role(role, name=..., exact=...) plus
.first/.nth(i) out of the task lambdas, and `_MANUAL` hand-maps CSS locators, regex names and
nested locators after inspecting the snapshot at step k-1. `_MANUAL` wins over `_auto()`.

Run `uv run python -m visorbench.floor_targets` to validate every target against the dataset.
"""

import inspect
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .compact import ROLE


@dataclass(frozen=True)
class Target:
    action: str  # "click" | "type" | "select" | "check"
    role: str  # compact role token, e.g. "a", "btn", "input", "cb", "select", "tab", "li"
    name_re: str  # re.search (case-insensitive) against the rest of the line after the role
    nth: int = 0  # nth match in document order


# --- exclusions ---------------------------------------------------------------------------

EXCLUDED: dict[tuple[str, int], str] = {
    ("bookstore", 3): "go_back",
    ("hackernews", 3): "goto",
    ("hackernews", 5): "go_back",
    ("wikipedia", 1): "wheel-scroll",
    ("wikipedia", 3): "keyboard-only (press Enter in search box to submit)",
    ("wikipedia", 4): "wheel-scroll",
    ("wikipedia", 5): "go_back",
    ("internet_widgets", 3): "go_back",
    ("internet_dynamic", 5): "goto",
    ("internet_dialogs", 4): "goto",
    ("demoqa_widgets", 5): "goto",
    ("react_docs", 4): "keyboard-only (Enter picks highlighted suggestion)",
    ("react_docs", 5): "wheel-scroll",
    ("mdn_menus_search", 3): "keyboard-only (Escape closes menu)",
    ("mdn_menus_search", 7): "wheel-scroll",
    ("github_repo", 4): "goto",
    ("playwright_docs", 5): "keyboard-only (Enter picks highlighted suggestion)",
}


# --- hand-mapped targets ------------------------------------------------------------------

_MANUAL: dict[tuple[str, int], Target] = {
    # todomvc: .new-todo fill + Enter == type into the new-todo textbox.
    ("todomvc", 1): Target("type", "input", r"^What needs to be done\?"),
    ("todomvc", 2): Target("type", "input", r"^What needs to be done\?"),
    ("todomvc", 3): Target("type", "input", r"^What needs to be done\?"),
    # .todo-list li .toggle .first: per-item toggles are all "cb Toggle Todo"; the first one
    # (not "❯Mark all as complete", which is outside .todo-list).
    ("todomvc", 4): Target("check", "cb", r"^Toggle Todo\b", 0),
    # bookstore: article.product_pod h3 a. Each pod has an image link then the h3 link; the h3
    # link carries the (possibly truncated) title. Pod 1 title is short, so image link and h3
    # link share the name: nth=1 is the h3 one.
    ("bookstore", 2): Target("click", "a", r"^It's Only the Himalayas$", 1),
    # Pod 2's h3 link has the truncated title (its image link is a quoted full-title line).
    ("bookstore", 4): Target("click", "a", r"^Full Moon over Noah’s \.\.\.$", 0),
    # quotes_login: #username is the first textbox (labelled oddly "Username Password"),
    # #password is the second textbox, which has no accessible name -> nth among inputs.
    ("quotes_login", 2): Target("type", "input", r"^Username\b", 0),
    ("quotes_login", 3): Target("type", "input", r"", 1),
    ("quotes_login", 4): Target("click", "btn", r"^Login$"),  # input[type=submit]
    # a.tag has_text love .first: first tag link inside a quote (before the top-ten box).
    ("quotes_login", 6): Target("click", "a", r"^love$", 0),
    ("wikipedia", 2): Target("type", "search", r"^Search Wikipedia"),  # input[name=search]
    # internet_widgets: #dropdown is the only (unnamed) combobox.
    ("internet_widgets", 2): Target("select", "select", r"", 0),
    # #checkboxes input: two unnamed checkboxes -> nth among cb lines. uncheck counts as check.
    ("internet_widgets", 5): Target("check", "cb", r"", 0),
    ("internet_widgets", 6): Target("check", "cb", r"", 1),
    ("internet_dialogs", 5): Target("type", "input", r"^Username\b"),  # #username
    ("internet_dialogs", 6): Target("type", "input", r"^Password\b"),  # #password
    ("internet_dialogs", 7): Target("click", "btn", r"^\W*Login$"),  # name starts with an icon glyph
    # saucedemo
    ("saucedemo_checkout", 1): Target("type", "input", r"^Username\b"),
    ("saucedemo_checkout", 2): Target("type", "input", r"^Password\b"),
    ("saucedemo_checkout", 3): Target("click", "btn", r"^Login$"),  # #login-button
    ("saucedemo_checkout", 4): Target("select", "select", r"^Sort products"),
    # .inventory_item button: the "View details" elements are role=button but not <button>
    # (step 5 shows the first item's Add-to-cart turned into Remove), so .first is the first
    # "Add to cart"; at step 5 .nth(1) is the second item's button, now the first remaining
    # "Add to cart" (the first item's button reads "Remove").
    ("saucedemo_checkout", 5): Target("click", "btn", r"^Add to cart$", 0),
    ("saucedemo_checkout", 6): Target("click", "btn", r"^Add to cart$", 0),
    ("saucedemo_checkout", 7): Target("click", "btn", r"^Cart\b"),  # .shopping_cart_link
    ("saucedemo_checkout", 8): Target("click", "btn", r"^Checkout$"),  # #checkout
    ("saucedemo_menu", 1): Target("type", "input", r"^Username\b"),
    ("saucedemo_menu", 2): Target("type", "input", r"^Password\b"),
    ("saucedemo_menu", 3): Target("click", "btn", r"^Login$"),
    # .inventory_item_name .first: the name element, whose line is "View details for X" + text X
    # (the preceding image button lacks the trailing text).
    ("saucedemo_menu", 4): Target("click", "btn", r"^View details for Sauce Labs Backpack Sauce Labs Backpack$"),
    ("saucedemo_menu", 5): Target("click", "btn", r"^Add to cart$"),  # button[id^=add-to-cart]
    ("saucedemo_menu", 6): Target("click", "btn", r"^Back to products$"),  # #back-to-products
    # demoqa text-box form
    ("demoqa_widgets", 1): Target("type", "input", r"^Full Name\b"),  # #userName
    ("demoqa_widgets", 2): Target("type", "input", r"^name@example\.com\b"),  # #userEmail
    ("demoqa_widgets", 3): Target("type", "input", r"^Current Address\b"),  # #currentAddress
    ("demoqa_widgets", 4): Target("click", "btn", r"^Submit$"),  # #submit
    # keyboard.type into the search box the previous step opened and focused: the focused
    # searchbox is the target element, so these count as "type".
    ("react_docs", 3): Target("type", "search", r"^Search$"),
    ("mdn_menus_search", 5): Target("type", "select", r"^Search$"),  # MDN uses combobox "Search"
    ("playwright_docs", 4): Target("type", "search", r"^Search$"),
    # listbox "Search results" > link .first
    ("mdn_menus_search", 6): Target("click", "a", r"^Learn web development / Core / CSS layout Flexbox$"),
    # nav "Repository" > link name=/^Issues/ (the repo tab, which precedes any other Issues link)
    ("github_repo", 5): Target("click", "a", r"^Issues \(\d+\)"),
    ("github_repo", 6): Target("click", "a", r"^Pull requests \(\d+\)"),
    ("playwright_docs", 6): Target("click", "a", r"^Next\b"),  # a.pagination-nav__link--next
}


# --- automatic pre-fill from get_by_role(...) in the task source --------------------------

_GBR = re.compile(r"""get_by_role\(\s*"(\w+)"\s*,\s*name\s*=\s*"((?:[^"\\]|\\.)*)"(\s*,\s*exact\s*=\s*True)?\s*\)"""
                  r"""((?:\.first|\.nth\(\d+\))?)\.(click|fill|check|uncheck|select_option)\(""")
_ACTION = {"click": "click", "fill": "type", "check": "check", "uncheck": "check", "select_option": "select"}


def _auto_target(fn) -> Target | None:
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return None
    hits = _GBR.findall(src)
    if len(hits) != 1:  # a lambda's source is its whole line; require one unambiguous call
        return None
    role, name, exact, pick, verb = hits[0]
    m = re.search(r"\d+", pick)
    end = r"(?:\s+\[|$)" if exact else ""
    return Target(_ACTION[verb], ROLE.get(role, role) or role, r"^\s*" + re.escape(name) + end,
                  int(m.group()) if m else 0)


def _auto() -> dict[tuple[str, int], Target]:
    from .tasks import TASKS
    from .tasks_extra import EXTRA_TASKS
    out = {}
    for task in [*TASKS, *EXTRA_TASKS]:
        for k, (_, fn) in enumerate(task.steps, 1):
            t = _auto_target(fn)
            if t is not None:
                out[(task.name, k)] = t
    return out


TARGETS: dict[tuple[str, int], Target] = {
    key: t for key, t in {**_auto(), **_MANUAL}.items() if key not in EXCLUDED
}


# Targets whose locator is itself positional (.first / .nth(i) / CSS first match) over several
# same-name elements: several matches are expected and nth pins the element, so not ambiguous.
POSITIONAL: frozenset[tuple[str, int]] = frozenset({
    ("todomvc", 4),  # .todo-list li .toggle .first among 3 "Toggle Todo"
    ("bookstore", 2),  # image link + h3 link share the name; nth=1 is the h3 link
    ("hackernews", 2),  # link "past" .first: top nav, before per-story "past" links
    ("quotes_login", 6),  # a.tag love .first: first quote's tag
    ("internet_dynamic", 4),  # button "Delete" .first
    ("internet_widgets", 5),  # #checkboxes input .first (unnamed)
    ("internet_widgets", 6),  # #checkboxes input .nth(1) (unnamed)
    ("quotes_login", 3),  # second (unnamed) textbox
    ("playwright_docs", 1),  # tab "pnpm" .first: first of 6 install-command tab groups
    ("playwright_docs", 2),  # tab "yarn" .first
    ("react_docs", 6),  # link "Reference" .first: top nav, before sidebar link
    ("saucedemo_checkout", 5),  # .inventory_item button .first
    ("saucedemo_checkout", 6),  # .inventory_item button .nth(1) == first remaining Add to cart
})


# --- matching -----------------------------------------------------------------------------

_QUOTED = re.compile(r"""^- '([\w-]+)(?: "((?:[^"\\]|\\.)*)")?(.*?)'?:?$""")


def _split(line: str) -> tuple[str, str] | None:
    s = line.strip()
    if not s or s.startswith(("#", "@")):
        return None
    m = _QUOTED.match(s)
    if m:  # YAML-quoted line compact() did not rewrite
        role, name, rest = m.groups()
        rest = rest.rstrip("'").strip()
        return ROLE.get(role, role), " ".join(p for p in (name, rest) if p)
    tok, _, rest = s.partition(" ")
    return tok, rest


def _matches(compact_lines: list[str], t: Target) -> list[int]:
    rx = re.compile(t.name_re, re.IGNORECASE)
    out = []
    for i, line in enumerate(compact_lines):
        sp = _split(line)
        if sp and sp[0] == t.role and rx.search(sp[1]):
            out.append(i)
    return out


def find_target_line(compact_lines: list[str], t: Target) -> int | None:
    hits = _matches(compact_lines, t)
    return hits[t.nth] if t.nth < len(hits) else None


# --- validation ---------------------------------------------------------------------------

def _all_steps(dataset: Path) -> list[tuple[str, int, dict]]:
    out = []
    for meta in sorted(dataset.glob("*/meta.json")):
        if meta.parent.name.startswith("ho_"):  # held-out tasks: floor_targets_heldout.validate
            continue
        m = json.loads(meta.read_text())
        for s in m["steps"]:
            if s["step"] >= 1:
                out.append((meta.parent.name, s["step"], s))
    return out


def validate(dataset: Path = Path("dataset")) -> list[dict]:
    """One row per scripted step: status ok | zero | ambiguous | excluded | unmapped | error.

    ok: the target resolves to a line. zero: no line matches (or nth out of range).
    ambiguous: several lines match and the target is not in POSITIONAL (nth was not chosen to
    pin one of several same-name elements). n_matches > 1 with ok means positional.
    """
    from .represent import _compact_snap
    rows = []
    for task, k, s in _all_steps(dataset):
        row = {"task": task, "k": k, "action_desc": s.get("action", ""), "status": "", "line": None,
               "text": "", "n_matches": 0, "target": TARGETS.get((task, k)), "reason": ""}
        if s.get("error"):
            row.update(status="error", reason=f"step error: {s['error']}")
        elif (task, k) in EXCLUDED:
            row.update(status="excluded", reason=EXCLUDED[(task, k)])
        elif (task, k) not in TARGETS:
            row.update(status="unmapped")
        else:
            t = TARGETS[(task, k)]
            lines = _compact_snap(dataset / task, k - 1, "aria.txt", "short").splitlines()
            hits = _matches(lines, t)
            idx = hits[t.nth] if t.nth < len(hits) else None
            row["n_matches"] = len(hits)
            if idx is None:
                row["status"] = "zero"
            else:
                row.update(line=idx, text=lines[idx].strip(),
                           status="ambiguous" if len(hits) > 1 and (task, k) not in POSITIONAL else "ok")
        rows.append(row)
    return rows


def main() -> None:
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
    rows = validate(dataset)
    print(f"{'task':<20} {'k':>2} {'status':<10} {'n':>2} {'line':>5}  text / reason")
    for r in rows:
        tail = r["text"][:70] if r["text"] else r["reason"]
        print(f"{r['task']:<20} {r['k']:>2} {r['status']:<10} {r['n_matches']:>2} "
              f"{'' if r['line'] is None else r['line']:>5}  {tail}")
    from collections import Counter
    c = Counter(r["status"] for r in rows)
    eligible = sum(1 for r in rows if r["status"] in ("ok", "zero", "ambiguous"))
    print(f"\nsteps={len(rows)} eligible={eligible} ok={c['ok']} zero={c['zero']} "
          f"ambiguous={c['ambiguous']} excluded={c['excluded']} error={c['error']} "
          f"unmapped={c['unmapped']}")
    reasons = Counter(r["reason"].split(" (")[0] for r in rows if r["status"] == "excluded")
    print("excluded by reason: " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))


if __name__ == "__main__":
    main()
