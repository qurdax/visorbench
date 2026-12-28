"""Next-action targets for the held-out traces (tasks_heldout.py), same contract as floor_targets.

Targets are found exactly as in floor_targets: `_auto_target()` parses get_by_role(...) calls out
of the task lambdas, and `HO_MANUAL` maps CSS locators, helper functions and positional picks by
hand after reading the compact snapshot of step k-1. HO_MANUAL wins over the automatic targets.

The held-out entries live in their own dicts and are merged into the floor_targets registry only
by `register()`, which the --heldout flags of floor.py and action_eval.py call. Nothing here
changes an existing entry, and without register() the registry is unchanged.

Run `uv run python -m visorbench.floor_targets_heldout` to validate every held-out target against
the dataset.
"""

import sys
from collections import Counter
from pathlib import Path

from . import floor_targets as ft
from .floor_targets import Target

HO_PREFIX = "ho_"

# Steps an agent could not do by picking one element of the snapshot. The held-out traces were
# written with element actions only, so this stays empty unless a step turns out otherwise.
HO_EXCLUDED: dict[tuple[str, int], str] = {}

HO_MANUAL: dict[tuple[str, int], Target] = {
    # eviltester HTML form: the text fields, checkboxes and radios have no accessible name; the
    # label text sits next to them in the table cell, so positions among same-role lines pin them.
    ("ho_eviltester_form", 1): Target("type", "input", r"", 0),  # input[name=username]
    ("ho_eviltester_form", 2): Target("type", "input", r"", 1),  # input[name=password]
    ("ho_eviltester_form", 3): Target("type", "input", r"^Comments\.\.\.$"),  # textarea
    ("ho_eviltester_form", 4): Target("check", "cb", r"", 0),  # value=cb1
    ("ho_eviltester_form", 5): Target("check", "rb", r"", 2),  # value=rd3
    ("ho_eviltester_form", 6): Target("select", "select", r"", 0),  # select[name=dropdown]
    # input[type=submit][value=submit]: the page also has an image input named "Submit" one row
    # above, which submits the same form; the target is the value=submit button (2nd match).
    ("ho_eviltester_form", 7): Target("click", "btn", r"^submit$", 1),
    # webscraper.io: side-menu links are all named "Navigation category" / "Navigation
    # subcategory" with the visible text as a child line.
    ("ho_webscraper_shop", 1): Target("click", "a", r"^Navigation category$", 0),  # Computers
    ("ho_webscraper_shop", 2): Target("click", "a", r"^Navigation subcategory$", 0),  # Laptops
    ("ho_webscraper_shop", 4): Target("click", "a", r"^Inspiron 15$", 0),  # .thumbnail .title nth(2)
    ("ho_webscraper_shop", 6): Target("click", "a", r"^Navigation category$", 1),  # Phones
    ("ho_webscraper_shop", 7): Target("click", "a", r"^Navigation subcategory$", 0),  # Touch
    # scrapethissite: names with ": " stay YAML-quoted in the compact snapshot.
    ("ho_scrapethis", 1): Target("click", "a", r"^Hockey Teams: Forms, Searching and Pagination$"),
    ("ho_scrapethis", 6): Target("click", "a", r"^Oscar Winning Films: AJAX and Javascript$"),
    ("ho_scrapethis", 5): Target("click", "a", r"^\W*Sandbox$"),  # name starts with an icon glyph
    ("ho_scrapethis", 7): Target("click", "a", r"^2012$"),
    # demoblaze
    ("ho_demoblaze", 1): Target("click", "a", r"^Laptops$"),
    ("ho_demoblaze", 2): Target("click", "a", r"^MacBook air$"),
    ("ho_demoblaze", 3): Target("click", "a", r"^Add to cart$"),
    ("ho_demoblaze", 4): Target("click", "a", r"^Cart$"),
    ("ho_demoblaze", 5): Target("click", "btn", r"^Place Order$"),
    ("ho_demoblaze", 6): Target("type", "input", r"\bName:$"),  # #name, quoted "Total: N Name:"
    ("ho_demoblaze", 7): Target("type", "input", r"^Credit card:"),  # #card
    ("ho_demoblaze", 8): Target("click", "btn", r"^Purchase$"),
    # practicetestautomation test table: custom drop-down (role=button inside role=listbox)
    ("ho_practice_table", 4): Target("click", "btn", r"^Any$"),  # #enrollDropdown .dropdown-button
    ("ho_practice_table", 5): Target("click", "opt", r"^10,000\+$"),  # li[data-value=10000]
    # TodoMVC (Vue): per-item toggles have no name; the toggle-all box is named.
    ("ho_todomvc_vue", 1): Target("type", "input", r"^What needs to be done\?"),
    ("ho_todomvc_vue", 2): Target("type", "input", r"^What needs to be done\?"),
    ("ho_todomvc_vue", 3): Target("type", "input", r"^What needs to be done\?"),
    ("ho_todomvc_vue", 4): Target("check", "cb", r"^$", 1),  # .todo-list li .toggle nth(1)
    ("ho_todomvc_vue", 8): Target("check", "cb", r"Toggle All"),  # .toggle-all
    # bootstrap: three accordions with the same three header names; "#" keeps them quoted.
    ("ho_bootstrap_docs", 1): Target("click", "btn", r"^Accordion Item #2$", 0),
    ("ho_bootstrap_docs", 2): Target("click", "btn", r"^Accordion Item #3$", 1),
    ("ho_bootstrap_docs", 3): Target("click", "btn", r"^Accordion Item #1\b", 2),
    # python docs: quick search "Go" button and the first search result
    ("ho_python_docs", 4): Target("click", "btn", r"^Go$", 0),
    ("ho_python_docs", 5): Target("click", "a", r"^enumerate$", 0),
}

HO_POSITIONAL: frozenset[tuple[str, int]] = frozenset({
    ("ho_eviltester_form", 1), ("ho_eviltester_form", 2), ("ho_eviltester_form", 4),
    ("ho_eviltester_form", 5), ("ho_eviltester_form", 7),
    ("ho_webscraper_shop", 1), ("ho_webscraper_shop", 2), ("ho_webscraper_shop", 6),
    ("ho_webscraper_shop", 7),
    ("ho_todomvc_vue", 4),
    ("ho_bootstrap_docs", 1), ("ho_bootstrap_docs", 2), ("ho_bootstrap_docs", 3),
    ("ho_bootstrap_docs", 4),  # link "Collapse" .first: sidebar link, before in-text links
    ("ho_python_docs", 1), ("ho_python_docs", 2), ("ho_python_docs", 3), ("ho_python_docs", 4),
    ("ho_python_docs", 6), ("ho_python_docs", 7),  # .first: header copy before the footer copy
})


def _auto() -> dict[tuple[str, int], Target]:
    from .tasks_heldout import HELDOUT_TASKS
    out = {}
    for task in HELDOUT_TASKS:
        for k, (_, fn) in enumerate(task.steps, 1):
            t = ft._auto_target(fn)
            if t is not None:
                out[(task.name, k)] = t
    return out


HO_TARGETS: dict[tuple[str, int], Target] = {
    key: t for key, t in {**_auto(), **HO_MANUAL}.items() if key not in HO_EXCLUDED
}


def register() -> None:
    """Add the held-out targets to the floor_targets registry (idempotent, additive only)."""
    clash = [k for k in HO_TARGETS if k in ft.TARGETS and ft.TARGETS[k] != HO_TARGETS[k]]
    if clash:
        raise RuntimeError(f"held-out targets clash with existing entries: {clash}")
    ft.TARGETS.update(HO_TARGETS)
    ft.EXCLUDED.update(HO_EXCLUDED)
    ft.POSITIONAL = ft.POSITIONAL | HO_POSITIONAL


def validate(dataset: Path = Path("dataset")) -> list[dict]:
    """floor_targets.validate() restricted to the held-out tasks."""
    from .represent import _compact_snap
    import json
    rows = []
    for meta in sorted(dataset.glob(f"{HO_PREFIX}*/meta.json")):
        m = json.loads(meta.read_text())
        task = meta.parent.name
        for s in m["steps"]:
            k = s["step"]
            if k < 1:
                continue
            row = {"task": task, "k": k, "action_desc": s.get("action", ""), "status": "",
                   "line": None, "text": "", "n_matches": 0, "reason": ""}
            if s.get("error"):
                row.update(status="error", reason=f"step error: {s['error']}")
            elif (task, k) in HO_EXCLUDED:
                row.update(status="excluded", reason=HO_EXCLUDED[(task, k)])
            elif (task, k) not in HO_TARGETS:
                row.update(status="unmapped")
            else:
                t = HO_TARGETS[(task, k)]
                lines = _compact_snap(dataset / task, k - 1, "aria.txt", "short").splitlines()
                hits = ft._matches(lines, t)
                idx = hits[t.nth] if t.nth < len(hits) else None
                row["n_matches"] = len(hits)
                if idx is None:
                    row["status"] = "zero"
                else:
                    amb = len(hits) > 1 and (task, k) not in HO_POSITIONAL
                    row.update(line=idx, text=lines[idx].strip(), status="ambiguous" if amb else "ok")
                    row["numbered"] = not lines[idx].strip().startswith("- ")
            rows.append(row)
    return rows


def main() -> None:
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
    rows = validate(dataset)
    print(f"{'task':<20} {'k':>2} {'status':<10} {'n':>2} {'line':>5}  text / reason")
    for r in rows:
        tail = r["text"][:70] if r["text"] else r["reason"]
        if r.get("numbered") is False:
            tail += "   (quoted line: not numbered by floor.render)"
        print(f"{r['task']:<20} {r['k']:>2} {r['status']:<10} {r['n_matches']:>2} "
              f"{'' if r['line'] is None else r['line']:>5}  {tail}")
    c = Counter(r["status"] for r in rows)
    print(f"\nsteps={len(rows)} ok={c['ok']} zero={c['zero']} ambiguous={c['ambiguous']} "
          f"excluded={c['excluded']} error={c['error']} unmapped={c['unmapped']} "
          f"quoted={sum(r.get('numbered') is False for r in rows)}")


if __name__ == "__main__":
    main()
