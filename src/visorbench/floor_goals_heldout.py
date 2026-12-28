"""Task-level goals for the held-out traces (tasks_heldout.py), same rules as floor_goals.

One goal per task plus a plain-language history of the actions already taken. Goals and
histories must not contain the accessible name of a step's target unless the user would
naturally know it (their own choice of product, option or query); each such exception is listed
in HO_ALLOWED_LEAKS with the reason. They were written from the task scripts and the compact
snapshots only.

The entries are merged into floor_goals by `register()` (called by the --heldout flags of
floor.py and action_eval.py); existing entries are never changed.

Run `uv run python -m visorbench.floor_goals_heldout` for the leak check on the held-out steps.
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import floor_goals as fg

HO_GOALS: dict[str, str] = {
    "ho_eviltester_form": (
        "Fill in the HTML form test page with the user name ho_tester, the password pa55word and "
        "the comment 'Held-out check'; tick the first of the tick boxes, choose the third round "
        "option, pick the fifth entry of the single-choice list, and then send the form."
    ),
    "ho_webscraper_shop": (
        "In the e-commerce test shop, browse to the computers section and then to its laptop "
        "listing, go to the second page of laptops and open the third laptop shown there, and "
        "choose its 256 GB hard-drive option. Then browse to the phones section and its "
        "touch-screen phone listing."
    ),
    "ho_scrapethis": (
        "On the web-scraping practice site, open the NHL team statistics page, look up teams whose "
        "name contains 'new' and go to the second page of matches. Then return to the list of "
        "practice pages, open the page about Academy Award winning films, and show the films of "
        "2012."
    ),
    "ho_demoblaze": (
        "In the demo product store, show only the notebook computers, open the MacBook Air, put "
        "it in the shopping basket, go to the basket and start the checkout. Give the name "
        "Ho Tester and the card number 4111 1111 1111 1111, then complete the order."
    ),
    "ho_practice_table": (
        "In the course table, show only Java courses, leave out beginner-level courses, order the "
        "rows by number of enrollments, and require at least 10,000 enrollments with the "
        "minimum-enrollment drop-down (open it, then choose the option). Then switch the language "
        "to Python, and finally put every filter back to its default."
    ),
    "ho_todomvc_vue": (
        "Add the todos 'pay rent', 'call mom' and 'water plants' in that order, mark the second "
        "one as done, view only the finished items, then the whole list again, delete every "
        "finished item at once, and finally mark every remaining item as done in one go."
    ),
    "ho_bootstrap_docs": (
        "On the Bootstrap accordion docs page, open the second panel of the first example, open "
        "the third panel of the borderless (flush) example, and close the first panel of the "
        "example whose panels stay open. Then go to the docs page about showing and hiding "
        "content with the collapsing plugin and, in its examples, reveal the second of the two "
        "side-by-side panels, open the outer panel of the nested example, and then the panel "
        "inside it."
    ),
    "ho_python_docs": (
        "In the Python tutorial, open the chapter on data structures and jump to its part about "
        "using lists as stacks. Then look up 'enumerate' with the documentation's own query box, "
        "open the top hit, move on to the following page of the documentation, and switch the "
        "page's colour scheme to dark."
    ),
}

# HO_HISTORY[task][j] describes scripted step j+1 after it happened.
HO_HISTORY: dict[str, list[str]] = {
    "ho_eviltester_form": [
        "entered the user name ho_tester", "entered the password", "entered the comment",
        "ticked the first tick box", "chose the third round option",
        "picked the fifth entry of the list", "sent the form",
    ],
    "ho_webscraper_shop": [
        "opened the computers section", "opened the laptop listing",
        "went to the second page of laptops", "opened the third laptop shown",
        "chose the 256 GB hard-drive option", "opened the phones section",
        "opened the touch-screen phone listing",
    ],
    "ho_scrapethis": [
        "opened the NHL team statistics page", "typed 'new' into the query field",
        "ran the query", "went to the second page of matches",
        "returned to the list of practice pages", "opened the Academy Award films page",
        "showed the films of 2012",
    ],
    "ho_demoblaze": [
        "showed only the notebook computers", "opened the MacBook Air page",
        "put it in the shopping basket and confirmed the notice", "went to the basket",
        "started the checkout", "entered the name Ho Tester", "entered the card number",
        "completed the order",
    ],
    "ho_practice_table": [
        "showed only Java courses", "left out beginner-level courses",
        "ordered the rows by number of enrollments", "opened the minimum-enrollment drop-down",
        "required at least 10,000 enrollments", "switched the language to Python",
        "put every filter back to its default",
    ],
    "ho_todomvc_vue": [
        "added 'pay rent'", "added 'call mom'", "added 'water plants'",
        "marked the second todo as done", "showed only the finished items",
        "showed the whole list again", "deleted the finished items",
        "marked every remaining item as done",
    ],
    "ho_bootstrap_docs": [
        "opened the second panel of the first example", "opened the third panel of the flush example",
        "closed the first panel of the stay-open example",
        "went to the docs page about the collapsing plugin",
        "revealed the second side-by-side panel", "opened the outer panel of the nested example",
        "opened the panel inside it",
    ],
    "ho_python_docs": [
        "opened the data structures chapter", "jumped to the part about lists as stacks",
        "typed 'enumerate' into the query box", "ran the query", "opened the top hit",
        "moved on to the following page", "switched the colour scheme to dark",
    ],
}

HO_ALLOWED_LEAKS: dict[tuple[str, int], str] = {
    ("ho_webscraper_shop", 3): "false hit: the target is the page link '2' and the only '2' in "
                               "the prompt is the history numbering '2)'",
    ("ho_scrapethis", 4): "false hit: the target is the page link '2' and the only '2' in the "
                          "prompt is the history numbering '2)'",
    ("ho_webscraper_shop", 5): "the user picks the storage size (256 GB) they want",
    ("ho_scrapethis", 7): "the user picks the year (2012) whose films to show",
    ("ho_demoblaze", 2): "the user picks the product (MacBook Air) to buy",
    ("ho_practice_table", 1): "the user picks the language filter (Java)",
    ("ho_practice_table", 2): "the user picks the level to leave out (beginner)",
    ("ho_practice_table", 6): "the user picks the language filter (Python)",
    ("ho_python_docs", 5): "the top hit for the user's own query 'enumerate' is named after it",
}


def register() -> None:
    """Add the held-out goals to floor_goals (idempotent, additive only)."""
    clash = [t for t in HO_GOALS if t in fg.GOALS and fg.GOALS[t] != HO_GOALS[t]]
    if clash:
        raise RuntimeError(f"held-out goals clash with existing entries: {clash}")
    fg.GOALS.update(HO_GOALS)
    fg.HISTORY.update(HO_HISTORY)
    fg.ALLOWED_LEAKS.update(HO_ALLOWED_LEAKS)


def main() -> None:
    from .floor_targets_heldout import register as register_targets
    register_targets()
    register()
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
    rows = [r for r in fg.leak_check(dataset) if r["task"].startswith("ho_")]
    bad = [r for r in rows if r["hits"] and not r["allowed"]]
    ok_exc = [r for r in rows if r["hits"] and r["allowed"]]
    unnamed = [r for r in rows if not r["names"]]
    for r in rows:
        if r["hits"]:
            tag = "ALLOWED" if r["allowed"] else "LEAK"
            print(f"{tag:8s} {r['task']}:{r['k']} {r['hits']}  {r['allowed'] or ''}")
    print(f"\nsteps={len(rows)} leaks={len(bad)} allowed_exceptions={len(ok_exc)} "
          f"unnamed_targets={len(unnamed)} clean={len(rows) - len(bad) - len(ok_exc)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
