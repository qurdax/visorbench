"""Task-level goals for the perception-floor experiment.

The floor search asks a model to pick the next element from a (partial) snapshot. If the prompt
names that element (the scripted step instruction does: "open category Travel", "submit login"),
the target line alone is sufficient and the floor collapses to it. Here every task gets ONE goal
stated at task level, plus a short plain-language history of the actions already taken, so the
model has to use the page (what is listed, what is already filled in, which item comes first)
to decide which element to act on next.

Rules for the text below:
  * a goal or history must not contain the accessible name of the step's target (checked by
    `leak_check`, word-boundary, case-insensitive), except where the user would naturally know
    it; every such exception is listed in ALLOWED_LEAKS with the reason;
  * history entries describe the effect of past actions, never the label of the next control.

Run `uv run python -m visorbench.floor_goals` to print the leak check.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

GOAL_VERSION = "task-goal-v1"

GOALS: dict[str, str] = {
    "bookstore": (
        "Compare the first two books listed in the Travel category: open the first one, come back "
        "to the category, then open the second one. After that, return to the bookstore's front "
        "page and browse forward to page 3 of the full catalogue."
    ),
    "demoqa_widgets": (
        "Fill out the text-box form with the name Ada Agent, the email ada@example.com and the "
        "address 1 Main St, and send it. Then open the Tabs widget demo and view its second tab, "
        "followed by its third tab."
    ),
    "github_repo": (
        "Open the npm manifest file of the core Playwright library by walking down the folder tree "
        "(it sits in the monorepo folder that holds all sub-projects, inside the core library's "
        "own folder). Then return to the repository's main page and look at the open bug reports, "
        "followed by the open code-review requests."
    ),
    "hackernews": (
        "On Hacker News, browse the most recently submitted stories, then the front pages of "
        "earlier days, then return to today's front page and load its second page of stories."
    ),
    "internet_dialogs": (
        "Try the three JavaScript dialog demos on this page in order (plain alert, OK/Cancel "
        "confirmation, text prompt). Then sign in to the secure area as tomsmith with the "
        "credential SuperSecretPassword!."
    ),
    "internet_dynamic": (
        "In the add/remove elements demo, create three elements and then remove the first one "
        "again. Afterwards, on the dynamic-loading example page, kick off the loading and wait "
        "for the hidden text to show."
    ),
    "internet_widgets": (
        "From the list of examples, open the drop-down list demo and pick Option 2. Then go back "
        "to the list, open the check-box demo, and make sure the first box ends up ticked and the "
        "second one unticked."
    ),
    "mdn_menus_search": (
        "On MDN, open the JavaScript navigation menu and then the CSS one, close the menu, then "
        "look up 'flexbox' on the site and open the first suggestion."
    ),
    "playwright_docs": (
        "In the installation guide's first command block, show the install command for pnpm and "
        "then for yarn. Then look up 'locator' in the docs, open the top suggestion, and continue "
        "to the following page of the docs."
    ),
    "quotes_login": (
        "Sign in with user name agent and the secret 'secret', then go to the second page of "
        "quotes, open the list of all quotes tagged 'love' (via the tag on the first quote that "
        "carries it), and finally sign out."
    ),
    "react_docs": (
        "On react.dev, go to the tutorial section, look up 'useState' in the docs and open the "
        "top suggestion, then go to the API docs index from the top navigation bar."
    ),
    "saucedemo_checkout": (
        "Sign in as standard_user (secret: secret_sauce), order the product list from cheapest to "
        "most expensive, put the two cheapest products in the basket, then open the basket and "
        "proceed to payment."
    ),
    "saucedemo_menu": (
        "Sign in as standard_user (secret: secret_sauce), open the detail page of the backpack, "
        "put it in the basket, return to the product list, then open the side navigation and "
        "close it again."
    ),
    "todomvc": (
        "Create the todos 'buy milk', 'write spec' and 'ship v0.1' in that order, mark the first "
        "one as done, then view only the unfinished items, then only the finished ones, then the "
        "whole list again, and finally delete every finished item at once."
    ),
    "wikipedia": (
        "While reading the Event camera article, find the article on 'Predictive coding' and open "
        "it, then come back to the Event camera article."
    ),
}

# HISTORY[task][j] describes scripted step j+1 after it happened (excluded steps included, so
# step k sees entries 0..k-2).
HISTORY: dict[str, list[str]] = {
    "bookstore": [
        "opened the Travel category", "opened the first book listed there",
        "went back to the category listing", "opened the second book listed",
        "returned to the bookstore's front page", "moved forward to page 2 of the catalogue",
        "moved forward to page 3 of the catalogue",
    ],
    "demoqa_widgets": [
        "entered the name Ada Agent", "entered the email ada@example.com",
        "entered the address 1 Main St", "sent the form", "opened the Tabs widget demo",
        "viewed the second tab", "viewed the third tab",
    ],
    "github_repo": [
        "opened the folder of sub-projects", "opened the core library's folder",
        "opened its npm manifest file", "returned to the repository's main page",
        "opened the list of open bug reports", "opened the list of open code-review requests",
    ],
    "hackernews": [
        "opened the most recent submissions", "opened the front pages of earlier days",
        "returned to today's front page", "loaded the second page of stories",
        "went back to the first page",
    ],
    "internet_dialogs": [
        "opened the plain alert and dismissed it", "opened the confirmation and accepted it",
        "opened the text prompt and answered it", "went to the sign-in page",
        "entered the user name tomsmith", "entered the credential", "signed in",
    ],
    "internet_dynamic": [
        "created an element", "created a second element", "created a third element",
        "removed the first element", "opened the dynamic-loading example page",
        "kicked off the loading and waited",
    ],
    "internet_widgets": [
        "opened the drop-down list demo", "picked Option 2", "went back to the list of examples",
        "opened the check-box demo", "ticked the first box", "unticked the second box",
    ],
    "mdn_menus_search": [
        "opened the JavaScript menu", "opened the CSS menu", "closed the menu",
        "opened the site's query dialog", "typed 'flexbox'", "opened the first suggestion",
        "scrolled down the article",
    ],
    "playwright_docs": [
        "showed the pnpm command", "showed the yarn command", "opened the docs query dialog",
        "typed 'locator'", "opened the top suggestion", "continued to the following page",
    ],
    "quotes_login": [
        "opened the sign-in page", "entered the user name", "entered the secret", "signed in",
        "went to page 2 of the quotes", "opened the quotes tagged love", "signed out",
    ],
    "react_docs": [
        "opened the tutorial section", "opened the docs query dialog", "typed 'useState'",
        "opened the top suggestion", "scrolled down the page", "opened the API docs index",
    ],
    "saucedemo_checkout": [
        "entered the user name standard_user", "entered the secret", "signed in",
        "ordered the list from cheapest to most expensive",
        "put the cheapest product in the basket", "put the second-cheapest product in the basket",
        "opened the basket", "proceeded to payment",
    ],
    "saucedemo_menu": [
        "entered the user name standard_user", "entered the secret", "signed in",
        "opened the backpack's detail page", "put it in the basket",
        "returned to the product list", "opened the side navigation", "closed it again",
    ],
    "todomvc": [
        "added 'buy milk'", "added 'write spec'", "added 'ship v0.1'",
        "marked the first todo as done", "showed only the unfinished items",
        "showed only the finished items", "showed the whole list again",
        "deleted the finished items",
    ],
    "wikipedia": [
        "scrolled down the article", "typed 'Predictive coding' into the query box",
        "submitted it and landed on the Predictive coding article", "scrolled down",
        "went back to the Event camera article",
    ],
}

# (task, k) -> why the target's name may appear in the goal/history text.
ALLOWED_LEAKS: dict[tuple[str, int], str] = {
    ("bookstore", 1): "the user picks the category to browse; 'Travel' is the user's own choice",
    ("mdn_menus_search", 1): "the topic menu the user wants is named by its topic (JavaScript)",
    ("mdn_menus_search", 2): "the topic menu the user wants is named by its topic (CSS)",
    ("playwright_docs", 1): "the user chooses the package manager (pnpm) whose command to see",
    ("playwright_docs", 2): "the user chooses the package manager (yarn) whose command to see",
    ("quotes_login", 6): "the user chooses the tag to filter by ('love'); the target is the tag "
                         "link on the first quote, which the page content must locate",
}


def goal_text(task: str, k: int) -> str:
    """Prompt block for step k: the task goal and the actions already taken (steps 1..k-1)."""
    done = HISTORY.get(task, [])[: k - 1]
    hist = "; ".join(f"{j}) {d}" for j, d in enumerate(done, 1)) if done else "none yet"
    return f"Task: {GOALS[task]}\nActions already taken: {hist}."


# --- leak check ---------------------------------------------------------------------------

def target_names(line: str) -> list[str]:
    """Accessible name of a compact target line, plus a core form without counts/suffixes."""
    from .floor_targets import _split
    sp = _split(line)
    if not sp:
        return []
    rest = sp[1]
    rest = re.sub(r'\s*\[[^\]]*\]', "", rest)          # attributes like [checked]
    rest = re.sub(r'\s*"[^"]*"\s*$', "", rest)         # trailing quoted text value
    name = re.sub(r"^\W+", "", rest).strip()           # leading icon glyphs
    core = re.sub(r"\s*,?\s*\([^)]*\)\s*$", "", name).strip(" ,")
    return [n for n in dict.fromkeys((name, core)) if n]


def _contains(text: str, name: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE) is not None


def leak_check(dataset: Path = Path("dataset")) -> list[dict]:
    """One row per eligible step: the target names found in that step's goal text."""
    from .floor_targets import TARGETS, find_target_line
    from .represent import _compact_snap
    rows = []
    for (task, k), t in sorted(TARGETS.items()):
        td = dataset / task
        if not (td / f"step_{k - 1:02d}" / "aria.txt").exists():
            continue
        lines = _compact_snap(td, k - 1, "aria.txt", "short").splitlines()
        tl = find_target_line(lines, t)
        names = target_names(lines[tl]) if tl is not None else []
        text = goal_text(task, k)
        hits = [n for n in names if _contains(text, n)]
        rows.append({"task": task, "k": k, "names": names, "hits": hits,
                     "allowed": ALLOWED_LEAKS.get((task, k)) if hits else None})
    return rows


def main() -> None:
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
    rows = leak_check(dataset)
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
