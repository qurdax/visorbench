"""Scripted action traces that mimic typical web-agent tasks.

Each task is a start URL plus a list of (description, action) steps.
After every step the harness captures what an agent would be shown.
Sites are public demo/sandbox sites chosen for stability.
"""

from dataclasses import dataclass, field
from typing import Callable

from playwright.sync_api import Page

Step = tuple[str, Callable[[Page], None]]


@dataclass
class Task:
    name: str
    url: str
    steps: list[Step] = field(default_factory=list)


def _add_todo(text: str) -> Callable[[Page], None]:
    def act(p: Page) -> None:
        p.locator(".new-todo").fill(text)
        p.locator(".new-todo").press("Enter")
    return act


TASKS: list[Task] = [
    Task(
        "todomvc",
        "https://demo.playwright.dev/todomvc/",
        [
            ("add todo 'buy milk'", _add_todo("buy milk")),
            ("add todo 'write spec'", _add_todo("write spec")),
            ("add todo 'ship v0.1'", _add_todo("ship v0.1")),
            ("complete first todo", lambda p: p.locator(".todo-list li .toggle").first.check()),
            ("filter Active", lambda p: p.get_by_role("link", name="Active").click()),
            ("filter Completed", lambda p: p.get_by_role("link", name="Completed").click()),
            ("filter All", lambda p: p.get_by_role("link", name="All").click()),
            ("clear completed", lambda p: p.get_by_role("button", name="Clear completed").click()),
        ],
    ),
    Task(
        "bookstore",
        "https://books.toscrape.com/",
        [
            ("open category Travel", lambda p: p.get_by_role("link", name="Travel", exact=True).click()),
            ("open first book", lambda p: p.locator("article.product_pod h3 a").first.click()),
            ("go back to category", lambda p: p.go_back()),
            ("open second book", lambda p: p.locator("article.product_pod h3 a").nth(1).click()),
            ("go home", lambda p: p.get_by_role("link", name="Home").first.click()),
            ("next page", lambda p: p.get_by_role("link", name="next").click()),
            ("next page again", lambda p: p.get_by_role("link", name="next").click()),
        ],
    ),
    Task(
        "quotes_login",
        "https://quotes.toscrape.com/",
        [
            ("open login", lambda p: p.get_by_role("link", name="Login").click()),
            ("type username", lambda p: p.locator("#username").fill("agent")),
            ("type password", lambda p: p.locator("#password").fill("secret")),
            ("submit login", lambda p: p.locator("input[type=submit]").click()),
            ("next page", lambda p: p.get_by_role("link", name="Next").click()),
            ("open tag 'love'", lambda p: p.locator("a.tag", has_text="love").first.click()),
            ("logout", lambda p: p.get_by_role("link", name="Logout").click()),
        ],
    ),
    Task(
        "hackernews",
        "https://news.ycombinator.com/",
        [
            ("open 'new'", lambda p: p.get_by_role("link", name="new", exact=True).first.click()),
            ("open 'past'", lambda p: p.get_by_role("link", name="past", exact=True).first.click()),
            ("open front page", lambda p: p.goto("https://news.ycombinator.com/")),
            ("load more", lambda p: p.get_by_role("link", name="More", exact=True).click()),
            ("back", lambda p: p.go_back()),
        ],
    ),
    Task(
        "wikipedia",
        "https://en.wikipedia.org/wiki/Event_camera",
        [
            ("scroll down", lambda p: p.mouse.wheel(0, 2500)),
            ("type search", lambda p: p.locator("input[name=search]").first.fill("Predictive coding")),
            ("submit search", lambda p: p.locator("input[name=search]").first.press("Enter")),
            ("scroll down", lambda p: p.mouse.wheel(0, 2500)),
            ("back to previous article", lambda p: p.go_back()),
        ],
    ),
]
