"""Additional scripted traces, biased toward SPAs and in-page interactions.

Same contract as tasks.TASKS: a start URL plus (description, action) steps.
These lean on widgets (dropdowns, tabs, accordions, dialogs, live search,
forms) rather than pure page navigations, so observations change partially.
"""

import re

from playwright.sync_api import Page

from .tasks import Task

HEROKU = "https://the-internet.herokuapp.com"


def _accept_next_dialog(p: Page) -> None:
    p.once("dialog", lambda d: d.accept())


def _js_alert(p: Page) -> None:
    _accept_next_dialog(p)
    p.get_by_role("button", name="Click for JS Alert").click()


def _js_confirm(p: Page) -> None:
    _accept_next_dialog(p)
    p.get_by_role("button", name="Click for JS Confirm").click()


def _js_prompt(p: Page) -> None:
    p.once("dialog", lambda d: d.accept("hello agent"))
    p.get_by_role("button", name="Click for JS Prompt").click()


def _docsearch_type(text: str):
    def act(p: Page) -> None:
        p.keyboard.type(text, delay=50)
        p.locator(".DocSearch-Hit").first.wait_for(timeout=10000)
    return act


def _docsearch_pick_first(p: Page) -> None:
    url = p.url
    p.keyboard.press("Enter")
    p.wait_for_url(lambda u: u != url, timeout=10000)


def _mdn_search_type(text: str):
    def act(p: Page) -> None:
        p.keyboard.type(text, delay=50)
        p.get_by_role("listbox", name="Search results").get_by_role("option").first.wait_for(timeout=10000)
    return act


def _saucedemo_login(p: Page) -> None:
    p.locator("#login-button").click()


EXTRA_TASKS: list[Task] = [
    Task(
        "internet_widgets",
        f"{HEROKU}/",
        [
            ("open Dropdown page", lambda p: p.get_by_role("link", name="Dropdown", exact=True).click()),
            ("select Option 2", lambda p: p.locator("#dropdown").select_option("2")),
            ("go back to index", lambda p: p.go_back()),
            ("open Checkboxes page", lambda p: p.get_by_role("link", name="Checkboxes", exact=True).click()),
            ("check checkbox 1", lambda p: p.locator("#checkboxes input").first.check()),
            ("uncheck checkbox 2", lambda p: p.locator("#checkboxes input").nth(1).uncheck()),
        ],
    ),
    Task(
        "internet_dynamic",
        f"{HEROKU}/add_remove_elements/",
        [
            ("add element", lambda p: p.get_by_role("button", name="Add Element").click()),
            ("add element", lambda p: p.get_by_role("button", name="Add Element").click()),
            ("add element", lambda p: p.get_by_role("button", name="Add Element").click()),
            ("delete one element", lambda p: p.get_by_role("button", name="Delete").first.click()),
            ("open dynamic loading", lambda p: p.goto(f"{HEROKU}/dynamic_loading/2")),
            ("click Start and wait", lambda p: (
                p.get_by_role("button", name="Start").click(),
                p.locator("#finish").wait_for(timeout=15000),
            )),
        ],
    ),
    Task(
        "internet_dialogs",
        f"{HEROKU}/javascript_alerts",
        [
            ("trigger JS alert", _js_alert),
            ("trigger JS confirm", _js_confirm),
            ("trigger JS prompt", _js_prompt),
            ("open login page", lambda p: p.goto(f"{HEROKU}/login")),
            ("type username", lambda p: p.locator("#username").fill("tomsmith")),
            ("type password", lambda p: p.locator("#password").fill("SuperSecretPassword!")),
            ("submit login", lambda p: p.get_by_role("button", name="Login").click()),
        ],
    ),
    Task(
        "saucedemo_checkout",
        "https://www.saucedemo.com/",
        [
            ("type username", lambda p: p.locator("#user-name").fill("standard_user")),
            ("type password", lambda p: p.locator("#password").fill("secret_sauce")),
            ("submit login", _saucedemo_login),
            ("sort by price low-high", lambda p: p.locator(".product_sort_container").select_option("lohi")),
            ("add first item to cart", lambda p: p.locator(".inventory_item button").first.click()),
            ("add second item to cart", lambda p: p.locator(".inventory_item button").nth(1).click()),
            ("open cart", lambda p: p.locator(".shopping_cart_link").click()),
            ("checkout", lambda p: p.locator("#checkout").click()),
        ],
    ),
    Task(
        "saucedemo_menu",
        "https://www.saucedemo.com/",
        [
            ("type username", lambda p: p.locator("#user-name").fill("standard_user")),
            ("type password", lambda p: p.locator("#password").fill("secret_sauce")),
            ("submit login", _saucedemo_login),
            ("open product detail", lambda p: p.locator(".inventory_item_name").first.click()),
            ("add to cart", lambda p: p.locator("button[id^=add-to-cart]").click()),
            ("back to products", lambda p: p.locator("#back-to-products").click()),
            ("open burger menu", lambda p: p.get_by_role("button", name="Open Menu").click()),
            ("close burger menu", lambda p: p.get_by_role("button", name="Close Menu").click()),
        ],
    ),
    Task(
        "demoqa_widgets",
        "https://demoqa.com/text-box",
        [
            ("type full name", lambda p: p.locator("#userName").fill("Ada Agent")),
            ("type email", lambda p: p.locator("#userEmail").fill("ada@example.com")),
            ("type address", lambda p: p.locator("#currentAddress").fill("1 Main St")),
            ("submit form", lambda p: p.locator("#submit").click()),
            ("open tabs widget", lambda p: p.goto("https://demoqa.com/tabs")),
            ("switch to Origin tab", lambda p: p.get_by_role("tab", name="Origin").click()),
            ("switch to Use tab", lambda p: p.get_by_role("tab", name="Use").click()),
        ],
    ),
    Task(
        "react_docs",
        "https://react.dev/",
        [
            ("open Learn", lambda p: p.get_by_role("link", name="Learn", exact=True).first.click()),
            ("open search dialog", lambda p: p.get_by_role("button", name="Search ⌘ K").click()),
            ("type 'useState'", _docsearch_type("useState")),
            ("open first suggestion", _docsearch_pick_first),
            ("scroll down", lambda p: p.mouse.wheel(0, 2500)),
            ("open Reference", lambda p: p.get_by_role("link", name="Reference", exact=True).first.click()),
        ],
    ),
    Task(
        "mdn_menus_search",
        "https://developer.mozilla.org/en-US/",
        [
            ("open JavaScript menu", lambda p: p.get_by_role("button", name="JavaScript", exact=True).click()),
            ("open CSS menu", lambda p: p.get_by_role("button", name="CSS", exact=True).click()),
            ("close menu", lambda p: p.keyboard.press("Escape")),
            ("open search dialog", lambda p: p.get_by_role("button", name="Search the site").click()),
            ("type 'flexbox'", _mdn_search_type("flexbox")),
            ("open first suggestion", lambda p: p.get_by_role("listbox", name="Search results").get_by_role("link").first.click()),
            ("scroll down", lambda p: p.mouse.wheel(0, 2500)),
        ],
    ),
    Task(
        "github_repo",
        "https://github.com/microsoft/playwright",
        [
            ("open packages folder", lambda p: p.get_by_role("link", name="packages, (Directory)").first.click()),
            ("open playwright-core folder", lambda p: p.get_by_role("link", name="playwright-core, (Directory)").first.click()),
            ("open package.json", lambda p: p.get_by_role("link", name="package.json, (File)").first.click()),
            ("back to repo root", lambda p: p.goto("https://github.com/microsoft/playwright")),
            ("open Issues tab", lambda p: (
                p.get_by_role("navigation", name="Repository").get_by_role("link", name=re.compile(r"^Issues")).click(),
                p.wait_for_url("**/issues**", timeout=15000),
            )),
            ("open Pull requests tab", lambda p: (
                p.get_by_role("navigation", name="Repository").get_by_role("link", name=re.compile(r"^Pull requests")).click(),
                p.wait_for_url("**/pulls**", timeout=15000),
            )),
        ],
    ),
    Task(
        "playwright_docs",
        "https://playwright.dev/docs/intro",
        [
            ("switch to pnpm tab", lambda p: p.get_by_role("tab", name="pnpm").first.click()),
            ("switch to yarn tab", lambda p: p.get_by_role("tab", name="yarn").first.click()),
            ("open search dialog", lambda p: p.get_by_role("button", name="Search").first.click()),
            ("type 'locator'", _docsearch_type("locator")),
            ("open first suggestion", _docsearch_pick_first),
            ("open next doc", lambda p: p.locator("a.pagination-nav__link--next").click()),
        ],
    ),
]
