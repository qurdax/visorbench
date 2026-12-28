"""Held-out traces: eight public sites that none of the tasks in tasks.py / tasks_extra.py visit.

Same contract as tasks.TASKS (start URL plus (description, action) steps). Task names carry the
prefix "ho_" so the held-out set can be selected (or excluded) by name. These traces are used
only for evaluation; no view was designed or tuned on them.

Sites (all public, no login or public demo data, built or tolerant for automated testing):
  ho_eviltester_form   testpages.eviltester.com HTML form: unnamed text fields, checkboxes,
                       radios, a drop-down and a results page
  ho_webscraper_shop   webscraper.io static e-commerce test site: look-alike category links,
                       product grid, pagination, option buttons
  ho_scrapethis        scrapethissite.com sandbox: search form, paginated table, AJAX table
  ho_demoblaze         demoblaze.com demo store: product grid, add-to-cart alert, order dialog
  ho_practice_table    practicetestautomation.com test table: radio/checkbox filters, sort
                       select, custom listbox, reset
  ho_todomvc_vue       todomvc.com Vue implementation (a different framework from todomvc)
  ho_bootstrap_docs    getbootstrap.com docs: three accordions with same-named headers, then
                       the collapse page's live toggles
  ho_python_docs       docs.python.org tutorial: content-heavy docs, quick search, theme select
"""

from playwright.sync_api import Page

from .tasks import Task

EVIL = "https://testpages.eviltester.com/pages/forms/html-form/"
WS = "https://webscraper.io/test-sites/e-commerce/static"
STS = "https://www.scrapethissite.com"
BS = "https://getbootstrap.com/docs/5.3/components"


def _todo(text: str):
    def act(p: Page) -> None:
        p.locator(".new-todo").fill(text)
        p.locator(".new-todo").press("Enter")
    return act


def _ws_nav(kind: str, text: str):
    """webscraper.io side menu links are all named 'Navigation category' / 'Navigation
    subcategory'; the visible text tells them apart."""
    def act(p: Page) -> None:
        p.get_by_role("link", name=kind, exact=True).filter(has_text=text).first.click()
    return act


def _demoblaze_home(p: Page) -> None:
    p.goto("https://www.demoblaze.com/")
    p.locator(".card-title").first.wait_for(timeout=15000)


def _demoblaze_category(p: Page) -> None:
    first = p.locator(".card-title").first.text_content()
    p.get_by_role("link", name="Laptops", exact=True).click()
    p.wait_for_function("t => document.querySelector('.card-title') && "
                        "document.querySelector('.card-title').textContent !== t", arg=first,
                        timeout=15000)


def _demoblaze_add(p: Page) -> None:
    p.once("dialog", lambda d: d.accept())
    with p.expect_event("dialog", timeout=15000):
        p.get_by_role("link", name="Add to cart").click()
    p.wait_for_timeout(500)


def _demoblaze_cart(p: Page) -> None:
    p.get_by_role("link", name="Cart", exact=True).click()
    p.locator("#tbodyid tr").first.wait_for(timeout=15000)


def _sts_year(year: str):
    def act(p: Page) -> None:
        p.get_by_role("link", name=year, exact=True).click()
        p.locator("tr.film").first.wait_for(timeout=15000)
    return act


def _pydocs_go(p: Page) -> None:
    p.get_by_role("button", name="Go").first.click()
    p.wait_for_url("**/search.html**", timeout=15000)
    p.locator("#search-results ul.search li").first.wait_for(timeout=20000)


HELDOUT_TASKS: list[Task] = [
    Task(
        "ho_eviltester_form",
        EVIL,
        [
            ("type username", lambda p: p.locator("input[name=username]").fill("ho_tester")),
            ("type password", lambda p: p.locator("input[name=password]").fill("pa55word")),
            ("type comment", lambda p: p.locator("textarea[name=comments]").fill("Held-out check")),
            ("tick checkbox 1", lambda p: p.locator("input[type=checkbox][value=cb1]").check()),
            ("pick radio 3", lambda p: p.locator("input[type=radio][value=rd3]").check()),
            ("choose drop down item 5", lambda p: p.locator("select[name=dropdown]").select_option("dd5")),
            ("submit form", lambda p: p.locator("input[type=submit][value=submit]").click()),
        ],
    ),
    Task(
        "ho_webscraper_shop",
        WS,
        [
            ("open Computers category", _ws_nav("Navigation category", "Computers")),
            ("open Laptops subcategory", _ws_nav("Navigation subcategory", "Laptops")),
            ("go to page 2", lambda p: p.get_by_role("link", name="2", exact=True).click()),
            ("open third laptop", lambda p: p.locator(".thumbnail .title").nth(2).click()),
            ("pick HDD 256", lambda p: p.get_by_role("button", name="256", exact=True).click()),
            ("open Phones category", _ws_nav("Navigation category", "Phones")),
            ("open Touch subcategory", _ws_nav("Navigation subcategory", "Touch")),
        ],
    ),
    Task(
        "ho_scrapethis",
        f"{STS}/pages/",
        [
            ("open hockey teams page", lambda p: p.get_by_role("link", name="Hockey Teams: Forms, Searching and Pagination").click()),
            ("type search 'new'", lambda p: p.get_by_role("textbox", name="Search for Teams:").fill("new")),
            ("submit search", lambda p: p.get_by_role("button", name="Search").click()),
            ("go to results page 2", lambda p: p.get_by_role("link", name="2", exact=True).click()),
            ("open sandbox", lambda p: p.get_by_role("link", name="Sandbox").click()),
            ("open oscar films page", lambda p: p.get_by_role("link", name="Oscar Winning Films: AJAX and Javascript").click()),
            ("show 2012 films", _sts_year("2012")),
        ],
    ),
    Task(
        "ho_demoblaze",
        "https://www.demoblaze.com/",
        [
            ("filter Laptops", _demoblaze_category),
            ("open MacBook air", lambda p: (p.get_by_role("link", name="MacBook air").click(),
                                            p.locator("h2.name").wait_for(timeout=15000))),
            ("add to cart", _demoblaze_add),
            ("open cart", _demoblaze_cart),
            ("place order", lambda p: (p.get_by_role("button", name="Place Order").click(),
                                       p.locator("#orderModal").wait_for(state="visible", timeout=10000))),
            ("type name", lambda p: p.locator("#name").fill("Ho Tester")),
            ("type credit card", lambda p: p.locator("#card").fill("4111 1111 1111 1111")),
            ("purchase", lambda p: (p.get_by_role("button", name="Purchase").click(),
                                    p.locator(".sweet-alert").wait_for(state="visible", timeout=10000))),
        ],
    ),
    Task(
        "ho_practice_table",
        "https://practicetestautomation.com/practice-test-table/",
        [
            ("pick language Java", lambda p: p.get_by_role("radio", name="Java", exact=True).check()),
            ("untick Beginner", lambda p: p.get_by_role("checkbox", name="Beginner").uncheck()),
            ("sort by Enrollments", lambda p: p.get_by_role("combobox", name="Sort by:").select_option(label="Enrollments")),
            ("open min enrollments list", lambda p: p.locator("#enrollDropdown .dropdown-button").click()),
            ("choose 10,000+", lambda p: p.locator("#enrollDropdown li[data-value='10000']").click()),
            ("pick language Python", lambda p: p.get_by_role("radio", name="Python", exact=True).check()),
            ("reset filters", lambda p: p.get_by_role("button", name="Reset filters").click()),
        ],
    ),
    Task(
        "ho_todomvc_vue",
        "https://todomvc.com/examples/vue/dist/",
        [
            ("add todo 'pay rent'", _todo("pay rent")),
            ("add todo 'call mom'", _todo("call mom")),
            ("add todo 'water plants'", _todo("water plants")),
            ("complete second todo", lambda p: p.locator(".todo-list li .toggle").nth(1).check()),
            ("filter Completed", lambda p: p.get_by_role("link", name="Completed").click()),
            ("filter All", lambda p: p.get_by_role("link", name="All").click()),
            ("clear completed", lambda p: p.get_by_role("button", name="Clear completed").click()),
            ("toggle all", lambda p: p.locator(".toggle-all").check()),
        ],
    ),
    Task(
        "ho_bootstrap_docs",
        f"{BS}/accordion/",
        [
            ("expand item 2 of basic accordion", lambda p: p.get_by_role("button", name="Accordion Item #2").first.click()),
            ("expand item 3 of flush accordion", lambda p: p.get_by_role("button", name="Accordion Item #3").nth(1).click()),
            ("collapse item 1 of always-open accordion", lambda p: p.get_by_role("button", name="Accordion Item #1").nth(2).click()),
            ("open Collapse docs page", lambda p: p.get_by_role("link", name="Collapse", exact=True).first.click()),
            ("toggle second element", lambda p: p.get_by_role("button", name="Toggle second element").click()),
            ("toggle parent", lambda p: p.get_by_role("button", name="Toggle parent").click()),
            ("toggle nested collapse", lambda p: p.get_by_role("button", name="Toggle nested collapse").click()),
        ],
    ),
    Task(
        "ho_python_docs",
        "https://docs.python.org/3/tutorial/index.html",
        [
            ("open Data Structures chapter", lambda p: p.get_by_role("link", name="5. Data Structures", exact=True).first.click()),
            ("open stacks section", lambda p: p.get_by_role("link", name="5.1.1. Using Lists as Stacks").first.click()),
            ("type search 'enumerate'", lambda p: p.get_by_role("searchbox", name="Quick search").first.fill("enumerate")),
            ("run search", _pydocs_go),
            ("open first result", lambda p: p.locator("#search-results ul.search li a").first.click()),
            ("open next page", lambda p: p.get_by_role("link", name="next", exact=True).first.click()),
            ("switch theme to Dark", lambda p: p.get_by_role("combobox", name="Theme").first.select_option("dark")),
        ],
    ),
]
