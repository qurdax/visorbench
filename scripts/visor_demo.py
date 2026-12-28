"""Page Change Protocol demo: drive TodoMVC in headless Chromium and print each observation.

  uv run python scripts/visor_demo.py
"""
from playwright.sync_api import sync_playwright

from visorbench.measure import settle
from visorbench.visor import Visor


def quiet(page) -> None:
    """Let the page finish re-rendering and move the mouse away, so hover-only controls
    (TodoMVC's 'Delete' button) do not make the same state look different."""
    page.mouse.move(0, 0)
    settle(page)


def show(label: str, obs) -> None:
    print(f"===== {label}: {obs.kind}, state {obs.state_id}, base {obs.base_id}, {obs.tokens} tokens")
    print(obs.text)
    print()


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto("https://demo.playwright.dev/todomvc/#/")
        visor = Visor(page, cache={})      # cache: states this receiver already holds
        show("load", (quiet(page), visor.observe())[1])

        box = page.get_by_placeholder("What needs to be done?")
        for todo in ("buy milk", "write spec"):
            box.fill(todo)
            box.press("Enter")
            show(f"add '{todo}'", (quiet(page), visor.observe())[1])

        page.get_by_test_id("todo-item").first.get_by_role("checkbox").check()
        show("check 'buy milk'", (quiet(page), visor.observe())[1])

        page.get_by_role("link", name="Active").click()
        show("filter Active", (quiet(page), visor.observe())[1])
        page.get_by_role("link", name="All").click()
        show("filter All (state seen before)", (quiet(page), visor.observe())[1])
        browser.close()


if __name__ == "__main__":
    main()
