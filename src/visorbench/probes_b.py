"""Probe definitions for the second batch of tasks (see tasks_extra.py).

Every `truth` reads the LIVE page (locators / evaluate) and never mutates it.
Step indices follow the trace: 0 = after initial load, i = after the i-th action.
"""

import re

from playwright.sync_api import Locator, Page

from .schema import Probe


# --------------------------------------------------------------------------- helpers

def _n(s: str | None) -> str:
    """Whitespace-normalize and drop zero-width chars."""
    return " ".join((s or "").replace("​", "").replace("\xa0", " ").split())


def _b(v: bool) -> str:
    return "true" if v else "false"


def _txt(loc: Locator) -> str:
    return _n(loc.text_content())


def _vis(p: Page, sel: str) -> Locator:
    return p.locator(sel).locator("visible=true")


def _own_text(loc: Locator) -> str:
    """Heading text without nested anchor/permalink text."""
    return _n(loc.evaluate(
        "e => { const c = e.cloneNode(true); c.querySelectorAll('a,button,svg').forEach(x => x.remove());"
        " return c.textContent; }"))


def _P(task: str, step: int, name: str, q: str, kind, atype, truth, choices=None) -> Probe:
    return Probe(f"{task}.s{step}.{name}", step, q, kind, atype, truth, choices)


# --------------------------------------------------------------------------- internet_dialogs
# 0 alerts page | 1 alert accepted | 2 confirm OK | 3 prompt "hello agent"
# 4 login page | 5 username typed | 6 password typed | 7 secure area

def _result(p: Page) -> str:
    return _txt(p.locator("#result"))


T = "internet_dialogs"
internet_dialogs = [
    _P(T, 0, "heading", "What is the main heading of the page?", "text", "string",
       lambda p: _txt(p.locator("#content h3"))),
    _P(T, 0, "num_buttons", "How many buttons are there that trigger JavaScript dialogs?", "count", "int",
       lambda p: str(p.locator("#content ul li button").count())),
    _P(T, 0, "result_empty", "Is the Result area currently empty?", "state", "bool",
       lambda p: _b(_result(p) == "")),
    _P(T, 0, "confirm_handler", "What JavaScript function does the 'Click for JS Confirm' button call on click?",
       "attribute", "string",
       lambda p: p.get_by_role("button", name="Click for JS Confirm").get_attribute("onclick")),
    _P(T, 0, "footer_link_url", "What URL does the 'Elemental Selenium' footer link point to?", "attribute", "string",
       lambda p: p.get_by_role("link", name="Elemental Selenium").get_attribute("href")),
    _P(T, 1, "alert_result", "What message does the Result area show after the alert was accepted?",
       "feedback", "string", _result),
    _P(T, 1, "result_color", "What color is the Result text styled with (from its inline style)?",
       "attribute", "string",
       lambda p: re.search(r"color:\s*([^;]+)", p.locator("#result").get_attribute("style")).group(1).strip()),
    _P(T, 1, "result_appeared", "Did a result message appear after the last action?", "change", "bool",
       lambda p: _b(_result(p) != "")),
    _P(T, 2, "confirm_result", "What does the Result area show after the confirm dialog was accepted?",
       "feedback", "string", _result),
    _P(T, 2, "which_button", "Which button produced the result currently shown?", "relation", "choice",
       lambda p: {"You successfully clicked an alert": "Click for JS Alert"}.get(
           _result(p), "Click for JS Confirm" if _result(p).startswith("You clicked") else "Click for JS Prompt"),
       ["Click for JS Alert", "Click for JS Confirm", "Click for JS Prompt"]),
    _P(T, 2, "confirm_choice", "According to the result, which confirm-dialog button was pressed?", "change", "choice",
       lambda p: _result(p).split(":", 1)[1].strip(), ["Ok", "Cancel"]),
    _P(T, 3, "prompt_result", "What does the Result area show after the prompt was answered?",
       "feedback", "string", _result),
    _P(T, 3, "prompt_text", "What text was entered into the prompt, according to the result?", "change", "string",
       lambda p: _result(p).split(":", 1)[1].strip()),
    _P(T, 4, "login_heading", "What is the heading of the page now shown?", "change", "string",
       lambda p: _txt(p.locator("#content h2"))),
    _P(T, 4, "form_action", "To which path does the login form submit (its action)?", "attribute", "string",
       lambda p: p.locator("form#login").get_attribute("action")),
    _P(T, 4, "form_method", "Which HTTP method does the login form use?", "attribute", "choice",
       lambda p: p.locator("form#login").get_attribute("method").upper(), ["GET", "POST"]),
    _P(T, 4, "num_inputs", "How many text-entry fields does the login form have?", "count", "int",
       lambda p: str(p.locator("form#login input").count())),
    _P(T, 4, "hint_username", "Which username does the page tell you to use?", "text", "string",
       lambda p: _txt(p.locator("#content h4 em").first)),
    _P(T, 4, "submit_label", "What is the label of the button that submits the login form?", "affordance", "string",
       lambda p: _txt(p.locator("form#login button[type=submit]"))),
    _P(T, 5, "username_value", "What value is currently in the Username field?", "state", "string",
       lambda p: p.locator("#username").input_value()),
    _P(T, 5, "password_empty", "Is the Password field still empty?", "state", "bool",
       lambda p: _b(p.locator("#password").input_value() == "")),
    _P(T, 6, "password_value", "What value is currently in the Password field?", "state", "string",
       lambda p: p.locator("#password").input_value()),
    _P(T, 6, "field_filled", "Which field was filled in by the last action?", "change", "choice",
       lambda p: "Password" if p.locator("#password").input_value() else "Username", ["Username", "Password"]),
    _P(T, 7, "flash", "What confirmation message is shown after logging in?", "feedback", "string",
       lambda p: _n(p.locator("#flash").text_content().replace("×", ""))),
    _P(T, 7, "flash_kind", "Is the flash message styled as a success or an error (its CSS class)?",
       "attribute", "choice",
       lambda p: "success" if "success" in p.locator("#flash").get_attribute("class").split() else "error",
       ["success", "error"]),
    _P(T, 7, "secure_heading", "What is the heading of the page reached after login?", "change", "string",
       lambda p: _txt(p.locator("#content h2"))),
    _P(T, 7, "logged_user", "Which user is shown as logged in?", "text", "string",
       lambda p: _txt(p.locator("#username"))),
    _P(T, 7, "logout_href", "Which path does the Logout link go to?", "attribute", "string",
       lambda p: p.locator("a[href*=logout]").get_attribute("href")),
    _P(T, 7, "logout_label", "Which link should you click to log out?", "affordance", "string",
       lambda p: _txt(p.locator("a[href*=logout]"))),
]


# --------------------------------------------------------------------------- saucedemo shared

def _names(p: Page) -> list[str]:
    return [_n(t) for t in p.locator(".inventory_item_name").all_text_contents()]


def _price_of(name: str):
    def f(p: Page) -> str:
        item = p.locator(".inventory_item, .cart_item").filter(
            has=p.locator(".inventory_item_name", has_text=re.compile("^" + re.escape(name) + "$")))
        return _txt(item.locator(".inventory_item_price").first)
    return f


def _badge(p: Page) -> str:
    b = p.locator(".shopping_cart_badge")
    return _txt(b) if b.count() else "0"


def _removable(p: Page) -> list[str]:
    items = p.locator(".inventory_item").filter(has=p.locator("button", has_text="Remove"))
    return [_n(t) for t in items.locator(".inventory_item_name").all_text_contents()]


def _sort_label(p: Page) -> str:
    return _n(p.locator(".product_sort_container").evaluate("s => s.selectedOptions[0].text"))


def _prices(p: Page) -> list[float]:
    return [float(_n(t).lstrip("$")) for t in p.locator(".inventory_item_price").all_text_contents()]


def _login_probes(T: str) -> list[Probe]:
    return [
        _P(T, 0, "brand", "What is the name of the store shown on the login page?", "text", "string",
           lambda p: _txt(p.locator(".login_logo"))),
        _P(T, 0, "num_usernames", "How many accepted usernames are listed?", "count", "int",
           lambda p: str(len([l for l in p.locator("#login_credentials").inner_text().splitlines()[1:]
                              if l.strip()]))),
        _P(T, 0, "password_type", "What is the input type of the password field?", "attribute", "string",
           lambda p: p.locator("#password").get_attribute("type")),
        _P(T, 1, "username_value", "What value is in the Username field?", "state", "string",
           lambda p: p.locator("#user-name").input_value()),
        _P(T, 1, "field_filled", "Which field was filled in by the last action?", "change", "choice",
           lambda p: "Password" if p.locator("#password").input_value() else "Username", ["Username", "Password"]),
        _P(T, 2, "password_value", "What value is in the Password field?", "state", "string",
           lambda p: p.locator("#password").input_value()),
        _P(T, 2, "login_enabled", "Is the Login button enabled?", "affordance", "bool",
           lambda p: _b(p.locator("#login-button").is_enabled())),
    ]


def _inventory_probes(T: str, step: int) -> list[Probe]:
    """Probes for the freshly-loaded inventory page (default Name A-Z sort)."""
    return [
        _P(T, step, "title", "What is the title of the page shown after login?", "change", "string",
           lambda p: _txt(p.locator(".title"))),
        _P(T, step, "num_products", "How many products are listed?", "count", "int",
           lambda p: str(p.locator(".inventory_item").count())),
        _P(T, step, "sort", "Which sort order is currently selected?", "state", "choice", _sort_label,
           ["Name (A to Z)", "Name (Z to A)", "Price (low to high)", "Price (high to low)"]),
        _P(T, step, "price_bolt", "What is the price of the Sauce Labs Bolt T-Shirt?", "relation", "string",
           _price_of("Sauce Labs Bolt T-Shirt")),
        _P(T, step, "cart_empty", "Is the shopping cart empty?", "state", "bool",
           lambda p: _b(_badge(p) == "0")),
        _P(T, step, "price_last", "What is the price of the last product in the list?", "offscreen", "string",
           lambda p: _txt(p.locator(".inventory_item_price").last)),
        _P(T, step, "footer_year", "Which year is shown in the footer copyright notice?", "offscreen", "string",
           lambda p: re.search(r"\b(20\d\d)\b", p.locator(".footer_copy").text_content()).group(1)),
        _P(T, step, "linkedin_url", "What URL does the LinkedIn footer link point to?", "attribute", "string",
           lambda p: p.locator(".social_linkedin a").get_attribute("href")),
    ]


# --------------------------------------------------------------------------- saucedemo_checkout
# 0-2 login | 3 inventory | 4 sorted lohi | 5 add 1st | 6 add 2nd | 7 cart | 8 checkout step one

T = "saucedemo_checkout"
saucedemo_checkout = _login_probes(T) + _inventory_probes(T, 3) + [
    _P(T, 4, "sort", "Which sort order is currently selected?", "state", "choice", _sort_label,
       ["Name (A to Z)", "Name (Z to A)", "Price (low to high)", "Price (high to low)"]),
    _P(T, 4, "new_first", "After re-sorting, which product is now listed first?", "change", "string",
       lambda p: _names(p)[0]),
    _P(T, 4, "most_expensive", "Which product is the most expensive?", "relation", "string",
       lambda p: _names(p)[max(range(len(_prices(p))), key=lambda i: _prices(p)[i])]),
    _P(T, 4, "last_price", "What is the price of the last product in the list?", "offscreen", "string",
       lambda p: _txt(p.locator(".inventory_item_price").last)),
    _P(T, 5, "badge", "What number does the cart badge show?", "state", "int", _badge),
    _P(T, 5, "added", "Which product's button changed to 'Remove' after the last action?", "change", "string",
       lambda p: _removable(p)[0]),
    _P(T, 6, "badge", "What number does the cart badge show?", "state", "int", _badge),
    _P(T, 6, "added2", "Which product was just added to the cart by the last action?", "change", "string",
       lambda p: _removable(p)[-1]),
    _P(T, 7, "cart_title", "What is the title of the page now shown?", "change", "string",
       lambda p: _txt(p.locator(".title"))),
    _P(T, 7, "cart_count", "How many line items are in the cart?", "count", "int",
       lambda p: str(p.locator(".cart_item").count())),
    _P(T, 7, "cart_price_light", "What is the price of the Sauce Labs Bike Light in the cart?", "relation", "string",
       _price_of("Sauce Labs Bike Light")),
    _P(T, 7, "qty_onesie", "What quantity of Sauce Labs Onesie is in the cart?", "relation", "int",
       lambda p: _txt(p.locator(".cart_item").filter(has_text="Sauce Labs Onesie").locator(".cart_quantity"))),
    _P(T, 8, "num_fields", "How many information fields must be filled in?", "count", "int",
       lambda p: str(p.locator(".checkout_info input[type=text]").count())),
    _P(T, 8, "first_empty", "Is the First Name field empty?", "state", "bool",
       lambda p: _b(p.locator("#first-name").input_value() == "")),
    _P(T, 8, "continue_label", "What is the label of the control that continues the checkout?",
       "affordance", "string", lambda p: p.locator("#continue").get_attribute("value")),
]


# --------------------------------------------------------------------------- saucedemo_menu
# 0-2 login | 3 inventory | 4 product detail | 5 added | 6 back to list | 7 menu open | 8 menu closed

def _menu_open(p: Page) -> bool:
    return p.locator(".bm-menu-wrap").get_attribute("aria-hidden") == "false"


T = "saucedemo_menu"
saucedemo_menu = _login_probes(T) + _inventory_probes(T, 3) + [
    _P(T, 4, "detail_name", "Which product's detail page is open?", "change", "string",
       lambda p: _txt(p.locator(".inventory_details_name"))),
    _P(T, 4, "detail_price", "What is the price of the product shown?", "relation", "string",
       lambda p: _txt(p.locator(".inventory_details_price"))),
    _P(T, 4, "detail_alt", "What is the alt text of the product image?", "attribute", "string",
       lambda p: p.locator("img.inventory_details_img").get_attribute("alt")),
    _P(T, 4, "back_btn", "Which button returns to the product list?", "affordance", "string",
       lambda p: _txt(p.locator("#back-to-products"))),
    _P(T, 5, "badge", "What number does the cart badge show?", "state", "int", _badge),
    _P(T, 5, "btn_now", "What does the product's cart button say after the last action?", "change", "string",
       lambda p: _txt(p.locator(".inventory_details_desc_container button"))),
    _P(T, 6, "backpack_btn", "What does the Sauce Labs Backpack's cart button say?", "relation", "string",
       lambda p: _txt(p.locator(".inventory_item").filter(has_text="Sauce Labs Backpack").locator("button"))),
    _P(T, 6, "add_buttons", "How many products show an 'Add to cart' button?", "count", "int",
       lambda p: str(p.locator(".inventory_item button", has_text="Add to cart").count())),
    _P(T, 7, "menu_open", "Is the side menu open?", "state", "bool", lambda p: _b(_menu_open(p))),
    _P(T, 7, "menu_items", "How many items does the side menu list?", "count", "int",
       lambda p: str(p.locator(".bm-item-list .bm-item").count())),
    _P(T, 7, "about_href", "Where does the About menu item link to?", "attribute", "string",
       lambda p: p.locator("#about_sidebar_link").get_attribute("href")),
    _P(T, 7, "logout_item", "Which menu item logs you out?", "affordance", "string",
       lambda p: _txt(p.locator("#logout_sidebar_link"))),
    _P(T, 7, "menu_appeared", "What is the top item of the menu that appeared after the last action?", "change", "string",
       lambda p: _txt(p.locator(".bm-item-list .bm-item").first)),
    _P(T, 8, "menu_open", "Is the side menu open?", "state", "bool", lambda p: _b(_menu_open(p))),
    _P(T, 8, "menu_closed", "Did the side menu close after the last action?", "change", "bool",
       lambda p: _b(not _menu_open(p))),
]


# --------------------------------------------------------------------------- demoqa_widgets
# 0 text-box | 1 name | 2 email | 3 address | 4 submitted | 5 tabs page | 6 Origin | 7 Use

def _sel_tab(p: Page) -> str:
    return _txt(p.locator("[role=tab][aria-selected=true]"))


T = "demoqa_widgets"
demoqa_widgets = [
    _P(T, 0, "heading", "What is the main heading of the page?", "text", "string",
       lambda p: _txt(p.locator("h1"))),
    _P(T, 0, "num_fields", "How many text-entry fields does the form have?", "count", "int",
       lambda p: str(p.locator("#userForm input, #userForm textarea").count())),
    _P(T, 0, "email_placeholder", "What placeholder text does the Email field show?", "attribute", "string",
       lambda p: p.locator("#userEmail").get_attribute("placeholder")),
    _P(T, 0, "checkbox_href", "Which path does the 'Check Box' sidebar link go to?", "attribute", "string",
       lambda p: p.locator("a", has_text=re.compile("^Check Box$")).first.get_attribute("href")),
    _P(T, 0, "num_elements", "How many pages are listed under the expanded 'Elements' menu group?", "count", "int",
       lambda p: str(p.evaluate("document.querySelector('a[href=\"/text-box\"]').closest('ul')"
                                ".querySelectorAll(':scope > li').length"))),
    _P(T, 0, "name_empty", "Is the Full Name field empty?", "state", "bool",
       lambda p: _b(p.locator("#userName").input_value() == "")),
    _P(T, 0, "submit", "Which button submits the form?", "affordance", "string",
       lambda p: _txt(p.locator("#submit"))),
    _P(T, 1, "name_value", "What value is in the Full Name field?", "state", "string",
       lambda p: p.locator("#userName").input_value()),
    _P(T, 1, "field_filled", "Which field was filled in by the last action?", "change", "choice",
       lambda p: next((lab for sel, lab in [("#currentAddress", "Current Address"), ("#userEmail", "Email"),
                                            ("#userName", "Full Name")] if p.locator(sel).input_value()), "none"),
       ["Full Name", "Email", "Current Address", "Permanent Address"]),
    _P(T, 2, "email_value", "What value is in the Email field?", "state", "string",
       lambda p: p.locator("#userEmail").input_value()),
    _P(T, 2, "field_filled", "Which field was filled in by the last action?", "change", "choice",
       lambda p: next((lab for sel, lab in [("#currentAddress", "Current Address"), ("#userEmail", "Email"),
                                            ("#userName", "Full Name")] if p.locator(sel).input_value()), "none"),
       ["Full Name", "Email", "Current Address", "Permanent Address"]),
    _P(T, 3, "address_value", "What value is in the Current Address field?", "state", "string",
       lambda p: p.locator("#currentAddress").input_value()),
    _P(T, 3, "permanent_empty", "Is the Permanent Address field empty?", "state", "bool",
       lambda p: _b(p.locator("#permanentAddress").input_value() == "")),
    _P(T, 3, "output_shown", "Is a submitted-data output section shown yet?", "feedback", "bool",
       lambda p: _b(p.locator("#output p").count() > 0)),
    _P(T, 4, "output_name", "What name does the output section show after submitting?", "feedback", "string",
       lambda p: _txt(p.locator("#output #name")).split(":", 1)[1].strip()),
    _P(T, 4, "output_email", "What email does the output section show?", "feedback", "string",
       lambda p: _txt(p.locator("#output #email")).split(":", 1)[1].strip()),
    _P(T, 4, "output_lines", "How many lines does the output section contain?", "count", "int",
       lambda p: str(p.locator("#output p").count())),
    _P(T, 4, "output_address", "In the output, which address is shown on the 'Current Address' line?",
       "relation", "string",
       lambda p: _txt(p.locator("#output #currentAddress")).split(":", 1)[1].strip()),
    _P(T, 4, "output_appeared", "Did an output section appear after the last action?", "change", "bool",
       lambda p: _b(p.locator("#output p").count() > 0)),
    _P(T, 5, "heading", "What is the main heading of the new page?", "change", "string",
       lambda p: _txt(p.locator("h1"))),
    _P(T, 5, "selected_tab", "Which tab is selected?", "state", "choice", _sel_tab,
       ["What", "Origin", "Use", "More"]),
    _P(T, 5, "num_tabs", "How many tabs are there?", "count", "int",
       lambda p: str(p.locator("[role=tab]").count())),
    _P(T, 5, "disabled_tab", "Which tab is disabled?", "affordance", "choice",
       lambda p: _txt(p.locator("[role=tab][aria-disabled=true]")), ["What", "Origin", "Use", "More"]),
    _P(T, 5, "tabs_href", "Which path does the 'Tabs' sidebar link go to?", "attribute", "string",
       lambda p: p.locator("a", has_text=re.compile("^Tabs$")).first.get_attribute("href")),
    _P(T, 6, "selected_tab", "Which tab is selected?", "state", "choice", _sel_tab,
       ["What", "Origin", "Use", "More"]),
    _P(T, 6, "author", "According to the visible tab panel, which Roman author wrote the source text?",
       "text", "string",
       lambda p: "Cicero" if "Cicero" in p.locator("[role=tabpanel]:visible").text_content() else "unknown"),
    _P(T, 6, "became_selected", "Which tab became selected after the last action?", "change", "choice",
       _sel_tab, ["What", "Origin", "Use", "More"]),
    _P(T, 7, "selected_tab", "Which tab is selected?", "state", "choice", _sel_tab,
       ["What", "Origin", "Use", "More"]),
    _P(T, 7, "more_disabled", "Is the 'More' tab disabled?", "state", "bool",
       lambda p: _b(p.locator("#demo-tab-more").get_attribute("aria-disabled") == "true")),
    _P(T, 7, "became_selected", "Which tab became selected after the last action?", "change", "choice",
       _sel_tab, ["What", "Origin", "Use", "More"]),
]


# --------------------------------------------------------------------------- react_docs
# 0 home | 1 /learn | 2 search open | 3 typed useState | 4 useState page | 5 scrolled | 6 /reference/react

def _h1(p: Page) -> str:
    return _txt(p.locator("article h1, main h1").first)


def _docsearch_open(p: Page) -> bool:
    return p.locator(".DocSearch-Modal").count() > 0


T = "react_docs"
react_docs = [
    _P(T, 0, "h1", "What is the main heading of the page?", "text", "string",
       lambda p: _txt(p.locator("h1").first)),
    _P(T, 0, "version", "Which React version does the header show?", "text", "string",
       lambda p: _txt(p.locator("nav a[href='/versions']"))),
    _P(T, 0, "translations_href", "Which path does the Translations (globe) link go to?", "attribute", "string",
       lambda p: p.locator("nav a[aria-label='Translations']").get_attribute("href")),
    _P(T, 0, "conf_selected", "Which event is selected in the conference example's Event dropdown?",
       "offscreen", "string",
       lambda p: _n(p.locator("select").first.evaluate("s => s.selectedOptions[0].text"))),
    _P(T, 0, "conf_videos", "How many videos does the conference example list (per its heading)?",
       "offscreen", "int",
       lambda p: re.match(r"\d+", _txt(p.locator("h2", has_text=re.compile(r"^\d+ Videos$")).last)).group(0)),
    _P(T, 0, "reference_link", "Which top-navigation link leads to the API reference?", "affordance", "string",
       lambda p: _txt(p.locator("nav").first.locator("a[href='/reference/react']").first)),
    _P(T, 1, "h1", "What is the main heading of the page now shown?", "change", "string", _h1),
    _P(T, 1, "learn_items", "How many items are in the 'You will learn' list?", "count", "int",
       lambda p: str(p.locator("article h3", has_text="You will learn").locator("xpath=following::ul[1]/li").count())),
    _P(T, 1, "current_sidebar", "Which sidebar entry is marked as the current page?", "state", "string",
       lambda p: _txt(p.locator("a[aria-current=page]").first)),
    _P(T, 1, "last_section", "What is the title of the last section on the page?", "offscreen", "string",
       lambda p: _own_text(p.locator("article h2").last)),
    _P(T, 1, "next_href", "Which path does the 'Next' link at the bottom of the page go to?", "attribute", "string",
       lambda p: p.locator("article a[href='/learn/tutorial-tic-tac-toe']").last.get_attribute("href")),
    _P(T, 2, "search_open", "Is the search dialog open?", "state", "bool", lambda p: _b(_docsearch_open(p))),
    _P(T, 2, "search_empty", "Is the search box empty?", "state", "bool",
       lambda p: _b(p.locator(".DocSearch-Input").input_value() == "")),
    _P(T, 2, "search_placeholder", "What placeholder text does the search box have?", "attribute", "string",
       lambda p: p.locator(".DocSearch-Input").get_attribute("placeholder")),
    _P(T, 3, "query", "What text is in the search box?", "state", "string",
       lambda p: p.locator(".DocSearch-Input").input_value()),
    _P(T, 3, "num_hits", "How many search suggestions are shown?", "count", "int",
       lambda p: str(p.locator(".DocSearch-Hit").count())),
    _P(T, 3, "selected_hit", "Which suggestion is currently highlighted?", "state", "string",
       lambda p: _txt(p.locator(".DocSearch-Hit[aria-selected=true] .DocSearch-Hit-title").first)),
    _P(T, 3, "first_hit_href", "Which URL path does the first suggestion link to?", "attribute", "string",
       lambda p: p.locator(".DocSearch-Hit a").first.get_attribute("href")),
    _P(T, 3, "first_group", "Under which category are the first suggestions grouped?", "relation", "string",
       lambda p: _txt(p.locator(".DocSearch-Hit-source").first)),
    _P(T, 4, "h1", "What is the main heading of the page now shown?", "change", "string", _h1),
    _P(T, 4, "num_troubleshooting", "How many troubleshooting topics does the page's contents list?",
       "count", "int",
       lambda p: str(p.locator("article a[href='#troubleshooting']").first.locator("xpath=following-sibling::ul[1]/li")
                     .count())),
    _P(T, 4, "state_var_href", "Which path does the 'state variable' link in the intro go to?",
       "attribute", "string",
       lambda p: p.locator("article p a", has_text=re.compile("^state variable$")).first.get_attribute("href")),
    _P(T, 4, "num_examples", "How many examples are in the 'Basic useState examples' set?", "offscreen", "int",
       lambda p: re.search(r"of (\d+)", _txt(p.locator("article h4", has_text="Example 1 of").first)).group(1)),
    _P(T, 5, "h1", "What is the main heading (title) of the current page?", "offscreen", "string", _h1),
    _P(T, 5, "h1_changed", "Did the page's main heading change after the last action?", "change", "bool",
       lambda p: _b(_h1(p) != "useState")),
    _P(T, 5, "last_h2", "What is the last top-level (h2) section of the page?", "offscreen", "string",
       lambda p: _own_text(p.locator("article h2").last)),
    _P(T, 6, "h1", "What is the main heading of the page now shown?", "change", "string", _h1),
    _P(T, 6, "react_dom_hooks_href", "Which path does the 'Hooks' link under 'React DOM' go to?",
       "attribute", "string",
       lambda p: p.locator("article h2", has_text="React DOM").locator("xpath=following::ul[1]//a").first
       .get_attribute("href")),
    _P(T, 6, "react_subsections", "How many subsections are listed under the 'React' heading?", "relation", "int",
       lambda p: str(p.locator("article h2").first.locator("xpath=following::ul[1]/li").count())),
    _P(T, 6, "last_h2", "What is the last top-level (h2) section of the page?", "offscreen", "string",
       lambda p: _own_text(p.locator("article h2").last)),
]


# --------------------------------------------------------------------------- mdn_menus_search
# 0 home | 1 JS menu | 2 CSS menu | 3 closed | 4 search open | 5 typed flexbox | 6 Flexbox page | 7 scrolled
# (avoid ad links)

def _expanded(p: Page, name: str) -> bool:
    return p.get_by_role("button", name=name, exact=True).get_attribute("aria-expanded") == "true"


_MENUS = ["HTML", "CSS", "JavaScript", "Web APIs", "All", "Learn", "Tools", "About"]


def _open_menu(p: Page) -> str:
    return next((m for m in _MENUS if _expanded(p, m)), "none")


def _mdn_dialog(p: Page) -> bool:
    return p.get_by_role("dialog").count() > 0


def _mdn_h1(p: Page) -> str:
    return _txt(p.locator("main h1").first)


T = "mdn_menus_search"
mdn_menus_search = [
    _P(T, 0, "h1", "What is the main heading of the page?", "text", "string", lambda p: _txt(p.locator("h1").first)),
    _P(T, 0, "num_menus", "How many top-level menu buttons are in the main navigation?", "count", "int",
       lambda p: str(p.get_by_role("banner").get_by_role("navigation").nth(1).get_by_role("button").count())),
    _P(T, 0, "js_expanded", "Is the JavaScript menu expanded?", "state", "bool",
       lambda p: _b(_expanded(p, "JavaScript"))),
    _P(T, 0, "css_link_href", "Which path does the 'CSS' link in the intro sentence go to?", "attribute", "string",
       lambda p: p.get_by_role("paragraph").filter(has_text="Documenting").get_by_role("link", name="CSS", exact=True)
       .get_attribute("href")),
    _P(T, 0, "first_featured", "What is the title of the first featured article?", "offscreen", "string",
       lambda p: _txt(p.locator("h2", has_text="Featured articles").locator("xpath=following::h3[1]"))),
    _P(T, 1, "open_menu", "Which navigation menu is open?", "change", "choice", _open_menu, _MENUS + ["none"]),
    _P(T, 1, "js_ref_links", "How many links are listed under 'JS reference' (including 'See all…')?",
       "count", "int", lambda p: str(p.locator("dt:has-text('JS reference') + dd a").count())),
    _P(T, 1, "builtins_href", "Which path does the 'Standard built-in objects' link go to?", "attribute", "string",
       lambda p: p.get_by_role("link", name="Standard built-in objects").get_attribute("href")),
    _P(T, 1, "js_first_guide", "What is the first link listed under 'JS guides'?", "relation", "string",
       lambda p: _txt(p.locator("dt:has-text('JS guides') + dd a").first)),
    _P(T, 2, "open_menu", "Which navigation menu is open?", "state", "choice", _open_menu, _MENUS + ["none"]),
    _P(T, 2, "js_still_open", "Is the JavaScript menu still expanded?", "change", "bool",
       lambda p: _b(_expanded(p, "JavaScript"))),
    _P(T, 2, "css_first_ref", "What is the first link listed under 'CSS reference'?", "relation", "string",
       lambda p: _txt(p.locator("dt:has-text('CSS reference') + dd a").first)),
    _P(T, 3, "open_menu", "Which navigation menu is open, if any?", "change", "choice", _open_menu,
       _MENUS + ["none"]),
    _P(T, 4, "search_open", "Is a search dialog open?", "change", "bool", lambda p: _b(_mdn_dialog(p))),
    _P(T, 4, "search_empty", "Is the search box empty?", "state", "bool",
       lambda p: _b(p.get_by_role("combobox", name="Search").input_value() == "")),
    _P(T, 5, "query", "What text is in the search box?", "state", "string",
       lambda p: p.get_by_role("combobox", name="Search").input_value()),
    _P(T, 5, "num_results", "How many results does the search status report?", "feedback", "int",
       lambda p: re.search(r"\d+", p.get_by_role("status").first.text_content()).group(0)),
    _P(T, 5, "selected", "What is the title of the highlighted (selected) result?", "state", "string",
       lambda p: _txt(p.locator("[role=option][aria-selected=true] mark").first)),
    _P(T, 5, "enter_target", "Which page path would pressing Enter in the search box open?", "affordance", "string",
       lambda p: p.locator("[role=option][aria-selected=true] a").first.get_attribute("href")),
    _P(T, 5, "first_href", "Which path does the first search result link to?", "attribute", "string",
       lambda p: p.get_by_role("listbox", name="Search results").get_by_role("link").first.get_attribute("href")),
    _P(T, 5, "glossary_rel", "Which section of MDN does the 'Flexbox' glossary-style result belong to?",
       "relation", "string",
       lambda p: _n(p.get_by_role("listbox", name="Search results").get_by_role("link")
                    .filter(has_text=re.compile(r"^\s*Glossary")).first.text_content()).split()[0]),
    _P(T, 6, "h1", "What is the main heading of the page now shown?", "change", "string", _mdn_h1),
    _P(T, 6, "toc_count", "How many entries does the 'In this article' table of contents have?", "count", "int",
       lambda p: str(p.get_by_role("navigation").filter(has=p.get_by_role("heading", name="In this article"))
                     .get_by_role("link").count())),
    _P(T, 6, "next_href", "Which path does the 'Next' link go to?", "attribute", "string",
       lambda p: p.get_by_role("main").get_by_role("link", name="Next", exact=True).first.get_attribute("href")),
    _P(T, 6, "see_also_first", "What is the first link in the 'See also' section?", "offscreen", "string",
       lambda p: _txt(p.get_by_role("region", name="See also").get_by_role("listitem").first.get_by_role("link"))),
    _P(T, 6, "last_modified", "On what date was the page last modified?", "offscreen", "string",
       lambda p: _txt(p.locator("main time").first)),
    _P(T, 7, "h1", "What is the main heading (title) of the current page?", "offscreen", "string", _mdn_h1),
    _P(T, 7, "h1_changed", "Did the page's main heading change after the last action?", "change", "bool",
       lambda p: _b(_mdn_h1(p) != "Flexbox")),
    _P(T, 7, "last_h2", "What is the last h2 section heading on the page?", "offscreen", "string",
       lambda p: _txt(p.locator("main h2").last)),
    _P(T, 7, "prereq_first", "What is the first prerequisite linked in the prerequisites table?", "offscreen", "string",
       lambda p: _txt(p.get_by_role("rowheader", name="Prerequisites:").locator("xpath=following-sibling::*[1]//a")
                      .first)),
]


# --------------------------------------------------------------------------- github_repo
# 0 repo root | 1 packages/ | 2 packages/playwright-core/ | 3 package.json | 4 back at root | 5 issues | 6 pulls

def _gh_h1(p: Page) -> str:
    return _txt(p.locator("h1:visible").first)


def _rows(p: Page, kind: str) -> Locator:
    return p.get_by_role("table", name="Folders and files").get_by_role(
        "link", name=re.compile(r", \(" + kind + r"\)$"))


def _repo_tab(p: Page) -> str:
    # link text includes a counter badge ("Issues44 (44)"); keep the label only
    t = _txt(p.get_by_role("navigation", name="Repository").locator("a[aria-current=page]").first)
    return re.match(r"[A-Za-z][A-Za-z ]*[A-Za-z]", t).group(0)


def _gh_root(T: str, s: int, prefix: str = "", only: set[str] | None = None) -> list[Probe]:
    probes = [
        _P(T, s, prefix + "about", "What is the repository's one-line description (About)?", "text", "string",
           lambda p: _txt(p.locator("h2", has_text=re.compile("^About$")).locator("visible=true").first
                          .locator("xpath=following-sibling::p[1]"))),
        _P(T, s, prefix + "homepage", "What website URL does the repository's About section link to?",
           "attribute", "string",
           lambda p: p.get_by_role("link", name="playwright.dev", exact=True).first.get_attribute("href")),
        _P(T, s, prefix + "branch", "Which branch is currently selected?", "state", "string",
           lambda p: _txt(p.get_by_role("button", name=re.compile("branch$")).first)),
        _P(T, s, prefix + "license", "Under which license is the repository published?", "offscreen", "string",
           lambda p: _txt(p.get_by_role("link", name=re.compile("license$")).first).removesuffix(" license")),
        _P(T, s, prefix + "num_topics", "How many topic tags does the repository have?", "count", "int",
           lambda p: str(p.locator("a[href^='/topics/']:visible").count())),
        _P(T, s, prefix + "star_href", "Where does the Star button lead when not signed in (path before '?')?",
           "attribute", "string",
           lambda p: p.get_by_role("link", name=re.compile(r"^Star")).first.get_attribute("href").split("?")[0]),
        _P(T, s, prefix + "readme_h1", "What is the title (h1) of the README?", "offscreen", "string",
           lambda p: re.sub(r"^\W+", "", _txt(p.locator(".markdown-body h1").first))),
        _P(T, s, prefix + "num_dirs", "How many folders are listed at the repository root?", "count", "int",
           lambda p: str(_rows(p, "Directory").count())),
        _P(T, s, prefix + "tab", "Which repository tab is selected?", "state", "string", _repo_tab),
    ]
    return [pr for pr in probes if only is None or pr.id.split(".")[-1].removeprefix(prefix) in only]


T = "github_repo"
github_repo = _gh_root(T, 0) + [
    _P(T, 1, "h1", "Which folder is now open?", "change", "string", _gh_h1),
    _P(T, 1, "num_entries", "How many entries (folders and files) does this folder list?", "count", "int",
       lambda p: str(_rows(p, "Directory|File").count())),
    _P(T, 1, "has_core", "Does this folder contain a 'playwright-core' folder?", "relation", "bool",
       lambda p: _b(_rows(p, "Directory").filter(has_text=re.compile("^playwright-core$")).count() > 0)),
    _P(T, 1, "tree_expanded", "Is the 'packages' item expanded in the file tree?", "state", "bool",
       lambda p: _b(p.get_by_role("treeitem", name="packages").first.get_attribute("aria-expanded") == "true")),
    _P(T, 2, "h1", "Which folder is now open?", "change", "string", _gh_h1),
    _P(T, 2, "breadcrumb_parent", "What is the parent folder in the breadcrumbs?", "relation", "string",
       lambda p: _txt(p.get_by_role("navigation", name="Breadcrumbs").get_by_role("link").last)),
    _P(T, 2, "readme_flavor", "According to this folder's README, which flavor of Playwright does the package "
       "contain?", "offscreen", "string",
       lambda p: re.search(r"contains the (.+?) flavor", _txt(p.locator(".markdown-body p").first)).group(1)),
    _P(T, 2, "pkg_json_href", "Which path does the package.json file link go to?", "attribute", "string",
       lambda p: _rows(p, "File").filter(has_text=re.compile(r"^package\.json$")).first.get_attribute("href")),
    _P(T, 3, "h1", "Which file is now open?", "change", "string", _gh_h1),
    _P(T, 3, "view_mode", "Is the file shown in Code view or Blame view?", "state", "choice",
       lambda p: "Code" if p.get_by_role("button", name="Code", exact=True).last.get_attribute("aria-pressed")
       == "true" else "Blame", ["Code", "Blame"]),
    _P(T, 3, "raw_href", "What URL does the Raw link point to?", "attribute", "string",
       lambda p: p.get_by_role("link", name="Raw", exact=True).first.get_attribute("href")),
    _P(T, 3, "edit_disabled", "Is the edit-file button disabled?", "affordance", "bool",
       lambda p: _b(p.get_by_role("button", name="You must be signed in to make or propose changes").first
                    .is_disabled())),
] + _gh_root(T, 4, "back_", {"license", "tab", "num_dirs"}) + [
    _P(T, 5, "h1", "What is the heading of the page now shown?", "change", "string", _gh_h1),
    _P(T, 5, "open_issues", "How many open issues are there (per the Open filter)?", "count", "int",
       lambda p: re.search(r"[\d,]+", _txt(p.get_by_role("list", name="Filter issues by state")
                                           .get_by_role("link").first)).group(0).replace(",", "")),
    _P(T, 5, "last_issue", "What is the title of the last issue listed on this page?", "offscreen", "string",
       lambda p: _txt(p.get_by_role("list", name="Issues").get_by_role("heading", level=3).last)),
    _P(T, 6, "open_prs", "How many open pull requests are there (per the Open filter)?", "count", "int",
       lambda p: re.search(r"[\d,]+", _txt(p.get_by_role("link", name=re.compile(r"^Open \("))
                                           .first)).group(0).replace(",", "")),
    _P(T, 6, "last_pr", "What is the title of the last pull request listed on this page?", "offscreen", "string",
       lambda p: _txt(p.get_by_role("list", name="Pull requests").get_by_role("heading", level=3).last)),
    _P(T, 6, "tab", "Which repository tab is selected?", "state", "string", _repo_tab),
]


# --------------------------------------------------------------------------- playwright_docs
# 0 intro (npm) | 1 pnpm | 2 yarn | 3 search open | 4 typed locator | 5 /docs/locators | 6 next doc

def _pw_tab(p: Page) -> str:
    return _txt(p.locator("[role=tab][aria-selected=true]").first)


def _pw_code(i: int):
    def f(p: Page) -> str:
        return _txt(p.locator("[role=tabpanel]:not([hidden]) code").nth(i))
    return f


def _pw_h1(p: Page) -> str:
    return _txt(p.locator("article h1").first)


_PKG = ["npm", "yarn", "pnpm"]

T = "playwright_docs"
playwright_docs = [
    _P(T, 0, "h1", "What is the main heading of the page?", "text", "string", _pw_h1),
    _P(T, 0, "pkg_tab", "Which package-manager tab is selected?", "state", "choice", _pw_tab, _PKG),
    _P(T, 0, "install_cmd", "What command installs Playwright with the selected package manager?",
       "relation", "string", _pw_code(0)),
    _P(T, 0, "copy_btn", "Which button copies the install command to the clipboard (its label)?",
       "affordance", "string",
       lambda p: p.locator("[role=tabpanel]:not([hidden])").first.locator("button").first.get_attribute("aria-label")),
    _P(T, 0, "learn_items", "How many items are in the 'You will learn' list?", "count", "int",
       lambda p: str(p.locator("article p", has_text="You will learn").locator("xpath=following-sibling::ul[1]/li")
                     .count())),
    _P(T, 0, "node_req", "Which Node.js versions are listed as system requirements?", "offscreen", "string",
       lambda p: _txt(p.locator("h2#system-requirements + ul li").first).removeprefix("Node.js:").strip()
       .rstrip(".")),
    _P(T, 0, "next_href", "Which path does the 'Next' pagination link go to?", "attribute", "string",
       lambda p: p.locator("a.pagination-nav__link--next").get_attribute("href")),
    _P(T, 0, "next_label", "What is the title of the next doc page?", "offscreen", "string",
       lambda p: _txt(p.locator("a.pagination-nav__link--next .pagination-nav__label"))),
    _P(T, 1, "pkg_tab", "Which package-manager tab is selected?", "state", "choice", _pw_tab, _PKG),
    _P(T, 1, "install_cmd", "What install command is shown now?", "change", "string", _pw_code(0)),
    _P(T, 1, "report_cmd", "What command opens the HTML test report with the selected package manager?",
       "offscreen", "string", _pw_code(2)),
    _P(T, 2, "pkg_tab", "Which package-manager tab is selected?", "state", "choice", _pw_tab, _PKG),
    _P(T, 2, "install_cmd", "What install command is shown now?", "change", "string", _pw_code(0)),
    _P(T, 2, "version_cmd", "What command prints the installed Playwright version with the selected package manager?",
       "offscreen", "string", _pw_code(-1)),
    _P(T, 3, "search_open", "Is the search dialog open?", "state", "bool",
       lambda p: _b(p.locator(".DocSearch-Modal").count() > 0)),
    _P(T, 3, "search_empty", "Is the search box empty?", "state", "bool",
       lambda p: _b(p.locator(".DocSearch-Input").input_value() == "")),
    _P(T, 4, "query", "What text is in the search box?", "state", "string",
       lambda p: p.locator(".DocSearch-Input").input_value()),
    _P(T, 4, "selected_hit", "Which suggestion is currently highlighted?", "state", "string",
       lambda p: _txt(p.locator(".DocSearch-Hit[aria-selected=true] .DocSearch-Hit-title").first)),
    _P(T, 4, "num_hits", "How many search suggestions are listed?", "count", "int",
       lambda p: str(p.locator(".DocSearch-Hit").count())),
    _P(T, 4, "first_hit_href", "Which path does the first suggestion link to?", "attribute", "string",
       lambda p: p.locator(".DocSearch-Hit a").first.get_attribute("href")),
    _P(T, 4, "first_group", "Under which category is the first suggestion grouped?", "relation", "string",
       lambda p: _txt(p.locator(".DocSearch-Hit-source").first)),
    _P(T, 4, "last_group", "What is the last category of suggestions in the list?", "offscreen", "string",
       lambda p: _txt(p.locator(".DocSearch-Hit-source").last)),
    _P(T, 5, "h1", "What is the main heading of the page now shown?", "change", "string", _pw_h1),
    _P(T, 5, "num_h2", "How many top-level (h2) sections does the page have?", "count", "int",
       lambda p: str(p.locator("article h2").count())),
    _P(T, 5, "last_h2", "What is the last top-level (h2) section of the page?", "offscreen", "string",
       lambda p: _txt(p.locator("article h2").last)),
    _P(T, 5, "next_href", "Which path does the 'Next' pagination link go to?", "attribute", "string",
       lambda p: p.locator("a.pagination-nav__link--next").get_attribute("href")),
    _P(T, 5, "active_sidebar", "Which sidebar entry is highlighted as the current page?", "state", "string",
       lambda p: _txt(p.locator("a.menu__link--active[aria-current=page]").first)),
    _P(T, 6, "h1", "What is the main heading of the page now shown?", "change", "string", _pw_h1),
    _P(T, 6, "prev_label", "What is the title of the previous doc page (pagination)?", "relation", "string",
       lambda p: _txt(p.locator("a.pagination-nav__link--prev .pagination-nav__label"))),
    _P(T, 6, "last_h2", "What is the last top-level (h2) section of the page?", "offscreen", "string",
       lambda p: _txt(p.locator("article h2").last)),
]


PROBES: dict[str, list[Probe]] = {
    "internet_dialogs": internet_dialogs,
    "saucedemo_checkout": saucedemo_checkout,
    "saucedemo_menu": saucedemo_menu,
    "demoqa_widgets": demoqa_widgets,
    "react_docs": react_docs,
    "mdn_menus_search": mdn_menus_search,
    "github_repo": github_repo,
    "playwright_docs": playwright_docs,
}
