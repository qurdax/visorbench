"""Probes for: todomvc, bookstore, quotes_login, hackernews, wikipedia,
internet_widgets, internet_dynamic.

Every `truth` reads the LIVE DOM (locators / page.evaluate) and never mutates the page.
Step indices follow tasks.py / tasks_extra.py: step 0 = after initial load,
step i = after the i-th scripted action.

"change" probes ask what differs from the previous step. Their truth is computed from the
current DOM plus a check that the expected transition really happened (e.g. the removed
item is absent now); if the check fails, truth raises and the probe is dropped at capture.
"""

import re

from playwright.sync_api import Page

from .schema import Probe

# --------------------------------------------------------------------------- helpers


def _norm(s: str | None) -> str:
    return " ".join((s or "").split())


def _text(sel: str, nth: int = 0):
    def f(p: Page) -> str:
        return _norm(p.locator(sel).nth(nth).text_content())
    return f


def _last_text(sel: str):
    def f(p: Page) -> str:
        return _norm(p.locator(sel).last.text_content())
    return f


def _count(sel: str):
    def f(p: Page) -> str:
        return str(p.locator(sel).count())
    return f


def _exists(sel: str):
    def f(p: Page) -> str:
        return "true" if p.locator(sel).count() > 0 else "false"
    return f


def _visible(sel: str):
    def f(p: Page) -> str:
        loc = p.locator(sel)
        return "true" if loc.count() > 0 and loc.first.is_visible() else "false"
    return f


def _attr(sel: str, name: str, nth: int = 0):
    def f(p: Page) -> str:
        v = p.locator(sel).nth(nth).get_attribute(name)
        if v is None:
            raise ValueError(f"{sel} has no attribute {name}")
        return _norm(v)
    return f


def _checked(sel: str, nth: int = 0):
    def f(p: Page) -> str:
        return "true" if p.locator(sel).nth(nth).is_checked() else "false"
    return f


def _value(sel: str, nth: int = 0):
    def f(p: Page) -> str:
        return p.locator(sel).nth(nth).input_value()
    return f


def _first_int(s: str) -> str:
    m = re.search(r"\d[\d,]*", s)
    if not m:
        raise ValueError(f"no int in {s!r}")
    return m.group(0).replace(",", "")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def P(task: str, step: int, name: str, question: str, kind: str, answer_type: str, truth, choices=None) -> Probe:
    return Probe(f"{task}.s{step}.{name}", step, question, kind, answer_type, truth, choices)


# --------------------------------------------------------------------------- todomvc

_TODO_LABELS = ".todo-list li label"


def _todo_texts(p: Page) -> list[str]:
    return [_norm(t) for t in p.locator(_TODO_LABELS).all_text_contents()]


def _todo_checked(text: str):
    def f(p: Page) -> str:
        li = p.locator(".todo-list li").filter(has=p.locator("label", has_text=text))
        return "true" if li.locator(".toggle").first.is_checked() else "false"
    return f


def _todo_listed(text: str):
    def f(p: Page) -> str:
        return "true" if text in _todo_texts(p) else "false"
    return f


def _items_left(p: Page) -> str:
    return _first_int(_norm(p.locator(".todo-count").text_content()))


def _selected_filter(p: Page) -> str:
    return _norm(p.locator(".filters a.selected").text_content())


def _todo_removed(text: str):
    def f(p: Page) -> str:
        _require(text not in _todo_texts(p), f"{text} still listed")
        return text
    return f


def _todo_newly_listed(text: str):
    def f(p: Page) -> str:
        _require(text in _todo_texts(p), f"{text} not listed")
        return text
    return f


_FILTERS = ["All", "Active", "Completed"]
T = "todomvc"
TODOMVC = [
    P(T, 0, "heading", "What is the main heading of the page?", "text", "string", _text("h1")),
    P(T, 0, "placeholder", "What placeholder text does the new-todo input show?", "attribute", "string",
      _attr(".new-todo", "placeholder")),
    P(T, 0, "count", "How many todos are listed?", "count", "int", _count(".todo-list li")),
    P(T, 0, "input_value", "What text is currently in the new-todo input?", "state", "string",
      lambda p: p.locator(".new-todo").input_value() or "(empty)"),
    P(T, 1, "added", "Which todo was added by the last action?", "change", "string", _last_text(_TODO_LABELS)),
    P(T, 1, "items_left", "How many items are left according to the counter?", "count", "int", _items_left),
    P(T, 1, "input_cleared", "Is the new-todo input empty now?", "state", "bool",
      lambda p: "true" if p.locator(".new-todo").input_value() == "" else "false"),
    P(T, 2, "added", "Which todo was added by the last action?", "change", "string", _last_text(_TODO_LABELS)),
    P(T, 2, "second", "What is the text of the 2nd todo in the list?", "relation", "string", _text(_TODO_LABELS, 1)),
    P(T, 3, "count", "How many todos are listed?", "count", "int", _count(".todo-list li")),
    P(T, 3, "ship_checked", "Is the todo 'ship v0.1' marked completed?", "state", "bool", _todo_checked("ship v0.1")),
    P(T, 3, "first", "What is the text of the first todo in the list?", "relation", "string", _text(_TODO_LABELS, 0)),
    P(T, 4, "milk_checked", "Is the todo 'buy milk' marked completed?", "state", "bool", _todo_checked("buy milk")),
    P(T, 4, "items_left", "How many items are left according to the counter?", "count", "int", _items_left),
    P(T, 4, "completed_which", "Which todo was just marked completed?", "change", "string",
      lambda p: _norm(p.locator(".todo-list li.completed label").first.text_content())),
    P(T, 4, "clear_btn", "Is a 'Clear completed' button available?", "affordance", "bool",
      _visible("button.clear-completed")),
    P(T, 5, "filter", "Which filter is currently selected?", "state", "choice", _selected_filter, _FILTERS),
    P(T, 5, "count", "How many todos are shown in the list?", "count", "int", _count(".todo-list li")),
    P(T, 5, "milk_listed", "Is 'buy milk' shown in the list?", "state", "bool", _todo_listed("buy milk")),
    P(T, 5, "removed", "Which todo disappeared from the list after the last action?", "change", "string",
      _todo_removed("buy milk")),
    P(T, 5, "completed_href", "What URL fragment does the 'Completed' filter link point to?", "attribute", "string",
      _attr(".filters a:text-is('Completed')", "href")),
    P(T, 6, "filter", "Which filter is currently selected?", "state", "choice", _selected_filter, _FILTERS),
    P(T, 6, "only", "Which todo is shown in the list?", "text", "string", _text(_TODO_LABELS, 0)),
    P(T, 6, "appeared", "Which todo is shown now that was not shown at the previous step?", "change", "string",
      _todo_newly_listed("buy milk")),
    P(T, 7, "count", "How many todos are shown in the list?", "count", "int", _count(".todo-list li")),
    P(T, 7, "toggle_all", "Is the 'Mark all as complete' toggle checked?", "state", "bool", _checked(".toggle-all")),
    P(T, 8, "removed", "Which todo was removed by the last action?", "change", "string", _todo_removed("buy milk")),
    P(T, 8, "clear_btn", "Is a 'Clear completed' button still available?", "affordance", "bool",
      _visible("button.clear-completed")),
    P(T, 8, "count", "How many todos are listed?", "count", "int", _count(".todo-list li")),
    P(T, 8, "first", "What is the text of the first todo in the list?", "relation", "string", _text(_TODO_LABELS, 0)),
]

# --------------------------------------------------------------------------- bookstore

_POD = "article.product_pod"
_POD_TITLE = "article.product_pod h3 a"


def _rating_of(sel: str, nth: int = 0):
    def f(p: Page) -> str:
        cls = p.locator(sel).nth(nth).get_attribute("class") or ""
        words = [w for w in cls.split() if w in ("One", "Two", "Three", "Four", "Five")]
        _require(len(words) == 1, f"no rating in {cls!r}")
        return words[0]
    return f


def _results_count(p: Page) -> str:
    return _first_int(_norm(p.locator("form.form-horizontal strong").first.text_content()))


def _current_page(p: Page) -> str:
    return _first_int(_norm(p.locator(".pager li.current").text_content()))


def _table_row(header: str):
    def f(p: Page) -> str:
        return _norm(p.locator("table.table-striped tr", has=p.locator(f"th:text-is('{header}')")).locator("td")
                     .text_content())
    return f


def _available_n(p: Page) -> str:
    return _first_int(_norm(p.locator(".product_main .availability").text_content()))


_RATINGS = ["One", "Two", "Three", "Four", "Five"]
B = "bookstore"
BOOKSTORE = [
    P(B, 0, "first_price", "What is the price of the first book listed?", "text", "string",
      _text(f"{_POD} .price_color")),
    P(B, 0, "first_full_title", "What is the full (untruncated) title of the first book listed?", "attribute", "string",
      _attr(_POD_TITLE, "title")),
    P(B, 0, "first_rating", "What star rating (One-Five) does the first book have?", "attribute", "choice",
      _rating_of(f"{_POD} p.star-rating"), _RATINGS),
    P(B, 0, "results", "How many results does the catalogue report in total?", "count", "int", _results_count),
    P(B, 0, "last_price", "What is the price of the last book listed on this page?", "offscreen", "string",
      _last_text(f"{_POD} .price_color")),
    P(B, 0, "pager", "Which page number of the catalogue is this?", "offscreen", "int", _current_page),
    P(B, 1, "heading", "What is the page heading?", "change", "string", _text(".page-header h1")),
    P(B, 1, "results", "How many results are in this category?", "count", "int", _results_count),
    P(B, 1, "third_title", "What is the full title of the 3rd book listed?", "attribute", "string",
      _attr(_POD_TITLE, "title", 2)),
    P(B, 1, "last_full_title", "What is the full title of the last book listed?", "offscreen", "string",
      lambda p: _norm(p.locator(_POD_TITLE).last.get_attribute("title"))),
    P(B, 2, "title", "What is the title of the book being viewed?", "change", "string", _text(".product_main h1")),
    P(B, 2, "price", "What is the price of this book?", "text", "string", _text(".product_main p.price_color")),
    P(B, 2, "available", "How many copies are available?", "count", "int", _available_n),
    P(B, 2, "upc", "What is the UPC of this book?", "offscreen", "string", _table_row("UPC")),
    P(B, 2, "category", "Which category does this book belong to (per the breadcrumb)?", "relation", "string",
      _text(".breadcrumb li", 2)),
    P(B, 2, "rating", "What star rating (One-Five) does this book have?", "attribute", "choice",
      _rating_of(".product_main p.star-rating"), _RATINGS),
    P(B, 2, "tax", "How much tax is charged on this book (per the product information table)?", "offscreen",
      "string", _table_row("Tax")),
    P(B, 3, "heading", "What is the page heading?", "change", "string", _text(".page-header h1")),
    P(B, 3, "second_price", "What is the price of the 2nd book listed?", "relation", "string",
      _text(f"{_POD} .price_color", 1)),
    P(B, 4, "title", "What is the title of the book being viewed?", "change", "string", _text(".product_main h1")),
    P(B, 4, "price", "What is the price of this book?", "text", "string", _text(".product_main p.price_color")),
    P(B, 4, "reviews", "How many reviews does this book have (per the product information table)?", "offscreen",
      "int", _table_row("Number of reviews")),
    P(B, 4, "image_alt", "What is the alt text of the product image?", "attribute", "string",
      _attr("#product_gallery img", "alt")),
    P(B, 5, "heading", "What is the page heading?", "change", "string", _text(".page-header h1")),
    P(B, 5, "categories", "How many book categories are listed in the sidebar?", "count", "int",
      _count(".side_categories ul ul li")),
    P(B, 6, "page", "Which page number of the catalogue is this?", "change", "int", _current_page),
    P(B, 6, "has_prev", "Is there a 'previous' page link?", "affordance", "bool", _exists(".pager li.previous a")),
    P(B, 7, "page", "Which page number of the catalogue is this?", "change", "int", _current_page),
    P(B, 7, "first_full_title", "What is the full title of the first book listed?", "attribute", "string",
      _attr(_POD_TITLE, "title")),
    P(B, 7, "last_rating", "What star rating (One-Five) does the last book on this page have?", "offscreen", "choice",
      lambda p: _rating_of(f"{_POD} p.star-rating", p.locator(_POD).count() - 1)(p), _RATINGS),
]

# --------------------------------------------------------------------------- quotes_login

_Q = ".quote"


def _quote_page_url(p: Page) -> str:
    return re.sub(r"^https?://[^/]+", "", p.url) or "/"


Q = "quotes_login"
QUOTES = [
    P(Q, 0, "first_author", "Who is the author of the first quote?", "text", "string", _text(f"{_Q} .author")),
    P(Q, 0, "count", "How many quotes are shown on the page?", "count", "int", _count(_Q)),
    P(Q, 0, "first_tags", "How many tags does the first quote have?", "count", "int",
      lambda p: str(p.locator(_Q).first.locator("a.tag").count())),
    P(Q, 0, "last_author", "Who is the author of the last quote on the page?", "offscreen", "string",
      _last_text(f"{_Q} .author")),
    P(Q, 0, "about_href", "What URL path does the first quote's '(about)' link point to?", "attribute", "string",
      lambda p: _norm(p.locator(_Q).first.locator("a", has_text="(about)").get_attribute("href"))),
    P(Q, 0, "login_link", "Is there a 'Login' link?", "affordance", "bool", _exists("a[href='/login']")),
    P(Q, 0, "top_tag", "What is the first tag in the 'Top Ten tags' list?", "text", "string",
      _text(".tags-box .tag-item a")),
    P(Q, 1, "fields", "How many text/password input fields does the login form have?", "count", "int",
      _count("form input[type=text], form input[type=password]")),
    P(Q, 1, "submit_label", "What is the label of the form's submit button?", "affordance", "string",
      _attr("input[type=submit]", "value")),
    P(Q, 1, "page", "Which page is shown: the quote list or the login form?", "change", "choice",
      lambda p: "login form" if p.locator("#username").count() else "quote list", ["quote list", "login form"]),
    P(Q, 1, "pwd_type", "Is the password field masked (input type password)?", "attribute", "bool",
      lambda p: "true" if p.locator("#password").get_attribute("type") == "password" else "false"),
    P(Q, 2, "username", "What value is in the username field?", "state", "string", _value("#username")),
    P(Q, 2, "changed_field", "Which field changed since the previous step?", "change", "choice",
      lambda p: "username" if p.locator("#username").input_value() and not p.locator("#password").input_value()
      else "none", ["username", "password", "none"]),
    P(Q, 2, "password_empty", "Is the password field still empty?", "state", "bool",
      lambda p: "true" if p.locator("#password").input_value() == "" else "false"),
    P(Q, 3, "pwd_len", "How many characters have been entered in the password field?", "state", "int",
      lambda p: str(len(p.locator("#password").input_value()))),
    P(Q, 3, "username", "What value is in the username field?", "state", "string", _value("#username")),
    P(Q, 4, "logged_in", "Is the user logged in (a Logout link is shown)?", "feedback", "bool",
      _exists("a[href='/logout']")),
    P(Q, 4, "first_author", "Who is the author of the first quote?", "text", "string", _text(f"{_Q} .author")),
    P(Q, 4, "goodreads", "Which external site does the footer credit with the quotes ('Quotes by: ...')?",
      "offscreen", "string", lambda p: _norm(p.locator("footer a").first.text_content())),
    P(Q, 5, "url", "What is the URL path of the current page?", "change", "string", _quote_page_url),
    P(Q, 5, "prev", "Is there a 'Previous' page link?", "affordance", "bool", _exists("li.previous a")),
    P(Q, 5, "third_author", "Who is the author of the 3rd quote on the page?", "relation", "string",
      _text(f"{_Q} .author", 2)),
    P(Q, 5, "last_author", "Who is the author of the last quote on the page?", "offscreen", "string",
      _last_text(f"{_Q} .author")),
    P(Q, 6, "heading", "Which tag is being viewed?", "change", "string",
      lambda p: _norm(p.locator("h3 a").first.text_content())),
    P(Q, 6, "count", "How many quotes are shown on the page?", "count", "int", _count(_Q)),
    P(Q, 6, "first_author", "Who is the author of the first quote?", "relation", "string", _text(f"{_Q} .author")),
    P(Q, 7, "logged_in", "Is the user logged in (a Logout link is shown)?", "feedback", "bool",
      _exists("a[href='/logout']")),
    P(Q, 7, "login_link", "Is a 'Login' link shown?", "change", "bool", _exists("a[href='/login']")),
]

# --------------------------------------------------------------------------- hackernews

_STORY = "tr.athing.submission"


def _story_title(nth: int):
    def f(p: Page) -> str:
        return _norm(p.locator(f"{_STORY} .titleline > a").nth(nth).text_content())
    return f


def _last_story_title(p: Page) -> str:
    return _norm(p.locator(f"{_STORY} .titleline > a").last.text_content())


def _rank(nth: int | None):
    def f(p: Page) -> str:
        loc = p.locator(f"{_STORY} .rank")
        loc = loc.last if nth is None else loc.nth(nth)
        return _first_int(_norm(loc.text_content()))
    return f


def _first_points(p: Page) -> str:
    return _first_int(_norm(p.locator(".subtext .score").first.text_content()))


def _first_user(p: Page) -> str:
    return _norm(p.locator(".subtext a[href^='user?id=']").first.text_content())


def _first_item_id(p: Page) -> str:
    v = p.locator(_STORY).first.get_attribute("id")
    _require(bool(v and v.isdigit()), "no item id")
    return v


def _first_timestamp(p: Page) -> str:
    v = p.locator(".subtext .age").first.get_attribute("title") or ""
    return v.split()[0]


def _first_comments(p: Page) -> str:
    links = p.locator(".subtext").first.locator("a").all_text_contents()
    for t in links:
        t = _norm(t)
        if t == "discuss":
            return "0"
        if "comment" in t:
            return _first_int(t)
    raise ValueError("no comments link")


H = "hackernews"
HN = [
    P(H, 0, "count", "How many stories are listed on the page?", "count", "int", _count(_STORY)),
    P(H, 0, "top_title", "What is the title of the #1 story?", "text", "string", _story_title(0)),
    P(H, 0, "top_points", "How many points does the #1 story have?", "text", "int", _first_points),
    P(H, 0, "top_user", "Which user submitted the #1 story?", "relation", "string", _first_user),
    P(H, 0, "top_comments", "How many comments does the #1 story have?", "relation", "int", _first_comments),
    P(H, 0, "top_id", "What is the item id of the #1 story (as used in its comments link)?", "attribute", "string",
      _first_item_id),
    P(H, 0, "top_time", "What is the exact submission timestamp (ISO format) of the #1 story?", "attribute",
      "string", _first_timestamp),
    P(H, 0, "last_title", "What is the title of the last story on the page?", "offscreen", "string",
      _last_story_title),
    P(H, 0, "more", "Is there a 'More' link to load further stories?", "affordance", "bool",
      _exists("a.morelink")),
    P(H, 1, "top_title", "What is the title of the first story listed now?", "change", "string", _story_title(0)),
    P(H, 1, "top_user", "Which user submitted the first story listed?", "relation", "string", _first_user),
    P(H, 1, "selected", "Which top navigation section is highlighted as current?", "state", "choice",
      lambda p: _norm(p.locator(".pagetop .topsel a").first.text_content()),
      ["new", "past", "comments", "ask", "show", "jobs"]),
    P(H, 1, "last_rank", "What is the rank number of the last story on the page?", "offscreen", "int", _rank(None)),
    P(H, 2, "date_heading", "Stories from which date are shown (as written on the page)?", "change", "string",
      lambda p: _norm(re.search(r"Stories from (.+?) \(UTC\)", p.locator("#bigbox").inner_text()).group(1))),
    P(H, 2, "top_title", "What is the title of the #1 story?", "text", "string", _story_title(0)),
    P(H, 2, "count", "How many stories are listed on the page?", "count", "int", _count(_STORY)),
    P(H, 3, "top_title", "What is the title of the #1 story?", "change", "string", _story_title(0)),
    P(H, 3, "second_title", "What is the title of the #2 story?", "relation", "string", _story_title(1)),
    P(H, 3, "top_id", "What is the item id of the #1 story (as used in its comments link)?", "attribute", "string",
      _first_item_id),
    P(H, 4, "first_rank", "What rank number does the first story on this page have?", "change", "int", _rank(0)),
    P(H, 4, "last_rank", "What rank number does the last story on this page have?", "offscreen", "int", _rank(None)),
    P(H, 4, "top_title", "What is the title of the first story on this page?", "text", "string", _story_title(0)),
    P(H, 4, "more_href", "Which page number does the 'More' link lead to (its p= parameter)?", "attribute", "int",
      lambda p: re.search(r"[?&]p=(\d+)", p.locator("a.morelink").get_attribute("href")).group(1)),
    P(H, 5, "first_rank", "What rank number does the first story on this page have?", "change", "int", _rank(0)),
    P(H, 5, "top_points", "How many points does the #1 story have?", "text", "int", _first_points),
    P(H, 5, "count", "How many stories are listed on the page?", "count", "int", _count(_STORY)),
]

# --------------------------------------------------------------------------- wikipedia

_VIEW_HEADING_JS = """() => {
  // last section heading whose top is above the viewport's vertical middle
  const hs = [...document.querySelectorAll('#mw-content-text h2, #mw-content-text h3')];
  let cur = null;
  for (const h of hs) { if (h.getBoundingClientRect().top < window.innerHeight / 2) cur = h; }
  return cur ? cur.textContent.trim() : '(lead section)';
}"""


def _section_in_view(p: Page) -> str:
    return _norm(p.evaluate(_VIEW_HEADING_JS))


def _h2s(p: Page) -> list[str]:
    return [_norm(t) for t in p.evaluate(
        "() => [...document.querySelectorAll('#mw-content-text h2')].map(h => h.textContent)")]


def _title(p: Page) -> str:
    return _norm(p.locator("#firstHeading").text_content())


def _ref_count(p: Page) -> str:
    return str(p.locator("#mw-content-text ol.references > li").count())


def _search_value(p: Page) -> str:
    return p.locator("input[name=search]").first.input_value()


def _lang_count(p: Page) -> str:
    lbl = p.locator("#p-lang-btn-checkbox").get_attribute("aria-label") or ""
    return _first_int(lbl)


def _first_img_alt(p: Page) -> str:
    v = p.evaluate("""() => { const i = [...document.querySelectorAll('#mw-content-text img')].find(i => i.alt);
      return i ? i.alt : null; }""")
    _require(bool(v), "no img alt")
    return _norm(v)


def _last_edited(p: Page) -> str:
    t = _norm(p.locator("#footer-info-lastmod").text_content())
    m = re.search(r"on (\d{1,2} \w+ \d{4})", t)
    _require(bool(m), t)
    return m.group(1)


def _first_suggestion(p: Page) -> str:
    # Typeahead timing is racy; if no suggestion is visible the probe raises and is dropped.
    items = p.locator(".cdx-search-input .cdx-menu-item:not(.cdx-menu-item--disabled)")
    _require(items.count() > 0 and items.first.is_visible(), "no visible suggestion")
    return _norm(items.first.locator(".cdx-menu-item__text__label").first.text_content())


W = "wikipedia"
WIKI = [
    P(W, 0, "title", "What is the article title?", "text", "string", _title),
    P(W, 0, "first_section", "What is the first section heading of the article?", "offscreen", "string",
      lambda p: _h2s(p)[0]),
    P(W, 0, "last_section", "What is the last top-level section heading of the article?", "offscreen", "string",
      lambda p: _h2s(p)[-1]),
    P(W, 0, "n_sections", "How many top-level sections (h2 headings) does the article have?", "count", "int",
      lambda p: str(len(_h2s(p)))),
    P(W, 0, "refs", "How many numbered references does the article list?", "offscreen", "int", _ref_count),
    P(W, 0, "img_alt", "What is the alt text of the first image in the article that has one?", "attribute",
      "string", _first_img_alt),
    P(W, 0, "langs", "In how many other languages is this article available?", "count", "int", _lang_count),
    P(W, 0, "search_empty", "Is the search box empty?", "state", "bool",
      lambda p: "true" if _search_value(p) == "" else "false"),
    P(W, 1, "section_in_view", "Which section of the article is currently scrolled into view?", "change",
      "string", _section_in_view),
    P(W, 1, "last_edited", "On what date was this page last edited (per the footer)?", "offscreen", "string",
      _last_edited),
    P(W, 1, "title", "What is the article title?", "text", "string", _title),
    P(W, 2, "search_value", "What text is in the search box?", "state", "string", _search_value),
    P(W, 2, "first_suggestion", "What is the title of the first search suggestion shown?", "feedback", "string",
      _first_suggestion),
    P(W, 2, "title", "What is the title of the article currently open?", "text", "string", _title),
    P(W, 3, "title", "What is the article title now?", "change", "string", _title),
    P(W, 3, "first_section", "What is the first section heading of the article?", "offscreen", "string",
      lambda p: _h2s(p)[0]),
    P(W, 3, "refs", "How many numbered references does the article list?", "offscreen", "int", _ref_count),
    P(W, 3, "url_path", "What is the URL path of the current page?", "attribute", "string",
      lambda p: re.sub(r"^https?://[^/]+", "", p.url)),
    P(W, 4, "section_in_view", "Which section of the article is currently scrolled into view?", "change",
      "string", _section_in_view),
    P(W, 4, "n_sections", "How many top-level sections (h2 headings) does the article have?", "count", "int",
      lambda p: str(len(_h2s(p)))),
    P(W, 5, "title", "What is the article title now?", "change", "string", _title),
    P(W, 5, "section_in_view", "Which section of the article is currently scrolled into view?", "state",
      "string", _section_in_view),
    P(W, 5, "langs", "In how many other languages is this article available?", "count", "int", _lang_count),
]

# --------------------------------------------------------------------------- internet_widgets


def _selected_option(p: Page) -> str:
    return _norm(p.locator("#dropdown option:checked").text_content())


def _n_checked(p: Page) -> str:
    return str(sum(1 for i in range(p.locator("#checkboxes input").count())
                   if p.locator("#checkboxes input").nth(i).is_checked()))


_OPTS = ["Please select an option", "Option 1", "Option 2"]
I = "internet_widgets"
WIDGETS = [
    P(I, 0, "heading", "What is the main heading of the page?", "text", "string", _text("h1.heading")),
    P(I, 0, "n_examples", "How many example links are listed?", "count", "int", _count("#content ul li a")),
    P(I, 0, "last_example", "What is the last example in the list?", "offscreen", "string",
      _last_text("#content ul li a")),
    P(I, 0, "dropdown_href", "What URL path does the 'Dropdown' link point to?", "attribute", "string",
      _attr("#content ul li a:text-is('Dropdown')", "href")),
    P(I, 0, "ribbon_alt", "What is the alt text of the ribbon image in the top-right corner?", "attribute", "string",
      _attr("img[alt*='Fork']", "alt")),
    P(I, 0, "footer", "Who is credited in the page footer ('Powered by ...')?", "offscreen", "string",
      lambda p: _norm(p.locator("#page-footer a").first.text_content())),
    P(I, 0, "third_example", "What is the 3rd example in the list?", "relation", "string",
      _text("#content ul li a", 2)),
    P(I, 1, "heading", "What is the page heading?", "change", "string", _text("#content h3")),
    P(I, 1, "selected", "Which option is currently selected in the dropdown?", "state", "choice", _selected_option,
      _OPTS),
    P(I, 1, "n_options", "How many options does the dropdown contain (including the placeholder)?", "count", "int",
      _count("#dropdown option")),
    P(I, 1, "placeholder_disabled", "Is the placeholder option ('Please select an option') disabled?", "state",
      "bool", lambda p: "true" if p.locator("#dropdown option").first.is_disabled() else "false"),
    P(I, 1, "opt2_value", "What is the value attribute of 'Option 2'?", "attribute", "string",
      _attr("#dropdown option:text-is('Option 2')", "value")),
    P(I, 2, "selected", "Which option is currently selected in the dropdown?", "change", "choice", _selected_option,
      _OPTS),
    P(I, 2, "opt1_selected", "Is 'Option 1' selected?", "state", "bool",
      lambda p: "true" if _selected_option(p) == "Option 1" else "false"),
    P(I, 3, "heading", "What is the main heading of the page?", "change", "string", _text("h1.heading")),
    P(I, 3, "checkboxes_href", "What URL path does the 'Checkboxes' link point to?", "attribute", "string",
      _attr("#content ul li a:text-is('Checkboxes')", "href")),
    P(I, 4, "heading", "What is the page heading?", "change", "string", _text("#content h3")),
    P(I, 4, "count", "How many checkboxes are on the page?", "count", "int", _count("#checkboxes input")),
    P(I, 4, "cb1", "Is checkbox 1 checked?", "state", "bool", _checked("#checkboxes input", 0)),
    P(I, 4, "cb2", "Is checkbox 2 checked?", "state", "bool", _checked("#checkboxes input", 1)),
    P(I, 5, "cb1", "Is checkbox 1 checked?", "change", "bool", _checked("#checkboxes input", 0)),
    P(I, 5, "n_checked", "How many checkboxes are checked?", "count", "int", _n_checked),
    P(I, 6, "cb2", "Is checkbox 2 checked?", "change", "bool", _checked("#checkboxes input", 1)),
    P(I, 6, "cb1", "Is checkbox 1 checked?", "state", "bool", _checked("#checkboxes input", 0)),
    P(I, 6, "n_checked", "How many checkboxes are checked?", "count", "int", _n_checked),
]

# --------------------------------------------------------------------------- internet_dynamic

_DEL = "#elements button"
D = "internet_dynamic"
DYNAMIC = [
    P(D, 0, "heading", "What is the page heading?", "text", "string", _text("#content h3")),
    P(D, 0, "n_delete", "How many 'Delete' buttons are shown?", "count", "int", _count(_DEL)),
    P(D, 0, "add_onclick", "What JavaScript function does the 'Add Element' button call (onclick)?", "attribute",
      "string", _attr("button:text-is('Add Element')", "onclick")),
    P(D, 0, "add_btn", "Is there an 'Add Element' button?", "affordance", "bool", _visible("button:text-is('Add Element')")),
    P(D, 0, "footer", "Who is credited in the page footer ('Powered by ...')?", "text", "string",
      lambda p: _norm(p.locator("#page-footer a").first.text_content())),
    P(D, 1, "n_delete", "How many 'Delete' buttons are shown?", "count", "int", _count(_DEL)),
    P(D, 1, "added", "What element appeared after the last action (its button label)?", "change", "string",
      _last_text(_DEL)),
    P(D, 2, "n_delete", "How many 'Delete' buttons are shown?", "count", "int", _count(_DEL)),
    P(D, 2, "del_onclick", "What JavaScript function does a 'Delete' button call (onclick)?", "attribute", "string",
      _attr(_DEL, "onclick")),
    P(D, 3, "n_delete", "How many 'Delete' buttons are shown?", "change", "int", _count(_DEL)),
    P(D, 3, "del_class", "What CSS class do the 'Delete' buttons have?", "attribute", "string", _attr(_DEL, "class")),
    P(D, 4, "n_delete", "How many 'Delete' buttons are shown?", "change", "int", _count(_DEL)),
    P(D, 4, "relation", "Which button is placed directly above the 'Delete' buttons?", "relation", "string",
      lambda p: _norm(p.locator("#content .example > button").first.text_content())),
    P(D, 5, "heading", "What is the page heading?", "change", "string", _text("#content h3")),
    P(D, 5, "subheading", "What is the example's subheading?", "text", "string", _text("#content h4")),
    P(D, 5, "start_btn", "Is a 'Start' button available?", "affordance", "bool", _visible("#start button")),
    P(D, 5, "finish_present", "Is a 'Hello World!' result shown yet?", "state", "bool",
      lambda p: "true" if p.locator("#finish").count() and p.locator("#finish").is_visible() else "false"),
    P(D, 6, "finish_text", "What result text appeared after clicking Start?", "feedback", "string",
      _text("#finish")),
    P(D, 6, "start_visible", "Is the 'Start' button still visible?", "change", "bool", _visible("#start button")),
    P(D, 6, "loading", "Is a loading indicator still visible?", "state", "bool", _visible("#loading")),
    P(D, 6, "subheading", "What is the example's subheading?", "text", "string", _text("#content h4")),
]

PROBES: dict[str, list[Probe]] = {
    "todomvc": TODOMVC,
    "bookstore": BOOKSTORE,
    "quotes_login": QUOTES,
    "hackernews": HN,
    "wikipedia": WIKI,
    "internet_widgets": WIDGETS,
    "internet_dynamic": DYNAMIC,
}
