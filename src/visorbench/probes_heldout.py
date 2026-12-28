"""Probes for the held-out traces (tasks_heldout.py).

Same contract as probes_a / probes_b: every `truth` reads the LIVE DOM (locators /
page.evaluate) and never mutates the page; step 0 = after the initial load, step i = after the
i-th scripted action. "change" probes check that the expected transition really happened and
raise otherwise, so a probe whose premise failed is dropped at capture.

The questions were written from the task scripts and the pages themselves, without reference to
any particular observation view.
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


def _count(sel: str):
    def f(p: Page) -> str:
        return str(p.locator(sel).count())
    return f


def _count_visible(sel: str):
    def f(p: Page) -> str:
        loc = p.locator(sel)
        return str(sum(1 for i in range(loc.count()) if loc.nth(i).is_visible()))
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


def _value(sel: str, nth: int = 0, empty: str = "(empty)"):
    def f(p: Page) -> str:
        return p.locator(sel).nth(nth).input_value() or empty
    return f


def _js(expr: str):
    def f(p: Page) -> str:
        out = p.evaluate(expr)
        if out is None or out == "":
            raise ValueError("no value")
        return _norm(str(out))
    return f


def _first_int(s: str) -> str:
    m = re.search(r"-?\d[\d,]*", s)
    if not m:
        raise ValueError(f"no int in {s!r}")
    return m.group(0).replace(",", "")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _url_has(part: str, answer: str):
    def f(p: Page) -> str:
        _require(part in p.url, f"url {p.url} lacks {part}")
        return answer
    return f


def P(task: str, step: int, name: str, question: str, kind: str, answer_type: str, truth,
      choices=None) -> Probe:
    return Probe(f"{task}.s{step}.{name}", step, question, kind, answer_type, truth, choices)


# --------------------------------------------------------------------------- eviltester form

def _selected_option(sel: str):
    def f(p: Page) -> str:
        return _norm(p.locator(sel).evaluate("s => s.options[s.selectedIndex].textContent"))
    return f


def _checked_label(kind: str):
    """Text label following the checked radio (radio 1/2/3) in the form table."""
    def f(p: Page) -> str:
        return p.evaluate(f"""() => {{
            const r = document.querySelector('form input[type={kind}]:checked');
            let n = r.nextSibling;
            while (n && !n.textContent.trim()) n = n.nextSibling;
            return n.textContent.trim();
        }}""")
    return f


def _submitted(name: str):
    """Values listed under the <strong>name</strong> heading of the submitted-values section."""
    def f(p: Page) -> list[str]:
        return p.evaluate("""(name) => {
            const s = [...document.querySelectorAll('strong')].find(x => x.textContent.trim() === name);
            if (!s) return null;
            let n = s.closest('p').nextElementSibling;
            while (n && n.tagName !== 'UL') n = n.nextElementSibling;
            return n ? [...n.querySelectorAll('li')].map(li => li.textContent.trim()) : null;
        }""", name)
    return f


def _submitted_first(name: str):
    def f(p: Page) -> str:
        v = _submitted(name)(p)
        _require(bool(v), f"no submitted values for {name}")
        return v[0]
    return f


def _submitted_count(name: str):
    def f(p: Page) -> str:
        v = _submitted(name)(p)
        _require(v is not None, f"no submitted values for {name}")
        return str(len(v))
    return f


def _cb_label_newly_checked(p: Page) -> str:
    _require(p.locator("input[value=cb1]").is_checked(), "cb1 not checked")
    _require(p.locator("input[value=cb1]").get_attribute("checked") is None, "cb1 checked by default")
    return "Checkbox 1"


def _radio_before(p: Page) -> str:
    _require(p.locator("input[value=rd3]").is_checked(), "rd3 not checked")
    default = p.locator("input[type=radio][checked]")
    _require(default.count() == 1, "no default radio")
    v = default.get_attribute("value")
    _require(v != "rd3", "rd3 was the default")
    return {"rd1": "radio 1", "rd2": "radio 2"}[v]


E = "ho_eviltester_form"
_FORM = "form"
HO_EVILTESTER = [
    P(E, 0, "heading", "What is the main heading of the page?", "text", "string", _text("main h1")),
    P(E, 0, "dropdown_default", "Which entry is selected in the single-choice drop-down?", "state",
      "string", _selected_option("select[name=dropdown]")),
    P(E, 0, "checked_count", "How many of the form's checkboxes are ticked?", "count", "int",
      _count("form input[type=checkbox]:checked")),
    P(E, 0, "radio_default", "Which radio item is selected?", "state", "choice",
      _checked_label("radio"), ["radio 1", "radio 2", "radio 3"]),
    P(E, 0, "instructions_href", "What URL path does the link to this form's instructions point to?",
      "attribute", "string", _attr("a[href*='html-form-instructions']", "href")),
    P(E, 0, "multi_count", "How many options does the multiple-selection list offer?", "count", "int",
      _count("select[name='multipleselect[]'] option")),
    P(E, 1, "username", "What is currently typed in the username field?", "state", "string",
      _value("input[name=username]")),
    P(E, 2, "password", "What is currently in the password field?", "state", "string",
      _value("input[name=password]")),
    P(E, 3, "comment", "What text does the comment area contain now?", "state", "string",
      _value("textarea[name=comments]")),
    P(E, 3, "above_filename", "Which field label is in the form row directly above the 'Filename:' row?",
      "relation", "string",
      _js("() => { const rows = [...document.querySelectorAll('form tr')];"
          " const i = rows.findIndex(r => r.textContent.includes('Filename:'));"
          " return rows[i - 1].querySelector('td').childNodes[0].textContent.trim() }")),
    P(E, 4, "cb_ticked", "Which checkbox did the last action tick?", "change", "choice",
      _cb_label_newly_checked, ["Checkbox 1", "Checkbox 2", "Checkbox 3"]),
    P(E, 4, "checked_count", "How many of the form's checkboxes are ticked now?", "count", "int",
      _count("form input[type=checkbox]:checked")),
    P(E, 5, "radio_now", "Which radio item is selected now?", "state", "choice",
      _checked_label("radio"), ["radio 1", "radio 2", "radio 3"]),
    P(E, 5, "radio_before", "Which radio item was selected before the last action?", "change", "choice",
      _radio_before, ["radio 1", "radio 2", "radio 3"]),
    P(E, 5, "cancel", "Does the form offer a button that resets it (cancel)?", "affordance", "bool",
      _visible("input[type=reset]")),
    P(E, 6, "dropdown", "Which entry is selected in the single-choice drop-down now?", "state", "string",
      _selected_option("select[name=dropdown]")),
    P(E, 7, "feedback", "What sentence confirms that the form was sent?", "feedback", "string",
      _js("() => [...document.querySelectorAll('main p')].map(x => x.textContent.trim())"
          ".find(t => t.startsWith('You submitted the form')) || null")),
    P(E, 7, "radioval", "Which value was submitted for radioval?", "relation", "string",
      _submitted_first("radioval")),
    P(E, 7, "cb_count", "How many values were submitted for checkboxes?", "count", "int",
      _submitted_count("checkboxes")),
]

# --------------------------------------------------------------------------- webscraper shop

_WS_CARD = ".thumbnail"


def _ws_heading(p: Page) -> str:
    h = p.locator("main h1, main h2").filter(has_not_text="Test Sites")
    return _norm(h.first.text_content())


def _ws_active_swatch(p: Page) -> str:
    return _norm(p.locator(".swatches button.active").first.text_content())


def _ws_stars(sel: str):
    def f(p: Page) -> str:
        return str(p.locator(sel).locator(".ws-icon-star").count())
    return f


def _ws_price_change(p: Page) -> str:
    _require(_ws_active_swatch(p) == "256", "256 not active")
    return _norm(p.locator(".caption .price").first.text_content())


W = "ho_webscraper_shop"
HO_WEBSCRAPER = [
    P(W, 0, "subheading", "What is the second-level heading above the welcome text?", "text", "string",
      _text("main h2")),
    P(W, 0, "n_items", "How many products are shown in the top-items list?", "count", "int",
      _count(_WS_CARD)),
    P(W, 0, "first_full_title", "What is the full (untruncated) name of the first product shown?",
      "attribute", "string", _attr(f"{_WS_CARD} a.title", "title")),
    P(W, 0, "address", "What postal address is given in the page footer?", "offscreen", "string",
      _js("() => [...document.querySelectorAll('footer li')].map(x => x.innerText.trim())"
          ".find(t => t.includes('Latvia')) || null")),
    P(W, 0, "n_categories", "How many top-level product categories does the side menu list?", "count",
      "int", _count("#side-menu a.category-link")),
    P(W, 1, "heading", "Which category page is open now (its heading)?", "change", "string", _ws_heading),
    P(W, 1, "subcats", "How many subcategories does the side menu show under Computers?", "count", "int",
      _count("#side-menu a.subcategory-link")),
    P(W, 2, "items", "How many items does the laptop listing report in total?", "count", "int",
      _js("() => [...document.querySelectorAll('main p')].map(x => x.textContent.trim())"
          ".find(t => /^\\d+ items$/.test(t)).split(' ')[0]")),
    P(W, 2, "second_name", "What is the name of the 2nd laptop on this page?", "relation", "string",
      _attr(f"{_WS_CARD} a.title", "title", 1)),
    P(W, 2, "last_page", "What is the highest page number offered in the pagination?", "offscreen", "int",
      _js("() => Math.max(...[...document.querySelectorAll('.pagination a')]"
          ".map(a => parseInt(a.textContent)).filter(n => !isNaN(n)))")),
    P(W, 3, "page", "Which page of the laptop listing is shown?", "change", "int",
      _text(".pagination .active")),
    P(W, 3, "third_price", "What is the price of the 3rd laptop on this page?", "relation", "string",
      _text(f"{_WS_CARD} .price", 2)),
    P(W, 3, "has_prev", "Is there a link to the previous page?", "affordance", "bool",
      _visible(".pagination a[rel=prev], .pagination a[aria-label*=Previous]")),
    P(W, 4, "title", "What is the name of the product being viewed?", "change", "string",
      _text(".caption .title")),
    P(W, 4, "active_hdd", "Which HDD option is currently selected?", "state", "string", _ws_active_swatch),
    P(W, 4, "disabled_hdd", "Which HDD option cannot be chosen?", "affordance", "string",
      _text(".swatches button[disabled]")),
    P(W, 4, "stars", "How many rating stars does this product show?", "attribute", "int",
      _ws_stars(".ratings")),
    P(W, 5, "price", "What price is shown after the last action?", "change", "string", _ws_price_change),
    P(W, 7, "heading", "What is the heading of the listing shown now?", "change", "string",
      _js("() => [...document.querySelectorAll('main h1')].map(h => h.textContent.trim())"
          ".filter(t => t !== 'Test Sites').pop()")),
    P(W, 7, "cheapest_name", "Which phone on this page has the lowest price?", "relation", "string",
      _js("() => { const c = [...document.querySelectorAll('.thumbnail')].map(t => "
          "[parseFloat(t.querySelector('.price').textContent.replace(/[^0-9.]/g, '')), "
          "t.querySelector('a.title').getAttribute('title')]); c.sort((a, b) => a[0] - b[0]);"
          " return c[0][1] }")),
]

# --------------------------------------------------------------------------- scrapethissite

def _sts_items(p: Page) -> str:
    return _first_int(_norm(p.locator("h1 small").text_content()))


def _sts_current_page(p: Page) -> str:
    a = p.locator(".pagination a:has(strong)")
    return _first_int(_norm(a.first.text_content()))


def _sts_best_picture(p: Page) -> str:
    rows = p.locator("tr.film").filter(has=p.locator("td.film-best-picture i"))
    _require(rows.count() == 1, f"{rows.count()} best-picture rows")
    return _norm(rows.first.locator("td.film-title").text_content())


S = "ho_scrapethis"
HO_SCRAPETHIS = [
    P(S, 0, "heading", "What is the main heading of the page?", "text", "string", _text("h1")),
    P(S, 0, "n_pages", "How many practice pages are listed?", "count", "int", _count("h3.page-title")),
    P(S, 0, "frames_href", "What URL path does the 'Turtles All the Way Down' page link point to?",
      "attribute", "string", _attr("h3.page-title a:has-text('Turtles')", "href")),
    P(S, 0, "last_title", "What is the title of the last practice page listed?", "relation", "string",
      _js("() => [...document.querySelectorAll('h3.page-title')].pop().textContent.trim()")),
    P(S, 1, "first_team", "Which team is in the first row of the table?", "text", "string",
      _text("tr.team td.name")),
    P(S, 1, "items", "How many items does the heading say are shown?", "count", "int", _sts_items),
    P(S, 1, "bruins_wins", "How many wins did the Boston Bruins have in 1990?", "relation", "int",
      _js("() => [...document.querySelectorAll('tr.team')].find(r => r.querySelector('.name')"
          ".textContent.trim() === 'Boston Bruins' && r.querySelector('.year').textContent.trim()"
          " === '1990').querySelector('.wins').textContent.trim()")),
    P(S, 1, "per_page", "How many rows per page are selected in the per-page control?", "offscreen",
      "int", _selected_option("#per_page")),
    P(S, 2, "query", "What text is in the team search box?", "state", "string", _value("#q")),
    P(S, 3, "n_pages", "How many numbered result pages does the pagination offer?", "offscreen", "int",
      _js("() => [...document.querySelectorAll('.pagination a')].filter(a => /^\\d+$/.test("
          "a.textContent.trim())).length")),
    P(S, 3, "all_new", "Does every team name in the results contain 'New'?", "relation", "bool",
      _js("() => String([...document.querySelectorAll('tr.team .name')].every(t => "
          "t.textContent.includes('New')))")),
    P(S, 3, "url_query", "What query string parameter value was searched for (q=...)?", "change",
      "string", lambda p: re.search(r"[?&]q=([^&]*)", p.url).group(1)),
    P(S, 4, "page", "Which page of the results is shown?", "change", "int", _sts_current_page),
    P(S, 4, "first_team_year", "In which year is the first row of this page?", "relation", "int",
      _text("tr.team td.year")),
    P(S, 6, "heading", "What is the main heading of the page now (without the item count)?", "change",
      "string", _js("() => document.querySelector('h1').childNodes[0].textContent.trim()")),
    P(S, 6, "n_years", "How many year links can be chosen?", "count", "int", _count("a.year-link")),
    P(S, 7, "n_films", "How many films are listed now?", "count", "int", _count("tr.film")),
    P(S, 7, "best_picture", "Which film in the list won Best Picture?", "attribute", "string",
      _sts_best_picture),
    P(S, 7, "most_nominations", "Which listed film has the most nominations?", "relation", "string",
      _js("() => { const r = [...document.querySelectorAll('tr.film')].map(t => "
          "[parseInt(t.querySelector('.film-nominations').textContent), "
          "t.querySelector('.film-title').textContent.trim()]); r.sort((a, b) => b[0] - a[0]);"
          " return r[0][0] > r[1][0] ? r[0][1] : null }")),
]

# --------------------------------------------------------------------------- demoblaze

D = "ho_demoblaze"
_DB_TITLES = "#tbodyid .card-title"


def _db_cheapest(p: Page) -> str:
    return p.evaluate("""() => { const c = [...document.querySelectorAll('#tbodyid .card')].map(t =>
        [parseInt(t.querySelector('h5').textContent.replace(/[^0-9]/g, '')),
         t.querySelector('.card-title').textContent.trim()]);
        c.sort((a, b) => a[0] - b[0]); return c[0][0] < c[1][0] ? c[0][1] : null }""")


HO_DEMOBLAZE = [
    P(D, 0, "n_products", "How many products are listed on the page?", "count", "int", _count(_DB_TITLES)),
    P(D, 0, "first_price", "What is the price of the first product listed?", "text", "string",
      _text("#tbodyid .card h5")),
    P(D, 0, "third_name", "What is the name of the 3rd product listed?", "relation", "string",
      _text(_DB_TITLES, 2)),
    P(D, 0, "email", "What email address does the 'Get in Touch' section give?", "offscreen", "string",
      _js("() => [...document.querySelectorAll('p')].map(x => x.textContent.trim())"
          ".find(t => t.startsWith('Email:')).replace('Email:', '').trim()")),
    P(D, 0, "first_href", "What URL does the first product's link point to?", "attribute", "string",
      _attr(f"{_DB_TITLES} a", "href")),
    P(D, 1, "n_products", "How many products are listed now?", "count", "int", _count(_DB_TITLES)),
    P(D, 1, "cheapest", "Which listed product is the cheapest?", "relation", "string", _db_cheapest),
    P(D, 2, "price", "What price is shown for this product (as written)?", "text", "string",
      _text("h3.price-container")),
    P(D, 2, "title", "Which product's page is open?", "change", "string", _text("h2.name")),
    P(D, 2, "can_add", "Is there an 'Add to cart' control on this page?", "affordance", "bool",
      _visible("a:has-text('Add to cart')")),
    P(D, 4, "cart_items", "How many products are in the cart?", "count", "int", _count("#tbodyid tr")),
    P(D, 4, "total", "What total does the cart show?", "text", "int", _text("#totalp")),
    P(D, 4, "row_product", "Which product is in the first cart row?", "relation", "string",
      _text("#tbodyid tr td", 1)),
    P(D, 5, "dialog", "What is the title of the dialog that is open?", "change", "string",
      _text("#orderModal .modal-title")),
    P(D, 5, "n_fields", "How many text fields does the order dialog contain?", "count", "int",
      _count("#orderModal input")),
    P(D, 6, "name_value", "What is entered in the Name field?", "state", "string", _value("#name")),
    P(D, 7, "card_value", "What is entered in the credit card field?", "state", "string", _value("#card")),
    P(D, 7, "country_value", "What is entered in the Country field?", "state", "string", _value("#country")),
    P(D, 8, "feedback", "What message heading appears after the purchase?", "feedback", "string",
      _text(".sweet-alert h2")),
    P(D, 8, "amount", "What amount (USD) does the purchase confirmation state?", "feedback", "int",
      _js("() => document.querySelector('.sweet-alert p').textContent.match(/Amount:\\s*(\\d+)/)[1]")),
]

# --------------------------------------------------------------------------- practice table

T = "ho_practice_table"
_PT_ROWS = "#courses_table tbody tr"


def _pt_lang(p: Page) -> str:
    return p.locator("input[name=lang]:checked").get_attribute("value")


def _pt_names_visible(p: Page) -> list[str]:
    rows = p.locator(_PT_ROWS)
    return [_norm(rows.nth(i).locator("td[data-col=course]").text_content())
            for i in range(rows.count()) if rows.nth(i).is_visible()]


def _pt_first_visible(p: Page) -> str:
    names = _pt_names_visible(p)
    _require(bool(names), "no visible rows")
    return names[0]


def _pt_dropdown_label(p: Page) -> str:
    return _norm(p.locator("#enrollDropdown .dropdown-label").text_content())


HO_PRACTICE = [
    P(T, 0, "lang", "Which language filter is selected?", "state", "choice", _pt_lang,
      ["Any", "Java", "Python"]),
    P(T, 0, "rows", "How many courses are listed in the table?", "count", "int", _count_visible(_PT_ROWS)),
    P(T, 0, "reset_visible", "Is a 'Reset' button for the filters shown?", "affordance", "bool",
      _visible("#resetFilters")),
    P(T, 0, "top_enroll", "Which course has the most enrollments?", "relation", "string",
      _js("() => { const r = [...document.querySelectorAll('#courses_table tbody tr')].map(t => "
          "[parseInt(t.querySelector('[data-col=enrollments]').textContent), "
          "t.querySelector('[data-col=course]').textContent.trim()]); r.sort((a, b) => b[0] - a[0]);"
          " return r[0][1] }")),
    P(T, 0, "view_href", "What URL does the 'View' link of the course 'Selenium Grid' point to?",
      "attribute", "string",
      _js("() => [...document.querySelectorAll('#courses_table tbody tr')].find(t => "
          "t.querySelector('[data-col=course]').textContent.trim() === 'Selenium Grid')"
          ".querySelector('a').href")),
    P(T, 0, "test_cases", "How many numbered test cases are described below the table?", "offscreen",
      "int", _js("() => [...document.querySelectorAll('h5')].filter(h => "
                 "/^Test case \\d+/.test(h.textContent.trim())).length")),
    P(T, 1, "rows", "How many courses are listed now?", "count", "int", _count_visible(_PT_ROWS)),
    P(T, 1, "lang_change", "Which language filter did the last action select?", "change", "choice",
      _pt_lang, ["Any", "Java", "Python"]),
    P(T, 2, "beginner", "Is the 'Beginner' level checkbox ticked?", "state", "bool",
      _checked("input[name=level][value=Beginner]")),
    P(T, 2, "first_course", "What is the first course listed now?", "relation", "string", _pt_first_visible),
    P(T, 3, "sort", "Which column is the table sorted by?", "state", "choice",
      _selected_option("#sortBy"), ["ID", "Course Name", "Language", "Level", "Enrollments"]),
    P(T, 3, "first_course", "What is the first course listed after sorting?", "change", "string",
      _pt_first_visible),
    P(T, 4, "n_options", "How many options does the open minimum-enrollments list offer?", "count", "int",
      _count("#enrollDropdown li[role=option]")),
    P(T, 5, "min_label", "Which minimum-enrollment value is selected now?", "state", "string",
      _pt_dropdown_label),
    P(T, 5, "rows", "How many courses are listed now?", "count", "int", _count_visible(_PT_ROWS)),
    P(T, 6, "no_data", "What message does the table area show now?", "feedback", "string",
      lambda p: (_require(p.locator("#noData").is_visible(), "noData hidden"),
                 _norm(p.locator("#noData").text_content()))[1]),
    P(T, 6, "rows", "How many courses are listed now?", "count", "int", _count_visible(_PT_ROWS)),
    P(T, 7, "lang", "Which language filter is selected after the last action?", "change", "choice",
      _pt_lang, ["Any", "Java", "Python"]),
    P(T, 7, "min_label", "Which minimum-enrollment value is selected now?", "state", "string",
      _pt_dropdown_label),
    P(T, 7, "rows", "How many courses are listed now?", "count", "int", _count_visible(_PT_ROWS)),
]

# --------------------------------------------------------------------------- todomvc (vue)

V = "ho_todomvc_vue"
_TV = ".todo-list li"


def _tv_texts(p: Page) -> list[str]:
    return [_norm(t) for t in p.locator(f"{_TV} label").all_text_contents()]


def _tv_left(p: Page) -> str:
    return _first_int(_norm(p.locator(".todo-count").text_content()))


def _tv_checked(text: str):
    def f(p: Page) -> str:
        li = p.locator(_TV).filter(has=p.locator("label", has_text=text))
        return "true" if li.locator(".toggle").first.is_checked() else "false"
    return f


def _tv_filter(p: Page) -> str:
    return _norm(p.locator(".filters a.selected").text_content())


def _tv_removed(text: str):
    def f(p: Page) -> str:
        _require(text not in _tv_texts(p), f"{text} still listed")
        return text
    return f


_TV_FILTERS = ["All", "Active", "Completed"]
HO_TODOMVC_VUE = [
    P(V, 0, "heading", "What is the main heading of the app?", "text", "string", _text(".header h1, h1")),
    P(V, 0, "count", "How many todos are listed?", "count", "int", _count(_TV)),
    P(V, 0, "placeholder", "What placeholder does the new-todo input show?", "attribute", "string",
      _attr(".new-todo", "placeholder")),
    P(V, 0, "source_href", "What URL does the 'Source' link in the side panel point to?", "attribute",
      "string", _attr("aside a:has-text('Source'), a:has-text('Source')", "href")),
    P(V, 1, "added", "Which todo did the last action add?", "change", "string",
      lambda p: _tv_texts(p)[-1]),
    P(V, 1, "left", "How many items are left according to the counter?", "count", "int", _tv_left),
    P(V, 2, "first", "What is the text of the first todo?", "relation", "string", _text(f"{_TV} label")),
    P(V, 3, "count", "How many todos are listed?", "count", "int", _count(_TV)),
    P(V, 3, "input_empty", "Is the new-todo input empty?", "state", "bool",
      lambda p: "true" if p.locator(".new-todo").input_value() == "" else "false"),
    P(V, 4, "mom_done", "Is 'call mom' marked as completed?", "state", "bool", _tv_checked("call mom")),
    P(V, 4, "rent_done", "Is 'pay rent' marked as completed?", "state", "bool", _tv_checked("pay rent")),
    P(V, 4, "left", "How many items are left according to the counter?", "count", "int", _tv_left),
    P(V, 4, "clear_btn", "Is a 'Clear completed' button available?", "affordance", "bool",
      _visible(".clear-completed")),
    P(V, 5, "filter", "Which filter is selected?", "state", "choice", _tv_filter, _TV_FILTERS),
    P(V, 5, "shown", "Which todo is shown in the list?", "text", "string", _text(f"{_TV} label")),
    P(V, 6, "count", "How many todos are shown?", "count", "int", _count(_TV)),
    P(V, 7, "removed", "Which todo did the last action remove?", "change", "string",
      _tv_removed("call mom")),
    P(V, 7, "count", "How many todos are listed?", "count", "int", _count(_TV)),
    P(V, 8, "all_done", "Are all remaining todos marked completed?", "state", "bool",
      lambda p: "true" if p.locator(f"{_TV}.completed").count() == p.locator(_TV).count() > 0
      else "false"),
    P(V, 8, "left", "How many items are left according to the counter?", "count", "int", _tv_left),
]

# --------------------------------------------------------------------------- bootstrap docs

B = "ho_bootstrap_docs"


def _bs_open_items(acc: str):
    def f(p: Page) -> list[str]:
        return [_norm(b.text_content()) for b in
                p.locator(f"#{acc} .accordion-button[aria-expanded=true]").all()]
    return f


def _bs_open_one(acc: str):
    def f(p: Page) -> str:
        v = _bs_open_items(acc)(p)
        _require(len(v) == 1, f"{len(v)} open items in {acc}")
        return v[0]
    return f


def _bs_shown(sel: str):
    def f(p: Page) -> str:
        return "true" if p.locator(sel).evaluate("e => e.classList.contains('show')") else "false"
    return f


_BS_ITEMS = ["Accordion Item #1", "Accordion Item #2", "Accordion Item #3"]
HO_BOOTSTRAP = [
    P(B, 0, "heading", "What is the main heading of the page?", "text", "string", _text("main h1")),
    P(B, 0, "basic_open", "Which item of the first example accordion is open?", "state", "choice",
      _bs_open_one("accordionExample"), _BS_ITEMS),
    P(B, 0, "flush_open", "How many items of the flush accordion example are open?", "state", "int",
      lambda p: str(len(_bs_open_items("accordionFlushExample")(p)))),
    P(B, 0, "n_accordion_buttons", "How many accordion item headers are there in the live examples?",
      "count", "int", _count(".bd-example .accordion-button")),
    P(B, 0, "version", "Which Bootstrap version do these docs show (per the version switcher)?",
      "text", "string",
      _js("() => { const b = [...document.querySelectorAll('button')].find(x => /switch to other "
          "versions/.test(x.getAttribute('aria-label') || x.textContent));"
          " return (b.getAttribute('aria-label') || b.textContent).match(/v\\d+\\.\\d+/)[0] }")),
    P(B, 0, "first_body_strong", "What bold sentence starts the body of the open item in the first example?",
      "text", "string", _text("#accordionExample .accordion-collapse.show strong")),
    P(B, 0, "toc_first", "What is the first entry of the 'On this page' table of contents?", "relation",
      "string", _text(".bd-toc nav a")),
    P(B, 0, "github_href", "Which URL does the 'View on GitHub' link for this page point to?",
      "attribute", "string", _attr("a[href*='github.com/twbs/bootstrap/blob']", "href")),
    P(B, 0, "sidebar_next", "Which component page comes right after 'Accordion' in the sidebar?",
      "relation", "string",
      _js("() => { const a = [...document.querySelectorAll('.bd-sidebar a')];"
          " const i = a.findIndex(x => x.textContent.trim() === 'Accordion');"
          " return a[i + 1].textContent.trim() }")),
    P(B, 0, "footer_license", "Under which license is the code released, per the footer?", "offscreen",
      "string", _js("() => { const a = [...document.querySelectorAll('footer a')].find(x => "
                    "/license/i.test(x.getAttribute('href') || '')); return a && a.textContent.trim() }")),
    P(B, 1, "basic_open", "Which item of the first example accordion is open now?", "change", "choice",
      _bs_open_one("accordionExample"), _BS_ITEMS),
    P(B, 2, "flush_open", "Which item of the flush accordion example is open now?", "change", "choice",
      _bs_open_one("accordionFlushExample"), _BS_ITEMS),
    P(B, 3, "stay_open_count", "How many items of the always-open example are open now?", "state", "int",
      lambda p: str(len(_bs_open_items("accordionPanelsStayOpenExample")(p)))),
    P(B, 4, "heading", "What is the main heading of the page now?", "change", "string", _text("main h1")),
    P(B, 5, "second_shown", "Is the second multi-collapse panel shown?", "state", "bool",
      _bs_shown("#multiCollapseExample2")),
    P(B, 5, "first_shown", "Is the first multi-collapse panel shown?", "state", "bool",
      _bs_shown("#multiCollapseExample1")),
    P(B, 6, "parent_text", "What sentence starts the parent panel that was just opened?", "change",
      "string", _text("#collapseNestedParent p")),
    P(B, 7, "nested_text", "What text does the nested panel show?", "change", "string",
      _text("#collapseNestedChild .card-body")),
]

# --------------------------------------------------------------------------- python docs

Y = "ho_python_docs"


def _py_h1(p: Page) -> str:
    return _norm(p.locator("h1").first.text_content()).rstrip("¶").strip()


HO_PYTHON = [
    P(Y, 0, "heading", "What is the main heading of the page?", "text", "string", _py_h1),
    P(Y, 0, "n_chapters", "How many numbered chapters does the tutorial's table of contents list?",
      "count", "int", _count("main .toctree-wrapper > ul > li.toctree-l1, .toctree-wrapper > ul > li")),
    P(Y, 0, "chapter_after_ds", "Which chapter comes right after '5. Data Structures'?", "relation",
      "string", _js("() => { const a = [...document.querySelectorAll('.toctree-wrapper li.toctree-l1 > a')];"
                    " const i = a.findIndex(x => x.textContent.trim() === '5. Data Structures');"
                    " return a[i + 1].textContent.trim() }")),
    P(Y, 0, "next_href", "Which page does the 'next' link in the top navigation bar point to?",
      "attribute", "string", _attr(".related a[accesskey=N], .related a:text-is('next')", "href")),
    P(Y, 0, "version", "Which Python version is selected in the version switcher?", "state", "string",
      _js("() => { const s = [...document.querySelectorAll('select')].find(x => "
          "[...x.options].some(o => /^3\\.\\d+/.test(o.textContent.trim())));"
          " return s.options[s.selectedIndex].textContent.trim() }")),
    P(Y, 0, "theme", "Which colour theme is selected?", "state", "string",
      _js("() => { const s = document.querySelector('.theme-selector select, select#theme-select') ||"
          " [...document.querySelectorAll('select')].find(x => [...x.options].some(o => "
          "o.textContent.trim() === 'Dark')); return s.options[s.selectedIndex].textContent.trim() }")),
    P(Y, 0, "last_chapter", "What is the last chapter listed in the table of contents?", "offscreen",
      "string", _js("() => [...document.querySelectorAll('.toctree-wrapper li.toctree-l1 > a')]"
                    ".pop().textContent.trim()")),
    P(Y, 0, "copyright", "Which organisation holds the copyright, per the page footer?", "offscreen",
      "string", _js("() => { const t = document.querySelector('.footer').textContent;"
                    " const m = t.match(/Python Software Foundation/); return m && m[0] }")),
    P(Y, 1, "heading", "What is the main heading of the page now?", "change", "string", _py_h1),
    P(Y, 1, "first_section", "What is the title of the first numbered section of this chapter?",
      "text", "string", _js("() => document.querySelector('section section h2').textContent"
                            ".replace('¶', '').trim()")),
    P(Y, 1, "n_list_methods", "How many list methods are documented in the 'More on Lists' section?",
      "count", "int", _count("section#more-on-lists dl.method, #more-on-lists dl.py.method")),
    P(Y, 2, "url_fragment", "Which section anchor does the page URL point to now (the part after #)?",
      "change", "string", lambda p: p.url.split("#", 1)[1]),
    P(Y, 3, "query", "What text is in the quick search box?", "state", "string",
      lambda p: p.get_by_role("searchbox", name="Quick search").first.input_value() or "(empty)"),
    P(Y, 4, "heading", "What is the main heading of the page now?", "change", "string", _py_h1),
    P(Y, 4, "first_result", "What is the first search result?", "text", "string",
      _text("#search-results ul.search li a")),
    P(Y, 5, "heading", "What is the main heading of the page now?", "change", "string", _py_h1),
    P(Y, 6, "heading", "What is the main heading of the page now?", "change", "string", _py_h1),
    P(Y, 7, "theme", "Which colour theme is selected now?", "change", "string",
      _js("() => { const s = [...document.querySelectorAll('select')].find(x => [...x.options].some("
          "o => o.textContent.trim() === 'Dark')); return s.options[s.selectedIndex].textContent.trim() }")),
]

PROBES: dict[str, list[Probe]] = {
    E: HO_EVILTESTER,
    W: HO_WEBSCRAPER,
    S: HO_SCRAPETHIS,
    D: HO_DEMOBLAZE,
    T: HO_PRACTICE,
    V: HO_TODOMVC_VUE,
    B: HO_BOOTSTRAP,
    Y: HO_PYTHON,
}
