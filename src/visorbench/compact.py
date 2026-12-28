"""Compact encoding of Playwright ARIA snapshots (lossless for names/text/URLs).

  - link "Home":            ->   a Home
    - /url: /index.html     ->    @/index.html

Short role names, no quotes/colons, 1 space per nesting level. urls="full" keeps every URL,
"short" makes same-host URLs relative, "drop" removes URLs (agent fetches them on demand).
"""
import re
from urllib.parse import urlsplit

ROLE = {"link": "a", "text": "", "listitem": "li", "paragraph": "p", "cell": "td", "button": "btn",
        "img": "img", "code": "code", "heading": "h", "generic": "g", "row": "tr", "list": "ul",
        "navigation": "nav", "textbox": "input", "checkbox": "cb", "rowgroup": "tbody",
        "columnheader": "th", "table": "table", "banner": "header", "contentinfo": "footer",
        "main": "main", "combobox": "select", "option": "opt", "searchbox": "search",
        "separator": "hr", "strong": "b", "emphasis": "i", "article": "art", "region": "sec",
        "tab": "tab", "tablist": "tabs", "tabpanel": "panel", "dialog": "dlg", "group": "grp",
        "menuitem": "mi", "menu": "menu", "form": "form", "blockquote": "quote", "term": "dt",
        "definition": "dd", "figure": "fig", "radio": "rb", "switch": "sw", "status": "status"}
# Legend shown to LLM readers (score.DELTA_PREAMBLE); derived from ROLE so it cannot drift.
ROLE_LEGEND = ", ".join(f"{v}={k}" for k, v in ROLE.items() if v and v != k) + (
    "; other roles keep their ARIA name; a line with no role is plain text")

LINE = re.compile(r'^(\s*)- (/?[\w-]+)(?: "((?:[^"\\]|\\.)*)")?(.*?)(:?)$')

def short_url(u, host):
    try:
        p = urlsplit(u)
    except ValueError:
        return u
    if p.netloc and p.netloc == host:
        u = p.path + (("?" + p.query) if p.query else "")
    return u

def compact(text, page_host, urls="short"):
    out = []
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            out.append(line.strip()); continue
        ind, role, name, rest, _ = m.groups()
        depth = " " * (len(ind) // 2)
        if role == "/url":
            if urls == "drop":
                continue
            val = rest.strip().lstrip(":").strip()
            out.append(f"{depth}@{short_url(val, page_host) if urls == 'short' else val}")
            continue
        r = ROLE.get(role, role)
        rest = rest.strip().lstrip(":").strip()
        rest = re.sub(r"\[ref=\w+\]\s*", "", rest)
        parts = [p for p in (r, name, rest) if p]
        out.append(depth + " ".join(parts))
    return "\n".join(out)
