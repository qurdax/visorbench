"""MCP server: browse with Page Change Protocol observations.

Every action tool performs the action, waits for the page to settle, moves the pointer
away and returns the next observation from `visor.Visor`. After the first keyframe, an
action result is normally a short plain-words change list plus the compact view, and a
state already sent in this session comes back as a ~13-token cached reference.

  visorbench-mcp              # stdio, headless Chromium
  visorbench-mcp --headed     # show the browser window

Requires the optional extra:  pip install "visorbench[mcp]"  (plus `playwright install chromium`).

Targets (click / type / select) need no ref IDs. Any of these forms works:

  button "Add to cart"         role + exact name (ARIA role or the compact short form, e.g. btn)
  btn Add to cart              role + name copied from the compact view (exact, then substring)
  Add to cart                  plain text: control name, label, placeholder, then visible text
  cb "Toggle Todo" in "buy milk"   restrict to the element nearest to the given text
"""
from __future__ import annotations

import argparse
import asyncio
import re
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from playwright.async_api import Browser, Locator, Page, Playwright, async_playwright

from .capture import _HIDE_OFFSCREEN_JS, _RESTORE_JS
from .compact import ROLE, compact
from .visor import PREAMBLE, Visor, VisorObservation, compact_view, state_id

SETTLE_IDLE_MS = 8000      # same as measure.settle
SETTLE_EXTRA_MS = 400
ACTION_TIMEOUT_MS = 5000
NAV_TIMEOUT_MS = 30000
MAX_CANDIDATES = 10

# --------------------------------------------------------------------------- target parsing

SHORT_ROLE = {v: k for k, v in ROLE.items() if v}          # btn -> button, cb -> checkbox, ...
ARIA_ROLES = set(ROLE) - {"text"} | {
    "alert", "alertdialog", "application", "cell", "complementary", "definition", "feed",
    "grid", "gridcell", "listbox", "log", "marquee", "math", "menubar", "menuitemcheckbox",
    "menuitemradio", "meter", "note", "progressbar", "radiogroup", "scrollbar",
    "slider", "spinbutton", "timer", "toolbar", "tooltip", "tree", "treegrid", "treeitem"}
CLICKABLE = ("button", "link", "checkbox", "radio", "switch", "tab", "menuitem",
             "menuitemcheckbox", "menuitemradio", "option", "treeitem", "combobox", "textbox",
             "searchbox")
EDITABLE = ("textbox", "searchbox", "combobox", "spinbutton")
SELECTABLE = ("combobox", "listbox")

_TARGET = re.compile(r'^\s*(?P<body>.*?)(?:\s+in\s+"(?P<scope>[^"]+)")?\s*$', re.S)
_ROLE_NAME = re.compile(r'^(?P<role>[\w-]+)(?:\s+(?:"(?P<q>.*)"|(?P<u>.+)))?$', re.S)


def _role_of(word: str) -> str | None:
    w = word.lower()
    if w in ARIA_ROLES:
        return w
    # Short compact roles; "search" alone is the compact form of searchbox.
    return SHORT_ROLE.get(w)


def parse_target(target: str) -> tuple[str | None, str | None, bool, list[str], str | None]:
    """(role, name, quoted, plain-text fallbacks, scope). role is None for plain text."""
    m = _TARGET.match(target)
    body, scope = m.group("body").strip(), m.group("scope")
    rm = _ROLE_NAME.match(body)
    if rm and _role_of(rm.group("role")):
        quoted = rm.group("q") is not None
        name = (rm.group("q") if quoted else rm.group("u") or "").strip() or None
        # If the role lookup finds nothing, try the name as text, then (unquoted) the whole body,
        # in case the first word was ordinary text that happens to be a role name.
        plain = [x for x in (name, None if quoted else body) if x]
        return _role_of(rm.group("role")), name, quoted, list(dict.fromkeys(plain)), scope
    body = body[1:-1] if len(body) > 1 and body[0] == body[-1] == '"' else body
    return None, None, False, [body] if body else [], scope


# --------------------------------------------------------------------------- browser session

class Session:
    def __init__(self, headed: bool = False, width: int = 1280, height: int = 800):
        self.headed = headed
        self.size = {"width": width, "height": height}
        self.pw: Playwright | None = None
        self.browser: Browser | None = None
        self.page: Page | None = None
        self.visor = Visor(None, cache={})       # session cache: states already sent
        self.lock = asyncio.Lock()
        self.notes: list[str] = []               # dialogs / new tabs since the last observation

    async def ensure(self) -> Page:
        if self.page is None or self.page.is_closed():
            if self.browser is None:
                self.pw = await async_playwright().start()
                self.browser = await self.pw.chromium.launch(headless=not self.headed)
            ctx = await self.browser.new_context(viewport=self.size)
            self.page = await ctx.new_page()
            self._watch(self.page)
            ctx.on("page", self._on_new_page)       # later tabs (target=_blank, window.open)
        return self.page

    def _watch(self, page: Page) -> None:
        page.on("dialog", self._on_dialog)

    def _on_new_page(self, page: Page) -> None:
        if page is self.page:
            return
        self.page = page
        self._watch(page)
        self.notes.append("note: a new tab opened; now observing it")

    async def _on_dialog(self, dialog) -> None:
        self.notes.append(f"note: {dialog.type} dialog {dialog.message!r} was accepted")
        try:
            await dialog.accept()
        except Exception:
            pass

    async def close(self) -> None:
        if self.browser is not None:
            await self.browser.close()
        if self.pw is not None:
            await self.pw.stop()

    # ---------------------------------------------------------------- observing

    async def quiet(self) -> None:
        """Let the page settle and move the pointer away, so hover-only controls do not make
        the same state look different (PCP conformance rule 7)."""
        page = self.page
        try:
            await page.mouse.move(0, 0)
        except Exception:
            pass
        try:
            await page.wait_for_load_state("networkidle", timeout=SETTLE_IDLE_MS)
        except Exception:
            pass
        await page.wait_for_timeout(SETTLE_EXTRA_MS)

    async def _aria(self) -> str:
        return await self.page.locator("body").aria_snapshot()

    async def _viewport_aria(self) -> str:
        await self.page.evaluate(_HIDE_OFFSCREEN_JS)
        try:
            return await self._aria()
        finally:
            await self.page.evaluate(_RESTORE_JS)

    async def observe(self, force_keyframe: bool = False, viewport: bool = False) -> str:
        await self.quiet()
        aria, url = await self._aria(), self.page.url
        vp = await self._viewport_aria() if viewport else None
        if force_keyframe:
            sid = state_id(compact_view(aria, url))
            self.visor.prev_id = None
            if self.visor.cache is not None:
                self.visor.cache.pop(f"{self.visor.scope}/{sid}", None)
        obs = self.visor.observe_snapshot(aria, url, vp)
        return self.render(obs)

    def render(self, obs: VisorObservation) -> str:
        notes, self.notes = self.notes, []
        head = "\n".join(notes) + "\n" if notes else ""
        return f"{head}{obs.text}\n[state {obs.state_id} · {obs.tokens} tokens]"

    # ---------------------------------------------------------------- targeting

    async def resolve(self, target: str, nth: int | None, kind: str = "click") -> Locator:
        page = await self.ensure()
        role, name, quoted, plain_texts, scope = parse_target(target)
        tiers: list[Locator] = []
        if role:
            if name is None:
                tiers.append(page.get_by_role(role))
            else:
                tiers.append(page.get_by_role(role, name=name, exact=True))
                if not quoted:
                    tiers.append(page.get_by_role(role, name=name))
        roles = {"fill": EDITABLE, "select": SELECTABLE}.get(kind, CLICKABLE)
        for plain in plain_texts:
            for exact in (True, False):
                loc = page.get_by_label(plain, exact=exact).or_(
                    page.get_by_placeholder(plain, exact=exact))
                for r in roles:
                    loc = loc.or_(page.get_by_role(r, name=plain, exact=exact))
                tiers.append(loc)
            tiers.append(page.get_by_text(plain, exact=True))
            tiers.append(page.get_by_text(plain))

        for loc in tiers:
            loc = loc.filter(visible=True)
            n = await loc.count()
            if n == 0:
                continue
            idx = list(range(n))
            if scope:
                dist = await loc.evaluate_all(_SCOPE_JS, scope)
                best = min(dist)
                if best >= 10**9:
                    continue
                idx = [i for i, d in enumerate(dist) if d == best]
            if nth is not None:
                if not 0 <= nth < len(idx):
                    raise ToolError(f"nth={nth} is out of range: {target!r} matches {len(idx)} element(s).\n"
                                    + await self._describe(loc, idx))
                return loc.nth(idx[nth])
            if len(idx) == 1:
                return loc.nth(idx[0])
            raise ToolError(
                f"{target!r} is ambiguous: {len(idx)} visible matches. Retry with nth=<index>, "
                f"a more exact target, or add  in \"<nearby text>\"  to the target.\n"
                + await self._describe(loc, idx))
        raise ToolError(
            f"No visible element matches {target!r}. Use a role and name from the page view, "
            f"e.g. button \"Add to cart\" or btn Add to cart, or plain visible text.")

    async def _describe(self, loc: Locator, idx: list[int]) -> str:
        ctx = await loc.evaluate_all(_CONTEXT_JS)
        host = re.sub(r"^\w+://", "", self.page.url).split("/")[0]
        lines = []
        for k, i in enumerate(idx[:MAX_CANDIDATES]):
            try:
                snap = (await loc.nth(i).aria_snapshot(timeout=2000)).splitlines()[0]
                desc = compact(snap, host).strip()
            except Exception:
                desc = "(element)"
            where = f'   (in "{ctx[i]}")' if ctx[i] else ""
            lines.append(f"  nth={k}: {desc}{where}")
        if len(idx) > MAX_CANDIDATES:
            lines.append(f"  ... and {len(idx) - MAX_CANDIDATES} more")
        return "Candidates:\n" + "\n".join(lines)

    # ---------------------------------------------------------------- actions

    async def act(self, fn) -> str:
        async with self.lock:
            await self.ensure()
            try:
                await fn()
            except ToolError:
                raise
            except Exception as e:
                msg = str(e).splitlines()[0] if str(e) else type(e).__name__
                raise ToolError(f"Action failed: {type(e).__name__}: {msg[:300]}") from None
            return await self.observe()


# Distance (in ancestors) from each element to the nearest node whose text contains `scope`.
_SCOPE_JS = """(els, scope) => {
  const t = scope.toLowerCase();
  return els.map(el => {
    let n = el, d = 0;
    while (n && d < 60) {
      const s = (n.innerText || n.textContent || n.getAttribute?.('aria-label') || '').toLowerCase();
      if (s.includes(t)) return d;
      n = n.parentElement; d++;
    }
    return 1e9;
  });
}"""

# Short text of the enclosing row / list item / card, to tell duplicates apart.
_CONTEXT_JS = """els => els.map(el => {
  const c = el.parentElement && el.parentElement.closest(
    'li,tr,[role=listitem],[role=row],article,[role=article],form,fieldset,section,[role=group]');
  if (!c) return '';
  const s = (c.innerText || '').replace(/\\s+/g, ' ').trim();
  return s.length > 60 ? s.slice(0, 59) + '…' : s;
})"""


# --------------------------------------------------------------------------- server

INSTRUCTIONS = PREAMBLE + """
Every action tool (navigate, click, type, select, press, back) returns the page after the
action, usually as a short change list plus the compact view, so you do not need to call
observe() after an action. Targets: role + name from the view (button "Add to cart",
btn Add to cart), or plain visible text. Use nth=<index> or  in "<nearby text>"  to pick
among duplicates. Compact roles: """ + ", ".join(f"{v}={k}" for k, v in ROLE.items() if v and v != k)

_session: Session | None = None


@asynccontextmanager
async def _lifespan(_server):
    try:
        yield {}
    finally:
        if _session is not None:
            await _session.close()


mcp = MCPServer("visor", instructions=INSTRUCTIONS, lifespan=_lifespan, log_level="WARNING")


def S() -> Session:
    global _session
    if _session is None:
        _session = Session()
    return _session


@mcp.tool(structured_output=False)
async def navigate(url: str) -> str:
    """Open a URL and return the page as a Page Change Protocol observation."""
    if not re.match(r"^[a-zA-Z][\w+.-]*:", url):
        url = "https://" + url
    s = S()

    async def go():
        await s.page.goto(url, timeout=NAV_TIMEOUT_MS)
    return await s.act(go)


@mcp.tool(structured_output=False)
async def observe() -> str:
    """Return the current page: a change list since the last observation plus the compact
    view, or '(cached)' if the page is exactly a state already shown."""
    s = S()
    async with s.lock:
        await s.ensure()
        return await s.observe()


@mcp.tool(structured_output=False)
async def snapshot(full: bool = True) -> str:
    """Return the whole current page as a keyframe (no change list). full=false sends only
    the part inside the viewport."""
    s = S()
    async with s.lock:
        await s.ensure()
        return await s.observe(force_keyframe=True, viewport=not full)


@mcp.tool(structured_output=False)
async def click(ref_or_text: str, nth: int | None = None) -> str:
    """Click an element, then return the page changes. Target: role + name such as
    button "Add to cart" (or btn Add to cart from the view), or plain visible text.
    Add  in "<nearby text>"  or nth=<index> for duplicates."""
    s = S()

    async def do():
        await (await s.resolve(ref_or_text, nth, "click")).click(timeout=ACTION_TIMEOUT_MS)
    return await s.act(do)


@mcp.tool(name="type", structured_output=False)
async def type_(target: str, text: str, submit: bool = False, nth: int | None = None) -> str:
    """Replace the text of an input (target: label, placeholder, or role + name such as
    textbox "Email"), optionally press Enter, then return the page changes."""
    s = S()

    async def do():
        loc = await s.resolve(target, nth, "fill")
        await loc.fill(text, timeout=ACTION_TIMEOUT_MS)
        if submit:
            await loc.press("Enter", timeout=ACTION_TIMEOUT_MS)
    return await s.act(do)


@mcp.tool(structured_output=False)
async def select(target: str, option: str, nth: int | None = None) -> str:
    """Choose an option (by visible label, else value) in a select / combobox, then return
    the page changes."""
    s = S()

    async def do():
        loc = await s.resolve(target, nth, "select")
        try:
            await loc.select_option(label=option, timeout=ACTION_TIMEOUT_MS)
        except Exception:
            await loc.select_option(value=option, timeout=ACTION_TIMEOUT_MS)
    return await s.act(do)


@mcp.tool(structured_output=False)
async def press(key: str) -> str:
    """Press a key on the focused element (e.g. Enter, Escape, Tab, ArrowDown, Control+A),
    then return the page changes."""
    s = S()

    async def do():
        await s.page.keyboard.press(key)
    return await s.act(do)


@mcp.tool(structured_output=False)
async def back() -> str:
    """Go back in history, then return the page changes."""
    s = S()

    async def do():
        await s.page.go_back(timeout=NAV_TIMEOUT_MS)
    return await s.act(do)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="visorbench-mcp", description=__doc__.splitlines()[0])
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--viewport", default="1280x800", help="window size WxH (default 1280x800)")
    a = ap.parse_args(argv)
    w, h = (int(x) for x in a.viewport.lower().split("x"))
    global _session
    _session = Session(headed=a.headed, width=w, height=h)
    mcp.run("stdio")


if __name__ == "__main__":
    main()
