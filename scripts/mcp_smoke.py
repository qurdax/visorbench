"""Smoke test for the Visor MCP server over stdio, using the MCP Python SDK client.

  uv run --extra mcp python scripts/mcp_smoke.py [URL]

Starts `visorbench-mcp`, opens TodoMVC (or URL, a TodoMVC-like page), adds a todo, ticks
its checkbox and prints every tool result with its token count.
"""
import asyncio
import re
import sys

from mcp import Client, StdioServerParameters

URL = sys.argv[1] if len(sys.argv) > 1 else "https://demo.playwright.dev/todomvc"

STEPS = [
    ("navigate", {"url": URL}),
    ("type", {"target": "What needs to be done?", "text": "buy milk", "submit": True}),
    ("type", {"target": 'textbox "What needs to be done?"', "text": "write spec", "submit": True}),
    ("click", {"ref_or_text": 'cb "Toggle Todo"'}),                        # ambiguous: 2 todos
    ("click", {"ref_or_text": 'cb "Toggle Todo" in "buy milk"'}),
    ("observe", {}),                                                       # unchanged: cached
    ("click", {"ref_or_text": "Active"}),
    ("back", {}),
]


async def main() -> None:
    server = StdioServerParameters(command=sys.executable, args=["-m", "visorbench.mcp_server"])
    rows = []
    async with Client(server) as client:
        tools = await client.list_tools()
        print("tools:", ", ".join(t.name for t in tools.tools), "\n")
        for name, args in STEPS:
            res = await client.call_tool(name, args)
            text = "\n".join(c.text for c in res.content if getattr(c, "text", None))
            m = re.search(r"\[state (\w+) · (\d+) tokens\]\s*$", text)
            tok = int(m.group(2)) if m else 0
            kind = "error" if res.is_error else (re.search(r"\((keyframe|changes since \w+|cached)\)", text) or [None, "?"])[1]
            print(f"===== {name}({', '.join(f'{k}={v!r}' for k, v in args.items())}) -> {kind}, {tok} tokens")
            print(text, "\n")
            rows.append((name, kind.split(" ")[0], tok))
    print("summary (tokens per call, observation text only):")
    for name, kind, tok in rows:
        print(f"  {name:9s} {kind:10s} {tok:5d}")


if __name__ == "__main__":
    asyncio.run(main())
