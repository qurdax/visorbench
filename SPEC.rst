=====================================
Page Change Protocol (PCP), v0.1
=====================================

:Status: Draft proposal. Version 0.1.
:Reference implementation: ``src/visorbench/visor.py``
:Measurements: ``README.rst`` (question answering), ``results/state_cache_sim.txt`` (state IDs)

This document separates **measured** facts, which come from the VisorBench dataset and are
reproducible with the commands given, from **proposed** design choices, which have not
been tested yet. Sections marked *Proposal* are design choices only.

.. contents::
   :local:
   :depth: 1


1. Motivation
=============

A browser agent sees the page again after every action. Most agent loops keep a full
accessibility snapshot of every step in context, so the cost of looking at the page grows
with every action. PCP defines one observation format for this. It has two parts:

* **Change events** in plain words, sent together with the current page in compact syntax.
* **Content-derived state IDs**, so that a state that was already sent can be referred to by
  its ID.

Measured on VisorBench (one 8B model, ``qwen3-vl:8b-instruct``; tokens in ``o200k_base``):

* On 8 held-out sites, under a rule registered before the first model call: change list +
  current compact page scored **87.4 %**, against **88.9 %** for the full snapshot of every
  step (McNemar p = 0.83). It used **2,318 vs 7,401 tokens per step**, about 31 %. The rule
  passed. With 135 probes, this means no difference was detected; it does not show the two
  are equal.
* On 15 development sites, "what changed?" accuracy was **93 %** with plain-words change
  events and **65 %** with line-number diffs of the same changes.
* Replaying the 180 recorded steps (``scripts/state_cache_sim.py``): **14 steps (7.8 %)**
  return to a state already seen in the same trace. Sending those 14 as cached references
  cuts total tokens by **14.5 %** against the measured format. Also picking the cheapest
  already-sent base cuts **15.7 %**. Model accuracy with cached references was **not**
  measured.


2. Related work
===============

* Playwright MCP incremental snapshots: unchanged subtrees are collapsed into
  ``[unchanged]`` references.
* Vercel agent-browser ``diff snapshot``: a Myers line diff with +/- lines. This is the kind
  of baseline that the 93 % vs 65 % result above is measured against.
* browser-use marks new elements in its page state.
* Stagehand / Browserbase caching stores act/observe/extract results under a URL + DOM hash.
  The cached items are actions and results, not shared model-facing page views.
* Cloudflare Markdown for Agents converts static pages at the edge, per URL, with ordinary
  HTTP caching.
* WebMCP lets sites expose tools. It does not define observations.
* arXiv 2603.10062 notes that there is no protocol for sharing cached artifacts across
  agents.

Several tools already send changes (Playwright MCP incremental mode, agent-browser diff,
browser-use). We propose an open, tool-neutral format for plain-words change events. To our
knowledge, this is the first controlled comparison showing that LLMs answer "what changed"
more accurately from such events than from line diffs (93 % vs 65 % on our benchmark).

To our knowledge, no existing tool assigns content-derived IDs to interactive page states
and lets agents share one computed view by reference. Related systems cache actions
(Stagehand), static pages converted at the edge (Cloudflare), or fetched URLs.


3. Terms
========

Snapshot
   Playwright ``page.locator("body").aria_snapshot()`` output (the YAML ARIA tree).
Compact view
   ``"# page <url>\n"`` followed by ``compact(snapshot, host, "short")`` (``compact.py``).
   Role names are shortened, there are no quotes or colons, nesting uses one space per
   level, and same-host URLs are relative.
State
   One compact view. Its identity is its state ID (section 4).
Emitter
   The component that takes snapshots and produces observations, for example an MCP browser
   tool or ``visor.Visor``.
Receiver
   Whatever holds earlier observations: the model's context, an agent harness, or a cache.


4. State IDs
============

::

   normalize(v) = NFC(v), CRLF/CR -> LF, trailing whitespace stripped per line,
                  lines that are empty after stripping dropped
   digest(v)    = lowercase hex SHA-256 of UTF-8(normalize(v))
   state_id(v)  = first 12 hex characters of digest(v)      (48 bits)

The ID covers the URL line, so the same content at two URLs gives two states. Short IDs are
for model-facing text. *Proposal:* shared stores key on the full digest. For about one
million states, the chance of any 48-bit collision is about 0.2 %.

Measured: a TodoMVC session driven live (``scripts/visor_demo.py``) produced the same IDs
for its first three states as the recording made weeks earlier (``d950fda54cad``,
``7fd64ab8962f``, ``bfa7261c3b65``). Reloading each of the 23 recorded start pages gave the
recorded ID on 15 and 16 of 23 in two runs on the same day (one site did not resolve). The
pages that differed have live content, such as GitHub, Hacker News, MDN and React docs, or
in one case Wikipedia's front page. In the demo, a hover-only "Delete" button made a
revisited TodoMVC state hash differently until the mouse was moved away. The emitter must
observe at rest.


5. Observation grammar (text form, for models)
==============================================

.. code-block:: text

   observation  = keyframe | delta | cached ;
   keyframe     = "## state " ID " (keyframe)" NL view ;
   delta        = "## state " ID " (changes since " ID ")" NL page-line NL
                  ( event { NL event } | "no changes" ) NL NL
                  "## state " ID " (current page)" NL view ;
   cached       = "## state " ID " (cached)" ;
   page-line    = "page: same" | "page: navigated " URL " -> " URL ;
   event        = added | removed | changed | moved ;
   added        = "added (" where "):" NL subtree ;      (* compact lines, indented 1+ space *)
   removed      = "removed (" where "): " item { "; " item } [ "; and " INT " more" ] ;
   changed      = "changed (" where "): " ref ": " st " -> " st      (* same element, new state *)
                | "changed (" where "): " role " " ident " -> " ident ; (* new name or text *)
   moved        = "moved (" where "): " ref " now " ( "after " ref | "first" ) { "; " ... } ;
   where        = ( "top level" | "in " ref [ " > " ref ] ) [ ", after " ref | ", at start" ] ;
   ref          = role [ ' "' label '"' ] ;                  (* role in compact short form *)
   st           = "(none)" | "[" attr "]" { " [" attr "]" } [ " " value ] ;
   view         = "# page " URL NL compact-lines ;
   ID           = 12 * hex-digit ;

``where`` names up to two informative ancestors, with the nearest last. ``after`` /
``at start`` is added when the ancestors do not identify the position. Labels longer than 48
characters are clipped with an ellipsis. Text that is new in ``added`` and ``changed`` events
is always verbatim. Removed items are only named, because the receiver held their text
before.

**Base.** In v0.1 the base is the previous state. This is the measured configuration. A
cheapest base (any state already sent in the session) is a *proposal*. Its accuracy is
untested.

**View.** The current view is the full compact view, or *(proposal)* the part of it inside
the viewport, from ``capture.viewport_snapshot``. The state ID always comes from the full
view.

**When to send a keyframe instead** *(proposal)*. Send a keyframe when there is no base, or
when the change events cost as many tokens as the view or more. In the replay this happens
on 22 of the 157 delta steps, typically after navigating to an unrelated page. The measured
format (``semantic_current``) always kept the change list, so this rule is off by default
in ``Visor`` (``keyframe_rule=False``).

A one-time legend for the system prompt is in ``visor.PREAMBLE``.


6. JSON envelope (for tools)
============================

.. code-block:: json

   {"pcp": "0.1", "kind": "delta", "state": "ea899f66c3d4", "base": "bfa7261c3b65",
    "url": "https://demo.playwright.dev/todomvc/#/", "page": "same",
    "events": [{"type": "added",
                "text": "added (in ul \"buy milk\", after li \"write spec\"):\n li\n  cb Toggle Todo\n  ship v0.1"},
               {"type": "changed",
                "text": "changed (top level, after cb \"❯Mark all as complete\"): b \"2\" -> \"3\""}],
    "view": "# page https://demo.playwright.dev/todomvc/#/\n...", "view_scope": "full",
    "tokens": 294}

``kind`` is ``keyframe``, ``delta`` or ``cached``. ``base`` and ``page`` are ``null``
except for deltas. ``page`` is ``same`` or ``navigated A -> B``. ``view`` is ``null`` for
``cached``. Each ``events[].text`` is exactly the event's text form. The text form is the
envelope rendered as in section 5.


7. Caching model (*Proposal*)
=============================

State IDs work like HTTP ETags. An emitter that knows the receiver holds state X can send
``## state X (cached)`` (about 13 tokens) instead of a view. When a new state is close to
X, it can send ``base X`` + events.

*Session cache.* The receiver is the agent's own context. The emitter keeps the set of IDs it
has sent. A cached reference is valid only while the referenced observation is still in the
model's context. A harness that trims old observations must also tell the emitter which IDs
it dropped. The replay figures in section 1 assume nothing was dropped.

*Shared cache.* A store maps ``scope/digest -> compact view``, and optionally
``(base digest, digest) -> events``. These can be computed once and reused across agents and
sessions. A cache hit saves the emitter's work and network transfer. It saves **model**
tokens only where the receiver already holds the state, for example a harness that resolves
the ID, or a provider prompt cache matching an identical keyframe prefix. As an illustrative
model only (not a measurement): if every trace's start state were already held, the replay
would save 9.6 % more tokens (from 1.5 % to 75.6 % per trace).

*Privacy and personalisation.* These limit reuse across agents. A state that contains
user-specific content (names, carts, messages, account data, tokens in URLs) must not enter
a shared cache. A shared cache only holds states the emitter marks as public. Anything else
uses a per-user or per-session scope. ``Visor`` keys cache entries as ``<scope>/<id>``, and
the default scope is ``session``. The emitter decides what is public. Logged-out pages with
no cookies are the natural candidates.


8. Conformance (*Proposal*)
===========================

An emitter conforming to PCP v0.1:

1. Computes state IDs exactly as in section 4, from the full compact view.
2. Sends a keyframe as its first observation to a receiver, and after any loss of base.
3. Writes events as in section 5, with every new text verbatim and no line numbers.
4. Names in ``(changes since <base>)`` a base that the receiver holds.
5. Sends ``(cached)`` only for an ID the receiver holds, in the same cache scope.
6. Never puts a state with user-specific content into a scope wider than that user.
7. Takes the snapshot after the page has settled (network idle plus a short delay), with no
   pointer hover, or states that the hover state is part of the view.


9. Non-goals and open questions
===============================

Non-goals: pixel or layout fidelity, replacing screenshots for visual tasks, reconstructing
the exact old page from events (``removed`` items are only summarized), and action syntax.

Open questions:

* Whether models read ``(cached)`` references and non-previous bases as well as the measured
  form. This is untested.
* Whether normalization should drop volatile text (clocks, counters, ads) so that more states
  match, and how to do that without hiding real changes.
* How a cheap ``public`` test could work, and whether caches should be signed.
* Event parsing is by first word only (``events[].type``). Structured ``where``/``ref``
  fields may be needed.
* Every accuracy number comes from one 8B model.


10. Examples (recorded dataset, ``visor.offline``)
==================================================

**todomvc, step 2** (action: add todo "write spec"), 302 tokens. This ID also appeared in
the live demo:

.. code-block:: text

   ## state bfa7261c3b65 (changes since 7fd64ab8962f)
   page: same
   added (in ul "buy milk", after li "buy milk"):
    li
     cb Toggle Todo
     write spec
   changed (top level, after cb "❯Mark all as complete"): b "1" -> "2"
   changed (top level, after cb "❯Mark all as complete"): text "item left" -> "items left"

   ## state bfa7261c3b65 (current page)
   # page https://demo.playwright.dev/todomvc/#/
   This is just a demo of TodoMVC for testing, not the
   a real TodoMVC app.
    @https://todomvc.com/
   h todos [level=1]
   input What needs to be done?
   cb ❯Mark all as complete
   ❯Mark all as complete
   ul
    li
     cb Toggle Todo
     buy milk
    li
     cb Toggle Todo
     write spec
   b "2"
   items left
   ...

**saucedemo_checkout, step 7** (action: open cart), 584 tokens in total, of which 338 are the
current view (not shown):

.. code-block:: text

   ## state 6b2738eaaa5f (changes since 60a174d76559)
   page: navigated https://www.saucedemo.com/inventory.html -> https://www.saucedemo.com/cart.html
   changed (in header "Swag Labs"): text "Products Price (low to high)" -> "Your Cart"
   removed (in header "Swag Labs"): select "Sort products"
   removed (top level): main with btn "View details for Sauce Labs Onesie", btn "View details for Sauce Labs Onesie", text "Rib snap infant onesie for the junior automatio…", btn "Remove", btn "View details for Sauce Labs Bike Light", btn "View details for Sauce Labs Bike Light", text "A red light isn't the desired state in testing…", btn "Remove", +16 more
   added (top level, after header "Swag Labs"):
    main
     QTY Description 1
     btn View details for Sauce Labs Onesie Sauce Labs Onesie
     Rib snap infant onesie for the junior automation engineer in development. Reinforced 3-snap bottom closure, two-needle hemmed sleeved and bottom won't unravel. $7.99
     btn Remove
     "1"
     btn View details for Sauce Labs Bike Light Sauce Labs Bike Light
     A red light isn't the desired state in testing but it sure helps when riding your bike at night. Water-resistant with 3 lighting modes, 1 AAA battery included. $9.99
     btn Remove
     btn Continue Shopping
     btn Checkout

   ## state 6b2738eaaa5f (current page)
   # page https://www.saucedemo.com/cart.html
   ...

**Revisit, live demo** (TodoMVC: filter Active, then All again). The state already sent is
referred to by ID: 13 tokens, against 323 when the state was first sent.

.. code-block:: text

   ## state 9d67dad825c3 (cached)

Reproduce with ``uv run python -c "from visorbench.visor import offline;
print(offline('dataset/todomvc')[2].text)"``. ``offline`` and ``Visor`` share one code path.
Their change list and view match ``represent.semantic_current`` exactly on all 180 recorded
steps. Only the section headers differ (``## state <id> ...`` instead of ``## step N ...``),
which costs 0.3 % more tokens in total.
