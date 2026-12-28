==========
VisorBench
==========

**How many tokens does an AI agent really need to see a web page?**

VisorBench measures what an LLM agent can still know about a web page after the page has
been turned into text (or an image) for it, and what that costs in tokens. It ships a
multi-step benchmark over 23 real websites, a blind pre-registered held-out set, and a
plain-words change format that matched the "send every full snapshot" baseline on unseen
sites at about a third of the tokens.

.. image:: assets/tokens_vs_accuracy.svg
   :alt: Scatter plot of tokens per step against LLM accuracy. On 8 held-out sites, the change list plus current compact page scores 87.4% at 2,318 tokens per step, versus 88.9% at 7,401 tokens for a full snapshot of every step.
   :width: 100%

.. code-block:: text

   ## step 3 (changes since step 2)
   page: same
   added (in ul "buy milk", after li "write spec"):
    li
     cb Toggle Todo
     ship v0.1
   changed (top level, after cb "Mark all as complete"): b "2" -> "3"

*A plain-words change list: no line numbers, no diff arithmetic, every new text verbatim.*


The gap
=======

Browser agents today see a page in one of three ways:

1. **Screenshots**: costly, and the model must read pixels.
2. **Full accessibility snapshots, every step**: most agent loops keep all of them in
   context, so the cost grows with every action.
3. **Line diffs or incremental snapshots**: cheaper, but no one checks whether a model can
   actually *read* them.

Tool builders mostly choose between these by intuition, and existing measurements look at a
single page at a time. VisorBench measures what an agent **still knows** after several
steps, deltas and navigations, broken down by the kind of fact it needs (text, state,
counts, links, off-screen content, what changed), and checks the result on sites the
method was never tuned on.

VisorBench fills that gap with three ideas:

* **Present vs read.** A model-free oracle asks whether the answer is in the view at all.
  An LLM reader asks whether a model can get it out. The difference between the two shows
  how much a format loses through being hard to read.
* **A probe taxonomy.** Every question has a kind: ``text``, ``count``, ``state``,
  ``affordance``, ``feedback``, ``offscreen``, ``attribute``, ``relation`` or ``change``.
  A score tells you *what* a format loses, not only how much.
* **Pre-registered held-out evaluation.** Formats are frozen by hash, the pass/fail rule is
  written down before the first model call, and the test runs on new sites.


Headline results
================

All results below come from a free local model, ``qwen3-vl:8b-instruct``, run through
Ollama at temperature 0. Token counts use ``o200k_base``.

Held-out sites (8 sites never used in development; rule registered in advance)
-----------------------------------------------------------------------------------

.. list-table::
   :header-rows: 1

   * - Representation
     - LLM acc.
     - Tokens / step
   * - Full snapshot of every step (typical agent loop)
     - 88.9 %
     - 7,401
   * - **Plain-words change list + current compact page**
     - **87.4 %**
     - **2,318**
   * - Compact current page only
     - 88.1 %
     - 1,773
   * - Labeled controls + change list
     - 80.0 %
     - 1,174


The pre-registered rule was: within 3 points of the full history, with McNemar p >= 0.05.
**It passed** (−1.5 points, wins/losses 10/12, p = 0.83), at about 31 % of the tokens.
With 135 probes this means no difference was detected. It does not prove the two are
equal.

Development sites (15 sites, 88 steps, 327 probes)
---------------------------------------------------

.. list-table::
   :header-rows: 1

   * - Representation
     - LLM acc.
     - Tokens / step
     - "What changed?" acc.
   * - Full snapshot of every step
     - 89.6 %
     - 5,228
     - 88 %
   * - **Change list + current compact page**
     - **89.6 %**
     - **2,176**
     - **93 %**
   * - Full snapshot, current step only
     - 85.6 %
     - 2,008
     - 
   * - Compact current page only
     - 83.8 %
     - 1,573
     - 80 %
   * - Line-number diff history
     - 79.5 %
     - 2,679
     - 65 %
   * - Viewport snapshot only
     - 76.1 %
     - 772
     - 
   * - Screenshot
     - 71.6 %
     - 1,366
     - 


What we learned:

* **Models can't apply line-number diffs.** The same changes written in plain words take
  "what changed?" accuracy from 65 % to 93 %.
* **Snapshot syntax is waste.** In a Playwright ARIA snapshot, 39 % of the tokens are syntax,
  34 % are link URLs, 8 % are indentation, and only 19 % are visible text. The compact
  encoding removes 22 % of the tokens with almost no loss.
* **Keep the current page plus what just changed**, not every past snapshot.


Negative results (reported on purpose)
--------------------------------------

* **Controls-only views don't carry over to new sites when choosing actions.** A view of
  only the buttons, links and fields, with their labels, chose the next action about as
  well as the full page on the development sites (91 % vs 94 %). On held-out sites it was
  74 % vs 97 % (p = 0.016), failing its pre-registered rule. Pages often tell look-alike
  controls apart only by nearby text.
* **Predicting the next page does not save tokens.** Having the model predict the change
  and sending only the surprises covered 22–30 % of change units, against a pre-registered
  bar of 60 %.
* **A "perception floor" based on step instructions is trivial.** If the goal names the
  target, the minimum view is just the target. Task-level goals give a valid floor: the
  interactive skeleton is about 31 % of the raw page.


What's in the box
=================

.. list-table::
   :header-rows: 1

   * - Path
     - Contents
   * - ``src/visorbench/``
     - Capture, representations, scoring and experiments
   * - ``dataset/``
     - 23 traces: ARIA snapshot, viewport snapshot and screenshot per step
   * - ``results/``
     - Every report and raw per-probe and per-step record
   * - ``results/heldout_prereg.json``
     - The held-out pre-registration, written before any model call
   * - ``src/visorbench/visor.py``
     - ``Visor``: reference emitter for the proposed Page Change Protocol
   * - ``SPEC.rst``
     - Page Change Protocol v0.1 (draft proposal)


**Benchmark size:**

* 23 sites and 180 recorded steps.
* 575 probes (422 development + 153 held-out), with ground truth read from the live DOM.
* 125 next-action steps, with task-level goals that don't leak the target.

**Representations** (``represent.py``):

* ``full_aria``, ``viewport_aria`` and ``screenshot``.
* Line-diff histories: ``delta_prev`` and ``delta_any``.
* ``compact_*``: shorter syntax, from ``compact.py``.
* ``semantic_*``: plain-words change lists, from ``semantic.py``.
* ``controls_*``: interactive skeletons, from ``controls.py``.


Quickstart
==========

.. code-block:: bash

   git clone https://github.com/qurdax/visorbench && cd visorbench
   uv sync && uv run playwright install chromium

   # model-free oracle over every representation (no model needed)
   uv run visorbench-score

   # LLM reader with a free local model
   ollama pull qwen3-vl:8b-instruct
   uv run visorbench-score --llm ollama:qwen3-vl:8b-instruct

   # next-action accuracy, and the held-out set
   uv run visorbench-action
   uv run visorbench-action --heldout
   uv run visorbench-score --heldout --llm ollama:qwen3-vl:8b-instruct

   # re-capture the traces from the live sites
   uv run visorbench-capture

To score your own format, add a function ``observe(task_dir, step) -> Observation`` to
``METHODS`` in ``represent.py`` and run ``visorbench-score``.  Any model served by Ollama
works with ``--llm ollama:<model>``.


Use it in your agent
====================

``Visor`` wraps a Playwright page. Call ``observe()`` after every action and send
``obs.text`` to the model in place of the snapshot. The first observation is the compact
page. Later ones contain the plain-words change list since the previous state plus the
current compact page, which is the measured ``semantic_current`` content.

.. code-block:: python

   from playwright.sync_api import sync_playwright
   from visorbench.visor import Visor, PREAMBLE

   with sync_playwright() as p:
       page = p.chromium.launch().new_page()
       page.goto("https://demo.playwright.dev/todomvc/#/")
       visor = Visor(page)            # Visor(page, cache={}) also sends "(cached)" for revisits
       system_prompt = PREAMBLE       # one-time legend for the format
       obs = visor.observe()
       print(obs.tokens, obs.text)    # model-facing text
       obs.json                       # tool-facing envelope: kind, state, base, events, view

.. code-block:: bash

   uv run python scripts/visor_demo.py        # live TodoMVC session, tokens per observation
   uv run python scripts/state_cache_sim.py   # state-ID replay over the recorded dataset

``visor.offline("dataset/todomvc")`` replays recorded steps through the same code with no
network. On every recorded step, its change list and page view match ``semantic_current``.
Only the headers differ: they carry state IDs.

As an MCP server
----------------

Any MCP client can browse through Visor. Every action returns the plain-words change list,
not a full snapshot.

.. code-block:: json

   {"mcpServers": {"visor": {"command": "uv",
     "args": ["run", "--directory", "/path/to/visorbench", "--extra", "mcp", "visorbench-mcp"]}}}

Tools: ``navigate``, ``observe``, ``snapshot``, ``click``, ``type``, ``select``, ``press``
and ``back``. Targets need no ref IDs. You can pass a role and a name copied from the view
(``btn Add to cart``), plain text, or a scope (``cb Toggle Todo in "buy milk"``). An
ambiguous target returns the list of candidates. In a live TodoMVC session, the first page
load costs 121 tokens and each action 258–323 tokens. A revisited state costs 13.
Run ``uv run playwright install chromium`` once, and add ``"--headed"`` to the args to
watch the browser.


Proposal: Page Change Protocol
==============================

`SPEC.rst <SPEC.rst>`_ drafts a tool-neutral observation format (v0.1) that combines two
ideas:

* **Change events** (*measured*). Each observation is either a compact keyframe or
  ``base <state>`` + plain-words ``added`` / ``removed`` / ``changed`` / ``moved`` events +
  the current compact page. The results above show this format.
* **Shared page states** (*proposal*). Every state has a content-derived ID: a hash of its
  normalized compact view, used like an HTTP ETag. A state the receiver already holds is
  sent as ``## state <id> (cached)``. One computed view could then be reused across agents
  and sessions.

Measured so far on the recorded traces (``results/state_cache_sim.txt``): 7.8 % of steps
return to a state already seen in the same trace. Sending those as cached references cuts
tokens by 14.5 % against ``semantic_current``, or 15.7 % with the cheapest already-sent
base. Recorded start pages kept the same ID when reloaded live on 15 to 16 of 23 sites. Model
accuracy with cached references and cross-agent reuse are **not** measured yet. Privacy also
limits reuse: states with user-specific content must stay in a per-user scope, and only
states marked public may go into a shared cache.


Related work
============

* Playwright MCP incremental snapshots: unchanged subtrees are collapsed into
  ``[unchanged]`` references.
* Vercel agent-browser ``diff snapshot``: a Myers line diff with +/- lines. This is the kind
  of baseline that the 93 % vs 65 % "what changed" result is measured against.
* browser-use marks new elements.
* Stagehand / Browserbase caching stores act/observe/extract results under a URL + DOM hash.
  The cached items are actions and results, not shared model-facing page views.
* Cloudflare Markdown for Agents converts static pages at the edge, per URL, with ordinary
  HTTP caching.
* WebMCP lets sites expose tools, not observations.
* arXiv 2603.10062 notes that there is no protocol for sharing cached artifacts across
  agents.

Several tools already send changes (Playwright MCP incremental mode, agent-browser diff,
browser-use). We propose an open, tool-neutral format for plain-words change events. To our
knowledge, this is the first controlled comparison showing that LLMs answer "what changed"
more accurately from such events than from line diffs (93 % vs 65 % on our benchmark).

To our knowledge, no existing tool assigns content-derived IDs to interactive page states
and lets agents share one computed view by reference. Related systems cache actions
(Stagehand), static pages converted at the edge (Cloudflare), or fetched URLs.


Contributing
============

* **New representations and agent tools.** Add your tool's real output as a method and send
  the numbers.
* **New sites, probes and models.** Larger and more varied models are the most useful next
  step, because every result here comes from one 8B model.


Data notice
===========

``dataset/`` contains accessibility snapshots and screenshots of public pages, recorded for
research benchmarking. Page content belongs to its owners. Some sites carry their own
licenses; Wikipedia, for example, is CC BY-SA. If you own a site in the dataset and want it
removed, open an issue. One third-party product name is redacted in a few recorded pages
(Hacker News headlines and a repository folder name); those words read ``redacted`` in the text and
are blacked out in the screenshots.


Citation
========

.. code-block:: bibtex

   @software{visorbench2026,
     title  = {VisorBench: how many tokens does an AI agent need to see a web page?},
     author = {qurdax},
     year   = {2026},
     url    = {https://github.com/qurdax/visorbench}
   }


License
=======

The code is licensed under Apache-2.0; see ``LICENSE``. The recorded page content in
``dataset/`` is subject to its owners' terms.
