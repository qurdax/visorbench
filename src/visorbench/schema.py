"""Shared contracts for the perception-fidelity benchmark.

Pipeline:
  1. capture  (live, once)  : run task traces, save per-step artifacts + probe ground truth
  2. represent (offline)    : turn saved artifacts into what an agent would receive
  3. score    (offline)     : oracle presence check (model-free) + optional LLM reader

Dataset layout (written by capture.py, read by everything else):
  dataset/<task>/meta.json                 {"task", "url", "steps": [{"step", "action", "url", "error"}]}
  dataset/<task>/step_XX/aria.txt          page.locator("body").aria_snapshot()
  dataset/<task>/step_XX/aria_viewport.txt aria snapshot limited to elements intersecting the viewport
  dataset/<task>/step_XX/screenshot.png    viewport screenshot, 1280x800
  dataset/<task>/probes.json               list[ProbeRecord] (ground truth filled in at capture time)
"""

from dataclasses import dataclass
from typing import Callable, Literal

from playwright.sync_api import Page

ProbeKind = Literal[
    "text",        # visible text content ("what is the page heading?")
    "count",       # how many X ("how many todos are listed?")
    "state",       # widget state ("is checkbox 1 checked?", "which tab is selected?", input value)
    "affordance",  # what can be done ("which button submits the login form?", "is Next enabled?")
    "feedback",    # errors, toasts, confirmations ("what message is shown after login?")
    "offscreen",   # info that exists on the page but outside the viewport
    "attribute",   # info only in attributes (href target, alt text, price in data-attr, link URL)
    "relation",    # structure ("which item has the Remove button next to it?", "price of the 2nd book")
    "change",      # what changed since the previous step ("what was added after the last action?")
]
AnswerType = Literal["string", "int", "bool", "choice"]


@dataclass
class Probe:
    """Authored in probes_*.py. `truth` computes the correct answer from the LIVE page at capture
    time (Playwright locators / page.evaluate), so answers stay correct even if site content drifts.
    Must return a str ("true"/"false" for bool, digits for int, one of `choices` for choice)."""
    id: str                       # unique within task, e.g. "todomvc.s3.count_items"
    step: int                     # ask after this step index (0 = after initial load)
    question: str                 # natural-language question an agent would need answered
    kind: ProbeKind
    answer_type: AnswerType
    truth: Callable[[Page], str]
    choices: list[str] | None = None


@dataclass
class ProbeRecord:
    """Serialized probe with ground truth, stored in dataset/<task>/probes.json."""
    id: str
    step: int
    question: str
    kind: ProbeKind
    answer_type: AnswerType
    answer: str | None            # None if truth() raised at capture time (probe is dropped)
    choices: list[str] | None = None
    error: str | None = None


@dataclass
class Observation:
    """What one representation gives the agent when answering probes at a given step."""
    method: str                   # e.g. "full_aria", "viewport_aria", "delta_prev", "delta_any", "screenshot"
    modality: Literal["text", "image"]
    content: str                  # text, or path to PNG for images
    tokens: int                   # input-token cost of this observation (o200k proxy for text,
                                  # (w*h)/750 for images)


# Representation function signature (implemented in represent.py):
#   def observe(task_dir: Path, step: int) -> Observation
