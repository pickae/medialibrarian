"""How many items one request to a model asks about together.

Some tasks ask about many items of one kind that share what the model has to
work out first: a series' episodes (the same show pages), a tree's runs (the
same release lists), a subtitle's line pictures. Such a task asks about them
in batches, not one request per item. How many go in one batch depends on the
task and on the model asked:

- the task's setting (:attr:`Batching.setting`, one per task in
  :mod:`medialib.lib.settings`, its default in ``settings.defaults``) is the
  most items one request takes - past that a model mixes items up, whatever
  its window;
- the model's context window bounds how many items fit in the prompt and
  leave room for their answers, from what one item adds to each
  (:class:`Batching`);
- its reasoning effort scales each answer: a model asked to think harder
  spends more tokens on each item before it writes it down, so fewer fit.
  Only an effort the request sets counts - the task's, Claude's (medium
  where none is set), and the one :meth:`medialib.lib.llmclient.Llm.searching`
  asks for; a model
  left at its server's own is counted without thinking.

:func:`size` works that out. A setting of 1 asks one item a request.

A task that sends several requests at once, as many as the model takes
(:meth:`medialib.lib.llmclient.Llm.lanes`), shares its items out among them
with :func:`spread`, each holding fewer where the setting and the window
allow, and sends them with :func:`medialib.lib.llmclient.at_once`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from medialib.lib import settings

__all__ = ["Batching", "EFFORT_THINKING", "OUTPUT_TOKENS", "fit", "most", "size",
           "split", "spread", "thinking"]

T = TypeVar("T")

# How many times its plain answer a model spends on one item at each
# reasoning effort, its thinking included.
EFFORT_THINKING = {"none": 1.0, "minimal": 1.0, "low": 1.5, "medium": 2.0,
                   "high": 3.0, "xhigh": 4.0, "max": 4.0}

# The effort a Claude request goes at where none is set
# (llmproviders.DEFAULT_ANTHROPIC_EFFORT).
ANTHROPIC_EFFORT = "medium"

# What the answer of a request may run to (llmproviders.MAX_OUTPUT_TOKENS): the
# batch's answers and their thinking must fit in it.
OUTPUT_TOKENS = 32768


@dataclass(frozen=True)
class Batching:
    """How a task batches its items: ``setting`` names the setting holding
    the most items one request takes; ``item_tokens`` is the prompt one item
    adds, ``answer_tokens`` its answer before any thinking; ``base_tokens``
    the rest of the prompt - the system text, what is said once for the whole
    batch, and the pages a search reads."""

    setting: str
    item_tokens: int = 200
    answer_tokens: int = 200
    base_tokens: int = 2000


def most(batching: Batching) -> int:
    """The most items one request takes: the task's setting, or its shipped
    default where the setting is not a whole number of at least 1."""
    for text in (settings.value(batching.setting),
                 settings.shipped().get(batching.setting, "")):
        try:
            count = int(text)
        except ValueError:
            continue
        if count >= 1:
            return count
    return 1


def thinking(effort: str) -> float:
    """How many times its plain answer a model spends on an item at
    ``effort``; 1 where none is set, or one this module does not know."""
    return EFFORT_THINKING.get((effort or "").strip().lower(), 1.0)


def fit(batching: Batching, context_tokens: int, effort: str = "",
        extra_tokens: int = 0) -> int:
    """How many items fit in one request to a model with a window of
    ``context_tokens``, reasoning at ``effort``: as many as leave room in the
    window for their answers, and whose answers fit in the output limit.
    ``extra_tokens`` is what every request carries beyond the usual.
    At least one."""
    answer = batching.answer_tokens * thinking(effort)
    room = context_tokens - batching.base_tokens - extra_tokens
    if room <= 0:
        return 1
    in_window = int(room // (batching.item_tokens + answer))
    in_output = int(min(OUTPUT_TOKENS, room) // answer) if answer else in_window
    return max(1, min(in_window, in_output))


def effort_of(llm) -> str:
    """The reasoning effort ``llm``'s requests go at, or "" for the
    server's own."""
    effort = getattr(llm, "effort", "") or ""
    if not effort and getattr(llm, "api", "") == "anthropic":
        return ANTHROPIC_EFFORT
    return effort


def size(batching: Batching, llm=None, extra_tokens: int = 0) -> int:
    """How many items one request to ``llm`` (an
    :class:`medialib.lib.llmclient.Llm`, or None where it is not known)
    asks about: the task's setting, lowered to what fits the model's window
    at its effort, ``extra_tokens`` of it taken (:func:`fit`)."""
    count = most(batching)
    context = getattr(llm, "context_tokens", None)
    if not isinstance(context, int) or isinstance(context, bool):
        return count
    return max(1, min(count, fit(batching, context, effort_of(llm),
                              extra_tokens)))


def split(items: Sequence[T], count: int) -> list[Sequence[T]]:
    """``items`` in batches of ``count`` (at least one), in order."""
    count = max(1, count)
    return [items[start:start + count] for start in range(0, len(items), count)]


def spread(items: Sequence[T], count: int, lanes: int) -> list[Sequence[T]]:
    """``items``, in order, shared out among ``lanes`` requests as evenly as
    they go, none holding more than ``count`` (:func:`size`): each request
    the purer for holding fewer. Where ``lanes`` requests cannot hold them
    all, as many more as it takes, still ``lanes`` at a time."""
    total = len(items)
    if not total:
        return []
    count = max(1, count)
    batches = min(total, max(1, lanes, -(-total // count)))
    each, extra = divmod(total, batches)
    shared, start = [], 0
    for at in range(batches):
        end = start + each + (1 if at < extra else 0)
        shared.append(items[start:end])
        start = end
    return shared

