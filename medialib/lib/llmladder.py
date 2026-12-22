"""Asking a ladder of models: the best first, the next where one fails.

A step that puts a question to a model does three things around it that are
the same for every step: it counts and times the requests, says what they came
to and keeps the count for the run (:func:`metered`); and it goes down the
ladder until a model answers (:func:`ask`). What is asked, and what the answer
means, is the step's own.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

from medialib.lib import llmclient, modelmeter, runlog

__all__ = ["FIRST", "ONLY", "Answer", "ask", "metered"]

# How a model's web search is used: a model that can search does and one that
# cannot is asked all the same, or only a model that can is asked.
FIRST = "first"
ONLY = "only"


class Answer(NamedTuple):
    """What a ladder said; falsy where no model answered."""

    text: str = ""
    # The model by its name in the roster, and what its server says it runs.
    model: str = ""
    served_by: str = ""
    # No model answered, and not for anything about the question: none could
    # be reached, or the time was up. A smaller question fares no better.
    not_now: bool = False

    def __bool__(self) -> bool:
        return bool(self.text)


@contextlib.contextmanager
def metered(purpose: str, said: Callable[[str], None], meter_file: str = "",
            into: modelmeter.Usage | None = None, indent: str = ""
            ) -> Iterator[modelmeter.Usage]:
    """Count what is asked meanwhile, and account for it at the end, however
    that comes: said in one line
    after ``indent``, recorded in ``meter_file`` for the run and
    added to ``into`` where they are given."""
    usage = modelmeter.Usage()
    try:
        yield usage
    finally:
        if usage.requests:
            said(indent + usage.line(purpose))
            if meter_file:
                modelmeter.record(meter_file, usage.spans, usage.tally)
        if into is not None:
            into.merge(usage)


def ask(models: Sequence[llmclient.Llm], system: str, request: str,
        usage: modelmeter.Usage, purpose: str,
        failed: Callable[[str, llmclient.LlmError], None], *,
        search: str = "", images: Sequence[str] = ()) -> Answer:
    """The first answer down the ladder. ``failed`` is told each model that
    gave none, by name, and why. ``search`` is :data:`FIRST` or :data:`ONLY`
    where the web is wanted; a model that sees no pictures is passed over
    where there are ``images``."""
    errors: list[llmclient.LlmError] = []
    for llm in models:
        searcher = llm.searching(purpose) if search else None
        if searcher is None and search == ONLY:
            continue
        try:
            with (searcher or llm).serving(runlog.detail) as bound:
                served_by = bound.model or llm.name
                # The server may hold another model than the roster says.
                if images and not bound.sees_images():
                    runlog.detail("    %s does not see pictures" % served_by)
                    continue
                with usage.spans.timing():
                    text = (bound.ask(system, request, usage.tally,
                                      images=list(images)) if images
                            else bound.ask(system, request, usage.tally))
                return Answer(text, llm.name, served_by)
        except llmclient.LlmError as error:
            errors.append(error)
            failed(llm.name, error)
    return Answer(not_now=bool(errors) and all(
        isinstance(error, llmclient.NOT_NOW) for error in errors))
