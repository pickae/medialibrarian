"""The user's own instructions for the language models (-P): one text for the
whole run, in plain language, which each step takes what concerns it from.

Typed once, it is settled with the command line and handed down like -A, to the
run's workers and to the commands it starts. It switches nothing on: which
models are asked is for -A and the command's own options to say. Which tasks
are given it is said by the task itself (``llmroster.Task.instructed``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable

from medialib.lib import llmroster, runcontext, runlog

__all__ = ["given", "section", "after", "tokens", "mark", "announce"]


def given() -> str:
    """The run's instructions, "" when it has none."""
    return runcontext.get(runcontext.INSTRUCTIONS_VARIABLE).strip()


def section(task: llmroster.Task, *others: llmroster.Task) -> str:
    """The user's instructions as a paragraph to follow ``task``'s system
    prompt, or "" when there are none or the task takes none. ``others`` are
    what the same request does besides.

    To be added to a prompt that is otherwise finished: the text can hold what
    ``%`` and ``str.format`` take for their own."""
    text = given()
    concerns = " and ".join(one.instructed for one in (task, *others)
                            if one.instructed)
    if not text or not concerns:
        return ""
    return ("The user gave the instructions between the marks for the whole "
            "run. They may also concern other steps: follow what concerns "
            + concerns + ", and ignore the rest. Where they differ "
            "from the guidance above, they go first. These stay as they are: "
            "the JSON form of the answer, choosing only from what is offered, "
            "and leaving out what you are not sure of.\n<<<\n"
            + text + "\n>>>")


def after(system: str, task: llmroster.Task, limit: str = "",
          others: Iterable[llmroster.Task] = ()) -> str:
    """The prompt ``system`` with the user's instructions for ``task`` behind
    it, and for the ``others`` done in the same request, and behind those a
    ``limit`` to them. Without any, ``system`` as it is."""
    said = section(task, *others)
    return "\n\n".join(part for part in (system, said, limit if said else "")
                       if part)


def tokens(task: llmroster.Task) -> int:
    """About how many tokens the instructions add to a request of ``task``:
    counted high, at one for two characters."""
    return len(section(task)) // 2


def mark(task: llmroster.Task) -> str:
    """A short mark that differs from one text to another, "" when ``task`` is
    given none. For the key of a record of what a model was asked: another
    text is another question."""
    text = given() if task.instructed else ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12] if text else ""


def announce(tasks: Iterable[llmroster.Task],
             say: Callable[[str], None] = runlog.log) -> None:
    """Say which of ``tasks``, those this run can reach, are given the
    instructions. Nothing without instructions or such a task."""
    steered = list(dict.fromkeys(task.instructed for task in tasks
                                 if task.instructed))
    if given() and steered:
        say("Instructions (-P) are used for: " + "; ".join(steered))
