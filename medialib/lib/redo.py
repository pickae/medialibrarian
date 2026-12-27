"""-R: what a run does again although it is there already.

Every command keeps what is there. With -R it does the parts named again, and
only those, over whatever a run before made or a file brought along:

- the old result goes only when the new one is complete, so a model that
  fails or finds nothing takes nothing away;
- chapters may have been made by hand and do not say so, so the ones replaced
  are kept as a text file under ``logs/<command>/replaced/``;
- a run that was stopped goes on where it was: what it finished is recorded
  until a run of the same kind comes to its end.

It holds only for the run it is typed for. It is no setting, and not handed
down to the commands that run starts.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Collection, Sequence

from medialib import commands
from medialib.lib import clioptions, instructions, keepparts, runlog, safety

__all__ = ["CHAPTERS", "NOTHING", "OUTPUT", "Redo", "option", "parse",
           "refuse", "typed"]

CHAPTERS = "chapters"
OUTPUT = "output"


def option(offered: Sequence[str]) -> str:
    """The option's line in a command's help, for the parts it offers."""
    return ("R | <parts> | Do these again although they are there already: %s."
            "\n                    Everything else stays as it is."
            % ", ".join(offered))


def typed(spec: clioptions.Spec, result: clioptions.Result,
          offered: tuple[str, ...]) -> frozenset[str] | None:
    """The parts of a command line's -R, empty without one; None for one that
    was refused, which has been said."""
    if "R" not in result.given:
        return frozenset()
    try:
        return parse(result.values["redo"], offered)
    except clioptions.UsageError as error:
        clioptions.refuse_usage(spec, error.message)
        return None


def refuse(spec: clioptions.Spec, parts: Collection[str], part: str,
           used: bool, needs: str) -> bool:
    """Whether -R was refused for a ``part`` this run does not make, saying
    what that ``needs``."""
    if part not in parts or used:
        return False
    clioptions.refuse_usage(spec, "-R %s %s." % (part, needs))
    return True


def parse(value: str, offered: tuple[str, ...]) -> frozenset[str]:
    """The parts typed after -R, a comma list of those ``offered``. A
    :class:`clioptions.UsageError` for any other, and for none: what is done
    again is always named."""
    if not value:
        raise clioptions.UsageError(
            "Option -R needs the parts to do again: " + ", ".join(offered))
    return keepparts.parse(value, offered, "-R")


class Redo:
    """One run's -R, handed to its workers with the rest of the run.

    ``command`` names its folder of logs, and ``key`` is what makes two runs
    the same one, stopped and started again: its folders. The parts and the
    user's instructions are part of it too. An item is known by its path."""

    def __init__(self, command: str = "", script_dir: str = "",
                 parts: Collection[str] = (), key: Sequence[str] = ()) -> None:
        self.parts = frozenset(parts)
        self._replaced = self._record = ""
        self._before: frozenset[str] = frozenset()
        self._made = 0
        if not self.parts:
            return
        named = hashlib.sha256(json.dumps(
            [sorted(self.parts), [os.path.abspath(one) for one in key],
             instructions.given()]).encode()).hexdigest()[:16]
        home = script_dir or commands.script_dir()
        self._record = commands.logs_file(
            home, os.path.join(command, "redo-%s.txt" % named))
        self._replaced = os.path.join(
            home, "logs", command, "replaced", time.strftime("%Y%m%d-%H%M%S"))
        try:
            with open(self._record, encoding="utf-8") as handle:
                self._before = frozenset(
                    line.rstrip("\n") for line in handle)
        except (OSError, ValueError):
            pass

    def wants(self, part: str) -> bool:
        return part in self.parts

    def again(self, part: str, item: str) -> bool:
        """Whether ``part`` is to be done again for ``item``: asked for, and
        not done yet by a run like this one that was stopped."""
        return part in self.parts \
            and json.dumps([part, os.path.abspath(item)]) not in self._before

    def announce(self, part: str, items: Sequence[str]) -> None:
        """Say at the start how many of ``items`` are to be replaced."""
        if part not in self.parts:
            return
        left = [item for item in items if self.again(part, item)]
        runlog.say("Doing the %s of %d file(s) again (-R)%s.\n" % (
            part, len(left), "" if len(left) == len(items) else
            "; %d are done already by the run that was stopped"
            % (len(items) - len(left))))

    def keep(self, name: str, lines: Sequence[str],
             suffix: str = ".chapters.txt") -> bool:
        """The chapters about to be replaced written down, ``name`` being the
        file's own below its folder. False, said, when they could not be:
        they are then not to be replaced."""
        if not lines:
            return True
        path = os.path.join(self._replaced, os.path.splitext(
            os.path.normpath(os.path.join(os.sep, name)).lstrip(os.sep))[0])
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            number, target = 1, path + suffix
            while True:
                try:
                    with open(target, "x", encoding="utf-8",
                              errors="surrogateescape") as handle:
                        handle.write("\n".join(lines) + "\n")
                    break
                except FileExistsError:
                    number += 1
                    target = "%s (%d)%s" % (path, number, suffix)
        except OSError as error:
            runlog.error("%s: its chapters could not be written down, so they "
                         "stay as they are: %s" % (name, error))
            return False
        runlog.detail("Replaced chapters kept in %s" % target)
        return True

    def done(self, part: str, item: str) -> None:
        """Record that ``part`` was done again for ``item``."""
        if part not in self.parts:
            return
        self._made += 1
        try:
            # One short write at the end of the file, so that workers can share it.
            with open(self._record, "a", encoding="utf-8") as handle:
                handle.write(json.dumps([part, os.path.abspath(item)]) + "\n")
        except OSError as error:
            runlog.detail("not recorded as done again: %s" % error)

    def finish(self) -> None:
        """The run came to its end: say what was replaced, and let the next
        one like it start anew. Nothing of a run that is being stopped."""
        if not self.parts or safety.abort_requested():
            return
        safety.remove_quietly(self._record)
        # Counted on the disk, where every worker of the run left its own.
        replaced = sum(len(names) for _folder, _dirs, names
                       in os.walk(self._replaced))
        if CHAPTERS in self.parts:
            runlog.say("Chapters replaced (-R): %d file(s)%s.\n" % (
                replaced, ', the old ones kept in "%s"' % self._replaced
                if replaced else ""))
        if OUTPUT in self.parts:
            runlog.say("Made again (-R): %d file(s).\n" % self._made)


# A run without -R.
NOTHING = Redo()
