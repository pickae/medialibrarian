"""The layout's dry run and the plan it leaves, for both ingest commands.

``-O layout`` without ``-w`` runs the command's own sorting on a stand-in of
the folder (:mod:`medialib.lib.standin`) and writes what it did there as a
list of moves:

    Show/1/01 - Pilot.mkv
        -> Show/Season 01/s01e01 - Pilot.mkv
        # why, where there is something to say

The list is the user's to edit: a move changed, taken out or added. Handed
back with ``-i`` and ``-w`` it is carried out as it stands - the rules are not
asked again and neither is any model, so what a dry run under ``-A`` paid for
is kept.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import NamedTuple

from medialib import commands
from medialib.lib import phaselog, runlog, safety, standin
from medialib.lib.standin import Change

__all__ = ["Plan", "is_plan", "write", "read", "draw_up", "carry_out",
           "list_for"]

_FIRST = "# Layout plan of "
_ARROW = "    -> "
_DELETED = "(delete)"


class Plan(NamedTuple):
    """A plan read back: the folder it is of, its changes, and the lines
    that could not be read."""

    root: str
    changes: list[Change]
    unread: list[str]


def _written(path: str) -> str:
    """A path that a line of the list cannot take for anything else."""
    return "./" + path if path[:1] in ("#", " ", ".", "(") else path


def _plain(path: str) -> str:
    folder = path.endswith("/")
    path = os.path.normpath(path)
    return path + os.sep if folder else path


def write(path: str, root: str, changes: Iterable[Change], program: str,
          left: Iterable[str] = ()) -> bool:
    """The plan of ``root`` written to ``path``; ``left`` are lines about
    what the layout does not place."""
    lines = [
        _FIRST + os.path.abspath(root),
        "# Nothing has been moved yet. Each entry is a file or folder and,",
        "# below it, where it goes: change that path, take an entry out to",
        "# leave its file where it is, or add one. Then carry it out with",
        "#   %s -O layout -w -i <this file> <folder>" % program,
        "# Paths are from the folder above. One ending in / is a folder, with",
        "# every file in it that has no entry of its own.",
        '# "%s" deletes. A line starting with # is a note.' % _DELETED,
        "",
    ]
    for change in changes:
        if "\n" in change.source + change.target:
            lines.append("# left out, a line break in its name: %r"
                         % change.source)
            continue
        lines.append(_written(change.source))
        lines.append(_ARROW + (_written(change.target) if change.target
                               else _DELETED))
        if change.remark:
            lines.append("    # " + " ".join(change.remark.split()))
    left = list(left)
    if left:
        lines += ["", "# Not placed, and left where they are:"]
        lines += ["#   " + line for line in left]
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8",
                  errors="surrogateescape") as handle:
            handle.write("\n".join(lines) + "\n")
    except OSError:
        return False
    return True


def _lines_of(path: str) -> list[str] | None:
    try:
        with open(path, encoding="utf-8-sig",
                  errors="surrogateescape") as handle:
            return [line.rstrip("\r") for line in handle.read().split("\n")]
    except OSError:
        return None


def is_plan(path: str) -> bool:
    """Whether the file handed to ``-i`` is a layout plan."""
    lines = _lines_of(path)
    return lines is not None and lines[0].startswith(_FIRST)


def _outside(path: str) -> bool:
    return os.path.isabs(path) or path.split(os.sep)[0] in ("..", ".") \
        or path in ("", os.sep)


def read(path: str) -> Plan | None:
    """The plan in ``path``, or None where it is none or cannot be read. An
    entry that leads out of the folder is among the lines not read."""
    lines = _lines_of(path)
    if not lines or not lines[0].startswith(_FIRST):
        return None
    changes: list[Change] = []
    unread: list[str] = []
    source = ""
    for line in lines[1:]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.lstrip().startswith("->"):
            target = line.lstrip()[2:].strip()
            if not source or not target:
                unread.append(line)
                continue
            old = _plain(source)
            new = "" if target == _DELETED else _plain(target)
            if _outside(old) or (new and _outside(new)):
                unread.append("%s -> %s" % (source, target))
            elif old != new:
                changes.append(Change(old, new))
            source = ""
        else:
            if source:
                unread.append(source)
            source = line
    if source:
        unread.append(source)
    return Plan(lines[0][len(_FIRST):], changes, unread)


def draw_up(state, root: str, lay_names: Callable, listing: str, program: str,
            *, left: Callable[[str], list[str]] | None = None,
            say=runlog.log) -> int:
    """The dry run over one folder: ``lay_names(state, root)`` run on its
    stand-in and the plan written to ``listing``. Answers how many changes it
    holds."""
    scratch = os.path.join(state.ram_root, "standin-%d" % os.getpid())
    count = 1
    while os.path.exists(scratch):
        count += 1
        scratch = os.path.join(state.ram_root,
                               "standin-%d-%d" % (os.getpid(), count))
    double = standin.build(root, scratch)
    skips, state.skips = state.skips, safety.SkipLog()
    try:
        with double.standing() as stands:
            lay_names(state, stands)
            unplaced = left(stands) if left else []
        refused = state.skips.skips
    finally:
        state.skips = skips
    unplaced += ["%s - wanted as %s, a name already taken"
                 % (double.said(source), double.said(target))
                 for source, target in refused]
    changes = double.changes()
    for change in changes:
        say("  would %s" % (
            "move %s -> %s" % (change.source, change.target) if change.target
            else "delete " + change.source))
    if not write(listing, root, changes, program, unplaced):
        say('WARNING: the plan could not be written to "%s"' % listing)
        return len(changes)
    say('%d change(s) planned for "%s", %d left as they are for want of a '
        'place - listed in "%s"' % (len(changes), root, len(unplaced), listing))
    say("Dry run: nothing was moved. Edit the list if need be, then carry it "
        'out with -O layout -w -i "%s" - or pass -w alone to lay the folder '
        "out by the rules." % listing)
    return len(changes)


def carry_out(root: str, plan: Plan, skips, *, log=runlog.log) -> int:
    """The plan's changes made under ``root``, whichever order they have to
    be made in; what is missing, or whose name is taken, is said and left.
    Answers how many were made."""
    pending: list[Change] = []
    for change in plan.changes:
        if os.path.lexists(os.path.join(root, change.source.rstrip(os.sep))):
            pending.append(change)
        else:
            log("WARNING: not there any more, passed over: " + change.source)
    done = 0
    touched: set[str] = set()
    # Files before the folders they are in, so an entry still finds its file
    # where the list says it is.
    pending.sort(key=lambda change: (-change.source.rstrip(os.sep).count(os.sep),
                                     change.source.endswith(os.sep)))
    while pending:
        waiting: list[Change] = []
        merged = False
        sources = {os.path.normpath(change.source) for change in pending}
        for change in pending:
            source = os.path.join(root, change.source.rstrip(os.sep))
            if not change.target:
                if os.path.isdir(source) and not os.path.islink(source):
                    log("WARNING: a folder is not deleted, only files are: "
                        + change.source)
                    continue
                safety.remove_quietly(source)
                done += not os.path.lexists(source)
                touched.add(os.path.dirname(source))
                continue
            target = os.path.join(root, change.target.rstrip(os.sep))
            if os.path.lexists(target) \
                    and os.path.normpath(change.target) in sources \
                    and os.path.normpath(change.target) \
                    != os.path.normpath(change.source):
                waiting.append(change)
                continue
            if os.path.isdir(source) and not os.path.islink(source) \
                    and os.path.isdir(target) \
                    and not os.path.samefile(source, target):
                # Its other files made the folder already: what is left goes
                # in beside them.
                waiting += [Change(os.path.join(change.source, name),
                                   os.path.join(change.target, name))
                            for name in sorted(os.listdir(source))]
                merged = True
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if safety.safe_rename(source, target, skips):
                done += 1
                phaselog.worked()
                touched.add(os.path.dirname(source))
        if not merged and len(waiting) == len(pending):
            # Names that change places: one steps aside for the others.
            first = waiting[0]
            aside = first.source.rstrip(os.sep) + ".moving"
            if not safety.safe_rename(
                    os.path.join(root, first.source.rstrip(os.sep)),
                    os.path.join(root, aside), skips):
                for change in waiting:
                    skips.record(change.source, change.target)
                break
            waiting[0] = Change(aside, first.target)
        pending = waiting
    for folder in sorted(touched, key=len, reverse=True):
        # The folders the moves left empty, up to the root.
        while folder.startswith(root.rstrip(os.sep) + os.sep):
            try:
                os.rmdir(folder)
            except OSError:
                break
            folder = os.path.dirname(folder)
    return done


def list_for(script_dir: str, pattern: str, name: str) -> str:
    """Where the plan of the folder called ``name`` is written."""
    return commands.logs_file(script_dir, pattern % name)
