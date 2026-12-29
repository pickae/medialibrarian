"""The names of numbered chapters, heard where each of them starts.

A recording whose chapters are "Chapter 12" and "Chapter 13" often says what they
are called: the reader announces the chapter, and then the text begins. The first
seconds of every such chapter are cut out and transcribed, a
model says what is announced as a name, and a name is taken only where its words
were heard (:func:`borne_out`).

The number stays in front, as in "Chapter 12: The Ferry". What all titles announce
is cut off afterwards, with the rest of :mod:`medialib.lib.chapterimprove`.
"""

from __future__ import annotations

import bisect
import difflib
import itertools
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

from medialib.lib import (
    aichapters,
    aicontents,
    aititles,
    chapterimprove,
    chapters,
    chaptertitles,
    instructions,
    llmclient,
    llmroster,
    ramscratch,
    runlog,
    safety,
    toolcapture,
    tooldeps,
)

__all__ = ["SYSTEM", "borne_out", "heard", "listen", "named_rows"]

# Fewer numbered chapters than this are left as they are.
MIN_CHAPTERS = 2

# How much of a chapter's beginning is listened to, in seconds: an announcement may
# come after music or after the name of the book. It is what whisper hears at a
# time, and twice the work from a second more.
_OPENING_SECONDS = 30

# What whisper hears: 16-bit mono at this rate.
_RATE = 16000

# How far before a chapter the listening begins, in ms: a mark can come a moment late,
# and in a transcript of the whole recording an announcement can belong to the line
# before it.
_BEFORE_MS = 3000

# How many chapters one request is about.
_AT_ONCE = 30

SYSTEM = """You are given chapters of one recording, in any language, whose \
titles only give their number. With each is what is heard where it starts, \
written down by speech recognition.

The numbers often stand for the real chapters of a book, or for episodes, and the \
reader often says the name before the text begins, as in "Chapter four. The ferry \
at night. It was late when they reached the pier": the name is "The Ferry at \
Night". Find the names that are read out.

- Give the name alone, without the word for its kind, its number, or the name of \
the book, the part, the author or the reader.
- Write it as a printed table of contents would, in the language it is read in. \
Put right the spelling, capitals and punctuation of the speech recognition, but \
keep every word that is said, and add none.
- In older books the name can be a whole sentence on what happens, as in "In which \
the captain loses his hat". It is the name all the same.
- The end of the chapter before may be heard first. It is not part of the name.
- The name ends where the text begins. The first sentence of the text is not a \
name. Neither is a date, a greeting or a place that belongs to the text, nor a \
motto, a proverb or a quotation that the chapter opens with.
- Many books number their chapters and name none. Leave out every chapter where no \
name is said or where you are not sure.
- Go by what is heard alone, never by what you know of the work.

Answer with JSON only: {"titles": [{"id": 3, "title": "<the name>"}, ...]}, or \
{"titles": []} when none is read out."""

# How much of a name and of what was heard is the same where they are one, of 1.
_ALIKE = 0.85

_WORD = re.compile(r"[^\W_]+")

# So many words are enough to know the source of a motto by, and so many chapters
# in which they follow what was taken for the name, which is half of them at least.
_SOURCE_WORDS = 3
_MIN_QUOTED = 3


def _after(name: str, said: str) -> list[str] | None:
    """The words that follow ``name`` in what was ``said``, None where it was not
    heard, all of it and in one go. The two are compared letter by letter, since
    whisper splits and spells names its own way."""
    wanted = "".join(_WORD.findall(name.casefold()))
    words = _WORD.findall(said.casefold())
    best, end = 0.0, 0
    for start in range(len(words) if wanted else 0):
        run = ""
        for at, word in enumerate(words[start:], start + 1):
            run += word
            if len(run) > len(wanted) / _ALIKE:
                break
            alike = difflib.SequenceMatcher(None, wanted, run, False).ratio()
            if alike > best:
                best, end = alike, at
    return words[end:] if best >= _ALIKE else None


def borne_out(name: str, said: str) -> bool:
    """Whether ``name`` was heard."""
    return _after(name, said) is not None


def _transcribed(source: str, spans: Sequence[tuple[int, int]],
                 script_dir: str) -> list[str]:
    """What is heard at the start of each of ``spans``, (start, end) in ms. Each is a file of its
    own: in one file whisper takes the first words of one for the last of the one
    before."""
    scratch, _on_disk, status = ramscratch.ram_scratch_dir_for(
        str(len(spans) * _OPENING_SECONDS * _RATE * 2), "chapterOpenings")
    if status != 0 or not scratch:
        return []
    ramscratch.add_exit_cleanup([scratch])
    stage, made = os.path.join(scratch, "stage"), os.path.join(scratch, "made")
    names = ["%05d" % index for index in range(len(spans))]

    def cut(name: str, span: tuple[int, int]) -> tuple[str, str]:
        safety.exit_if_aborted()
        start = max(0, span[0] - _BEFORE_MS)
        path = os.path.join(scratch, name + ".wav")
        toolcapture.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y",
             "-ss", "%.3f" % (start / 1000), "-i", source,
             "-t", "%.3f" % min(_OPENING_SECONDS, (span[1] - start) / 1000),
             "-map", "0:a:0", "-ac", "1", "-ar", "%d" % _RATE, path], report=False)
        return name + ".wav", path

    try:
        os.makedirs(stage)
        os.makedirs(made)
        # Opening a recording of hundreds of hours takes seconds.
        with ThreadPoolExecutor(min(8, runlog.cpu_count())) as pool:
            clips = [clip for clip in pool.map(cut, names, spans)
                     if os.path.isfile(clip[1])]
        if clips:
            aichapters.transcribe(clips, stage, made, script_dir)
        texts = []
        for name in names:
            path = aichapters.find_transcript(os.path.join(made, name))
            texts.append(" ".join(cue.text for cue in aichapters.read_transcript(path))
                         if path else "")
        return texts
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _from_transcript(path: str, spans: Sequence[tuple[int, int]]) -> list[str]:
    """The same from a transcript of the whole recording."""
    cues = aichapters.read_transcript(path)
    ends = [cue.end for cue in cues]
    said = []
    for start, end in spans:
        first = bisect.bisect_right(ends, start - _BEFORE_MS)
        until = min(end, start - _BEFORE_MS + _OPENING_SECONDS * 1000)
        words = []
        for cue in itertools.islice(cues, first, None):
            if cue.start >= until:
                break
            words.append(cue.text)
        said.append(" ".join(words))
    return said


def heard(titles: Sequence[str], openings: Sequence[str], about: str,
          ask: Callable[[str, str], str]) -> list[str]:
    """The name read out in each of ``openings``, "" where none is. ``ask`` sends a
    system prompt and a request."""
    names = [""] * len(titles)
    system = instructions.after(SYSTEM, llmroster.CHAPTER_TITLES)
    for first in range(0, len(titles), _AT_ONCE):
        asked = [index for index in range(first, min(first + _AT_ONCE, len(titles)))
                 if openings[index].strip()]
        if not asked:
            continue
        found = llmclient.longest_json(ask(system, "%sThe chapters:\n%s\n" % (
            "The work: %s\n" % about if about else "",
            "\n".join('[%d] %s\n    heard: "%s"' % (
                index + 1, titles[index], " ".join(openings[index].split()))
                for index in asked))) or "")
        if isinstance(found, dict):
            found = found.get("titles")
        for entry in found if isinstance(found, list) else ():
            if not isinstance(entry, dict):
                continue
            number = re.fullmatch(r"\W*(\d+)\W*", str(entry.get("id")))
            index = int(number.group(1)) - 1 if number else -1
            name = chaptertitles.clean(entry.get("title"),
                                       chapterimprove.MAX_TITLE_CHARS)
            if index in asked and not aicontents.says_nothing(name) \
                    and borne_out(name, openings[index]):
                names[index] = name
    return chaptertitles.calmed(names)


def _unquoted(names: Sequence[str], openings: Sequence[str]) -> list[str]:
    """``names`` without the mottoes: after those the reader says where they are
    from, so the same words follow most of them, and never the text."""
    follows = [tuple((_after(name, said) or [])[:_SOURCE_WORDS]) if name else ()
               for name, said in zip(names, openings, strict=True)]
    often = Counter(words for words in follows if len(words) == _SOURCE_WORDS)
    enough = max(_MIN_QUOTED, sum(map(bool, names)) / 2)
    return ["" if often[words] >= enough else name
            for name, words in zip(names, follows, strict=True)]


def _believed(names: Sequence[str]) -> bool:
    """Whether what the chapters of one work seem to say, "" where that is nothing,
    are their names. A work names its chapters or it does not: where only a few say
    one, it is the first sentence of the text that was taken for it."""
    return sum(map(bool, names)) * 2 >= len(names)


def listen(rows: Sequence[str], source: str, transcript: str = "",
           script_dir: str = "") -> dict[int, str]:
    """What is heard at the start of each chapter of ``rows`` that is only numbered,
    by its place in the list: from the ``transcript`` of ``source`` where there is
    one, else its openings are transcribed. Empty where there is nothing to hear.

    Whisper takes the GPU for this, so it is no work to do while a model is held."""
    marks = chapters._row_chapters(rows)
    numbered = [index for index, (_start, title) in enumerate(marks) if aicontents.bare(title)]
    if len(numbered) < MIN_CHAPTERS or not aititles.enabled():
        return {}
    ends = [start for start, _title in marks[1:]] + [chapters.duration_ms(source)]
    spans = [(marks[index][0], ends[index]) for index in numbered]
    if not transcript and not all(map(
            tooldeps.tool_present, tooldeps.command_tools("transcribe-audio"))):
        runlog.detail("    Chapter names not listened for: transcribe-audio lacks a tool")
        return {}
    runlog.log("    %d chapters are only numbered: listening for their names"
               % len(numbered))
    openings = _from_transcript(transcript, spans) if transcript \
        else _transcribed(source, spans, script_dir)
    found = {index: said for index, said in zip(numbered, openings, strict=False)
             if said.strip()}
    if not found:
        runlog.warn("Nothing could be heard where the chapters of %s start, so they get "
                    "no names from there" % os.path.basename(source))
    return found


def named_rows(rows: Sequence[str], openings: Mapping[int, str], about: str = "", *,
               ask: Callable[[str, str], str]) -> list[str]:
    """``rows`` with the names that are read out in ``openings`` (:func:`listen`).
    ``ask`` sends a system prompt and a request."""
    if not openings:
        return list(rows)
    titles = [title for _start, title in chapters._row_chapters(rows)]
    count = 0
    # One work at a time: whether it names its chapters shows in all of them.
    for work in aicontents.works(list(titles)):
        places = [at for at in work if at in openings]
        said = [openings[at] for at in places]
        names = _unquoted(heard([titles[at] for at in places], said, about, ask), said)
        if not _believed(names):
            runlog.detail("    Not taken for names, since most chapters around them "
                          "say none: %s" % "; ".join(filter(None, names)))
            continue
        for at, name in zip(places, names, strict=True):
            if name:
                titles[at] = "%s: %s" % (titles[at], name)
                runlog.detail("    Heard: %s" % titles[at])
        count += sum(map(bool, names))
    runlog.log("    %d of them say their name" % count)
    return aicontents.renamed(rows, titles)
