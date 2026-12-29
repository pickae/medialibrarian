"""Chapter marks for a recording of speech, worked out by a language model from
a timestamped transcript.

The model never writes a timestamp. Every line it is shown carries an id, it
answers with ids, and each id is turned back into the time the transcript
gives for it - so a mark can be misplaced by a judgement, but never by a
number the model invented or rounded.

The work is done in three passes, so that the chapters are a division of the
whole recording rather than a run of local guesses:

  outline   the whole transcript, read at once, as passages of
            :data:`PASSAGE_SECONDS` or so: the overall arc, a summary, and
            every chapter's start and title. A transcript too long for the
            model's window is summarised a window at a time first, and the
            outline is drawn from those summaries - so it still sees the whole
            recording, only at a coarser grain.
  refine    each chapter start looked at again, line by line, in the
            transcript around it, with the whole outline beside it: moved to
            the line where the new topic really begins, its title corrected
            where what is said there does not fit it, or dropped when it is
            not a change of topic after all.
  review    the list read once as a whole, without the transcript: which of two
            starts too close together stays, and titles that agree with one
            another (:mod:`medialib.lib.chapterreview`).

The transcript is whatever a speech recogniser wrote, in any of the formats
:data:`TRANSCRIPT_SUFFIXES` lists, and the model is whatever
:mod:`medialib.lib.llmclient` is set up to ask.
"""

from __future__ import annotations

import contextlib
import difflib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import NamedTuple, TypeVar

from medialib import commands
from medialib.lib import (
    chapterimprove,
    chapterreview,
    chaptertitles,
    console,
    cuechapters,
    cuetimes,
    llmclient,
    llmroster,
    modelmeter,
    runcontext,
    runlog,
    safety,
    transcriptwindow,
)
from medialib.lib import instructions as run_instructions

__all__ = ["TRANSCRIPT_SUFFIXES", "Cue", "read_transcript", "cues_of", "find_transcript",
           "Passage", "passages", "generate", "PHASES", "Meter", "chapter_rows", "time_label",
           "DEFAULT_MIN_MINUTES", "DEFAULT_TYPICAL_MINUTES", "span_label", "transcribe", "as_ready",
           "model"]

# The transcript formats read, in the order a folder holding several of them is
# looked through: the two subtitle formats every recogniser can write,
# whisper's own two, then timed lyrics.
TRANSCRIPT_SUFFIXES = (".srt", ".vtt", ".tsv", ".json", ".lrc")

# How long a passage - one line of the outline's input - runs at least. Long
# enough that a three-hour recording is a few hundred lines, short enough that
# a chapter start lands within one passage of the real one before the refine
# pass places it exactly.
PASSAGE_SECONDS = 20

# The shortest chapter, and the length the model is steered towards, in
# minutes, unless the caller says otherwise.
DEFAULT_MIN_MINUTES = 2
# In a recording of several episodes, how short the opening of one may be, in
# minutes, where the caller did not say.
OPENING_MINUTES = 0.25
DEFAULT_TYPICAL_MINUTES = 8

# How many passages either side of a chapter start the refine pass reads,
# line by line.
REFINE_PASSAGES = 3

# The most times a transcript is summarised before the outline is drawn. Each
# time cuts it to a small fraction, so this is never reached in practice; it
# is here so a model that answers with summaries as long as what it read
# cannot loop.
MAX_SUMMARY_LEVELS = 4

# Before a chapter's first word, the mark is placed into the pause before it
# by up to this much, so a player jumping to it does not clip the first
# syllable.
LEAD_MS = 500

# The longest title kept.
MAX_TITLE = 100

_MS_PER_SECOND = 1000
_MS_PER_MINUTE = 60 * _MS_PER_SECOND


@dataclass(frozen=True)
class Cue:
    """One timed line of a transcript."""

    start: int
    end: int
    text: str


# --- reading a transcript ---------------------------------------------------

def _read_subtitles(text: str) -> list[Cue]:
    """SRT and WebVTT alike: a timing line, then the text up to a blank line."""
    cues: list[Cue] = []
    lines = text.replace("\r", "").split("\n")
    at = 0
    while at < len(lines):
        timing = cuetimes.CUE_TIMING.search(lines[at])
        at += 1
        if not timing:
            continue
        parts = timing.groups()
        words = []
        while at < len(lines) and lines[at].strip():
            words.append(cuetimes.MARKUP.sub("", lines[at]).strip())
            at += 1
        cues.append(Cue(cuetimes.ms(*parts[:4]), cuetimes.ms(*parts[4:]),
                        " ".join(word for word in words if word)))
    return cues


def _read_tsv(text: str) -> list[Cue]:
    """whisper's tsv: start and end in milliseconds, then the text."""
    cues = []
    for line in text.replace("\r", "").split("\n"):
        fields = line.split("\t", 2)
        if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
            cues.append(Cue(int(fields[0]), int(fields[1]), fields[2].strip()))
    return cues


def _read_json(text: str) -> list[Cue]:
    """whisper's json, which OpenAI-style transcription APIs answer with too:
    ``segments``, each with a start and end in seconds and its text."""
    try:
        document = json.loads(text)
    except ValueError:
        return []
    segments = document.get("segments") if isinstance(document, dict) else None
    cues = []
    for segment in segments or []:
        try:
            start = round(float(segment["start"]) * _MS_PER_SECOND)
            end = round(float(segment["end"]) * _MS_PER_SECOND)
        except (KeyError, TypeError, ValueError):
            continue
        cues.append(Cue(start, end, str(segment.get("text", "")).strip()))
    return cues


def _read_lrc(text: str) -> list[Cue]:
    """An LRC file as cues, each ending where the next one starts."""
    timed = []
    for line in text.replace("\r", "").split("\n"):
        match = cuetimes.LRC_LINE.match(line.strip())
        if match and match.group(4).strip():
            fraction = (match.group(3) or "0").ljust(3, "0")[:3]
            start = (int(match.group(1)) * 60 + int(match.group(2))) * 1000 \
                + int(fraction)
            timed.append((start, match.group(4).strip()))
    timed.sort()
    return [Cue(start, timed[index + 1][0] if index + 1 < len(timed)
                           else start + 5000, text)
            for index, (start, text) in enumerate(timed)]


def read_transcript(path: str) -> list[Cue]:
    """The cues of a transcript in one of :data:`TRANSCRIPT_SUFFIXES`, in time
    order and without the empty ones. Empty for a format this does not read or
    a file it cannot."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read().lstrip("﻿")
    except OSError:
        return []
    return cues_of(text, os.path.splitext(path)[1].lower())


def cues_of(text: str, suffix: str) -> list[Cue]:
    """The cues of a transcript's ``text`` in the format ``suffix`` names - SRT
    or WebVTT for any it does not - in time order and without the empty ones."""
    reader = {".tsv": _read_tsv, ".json": _read_json,
              ".lrc": _read_lrc}.get(suffix, _read_subtitles)
    cues = [cue for cue in reader(text) if cue.text]
    return sorted(cues, key=lambda cue: cue.start)


def find_transcript(stem: str) -> str:
    """The transcript beside ``stem`` - a path without its extension - in the
    first format there is one in, or "" when there is none."""
    for suffix in TRANSCRIPT_SUFFIXES:
        if os.path.isfile(stem + suffix) and os.path.getsize(stem + suffix) > 0:
            return stem + suffix
    return ""


# --- passages ---------------------------------------------------------------

@dataclass(frozen=True)
class Passage:
    """The cues ``first`` up to ``last``, inclusive, as one line."""

    first: int
    last: int
    start: int
    text: str


def passages(cues: Sequence[Cue], seconds: int = PASSAGE_SECONDS) -> list[Passage]:
    """The cues grouped into passages of at least ``seconds``, cut only between
    cues."""
    found: list[Passage] = []
    first = 0
    for index, cue in enumerate(cues):
        last = index == len(cues) - 1
        if last or cue.end - cues[first].start >= seconds * _MS_PER_SECOND:
            found.append(Passage(first, index, cues[first].start, " ".join(
                c.text for c in cues[first:index + 1])))
            first = index + 1
    return found


def span_label(minutes: float) -> str:
    """A length the way the model is told it: 2 minutes, 1 minute, 30 seconds,
    1.5 minutes."""
    if minutes < 1:
        seconds = max(1, round(minutes * 60))
        return "%d second%s" % (seconds, "" if seconds == 1 else "s")
    if minutes == 1:
        return "1 minute"
    return "%s minutes" % ("%d" % minutes if minutes == int(minutes)
                           else ("%.2f" % minutes).rstrip("0"))


def time_label(ms: int) -> str:
    """H:MM:SS, the way the model is shown a time."""
    seconds = max(ms, 0) // _MS_PER_SECOND
    return "%d:%02d:%02d" % (seconds // 3600, seconds // 60 % 60, seconds % 60)


# --- the model's answers ----------------------------------------------------

_SYSTEM = (
    "You divide recordings of speech - podcasts, interviews, lectures, "
    "audiobooks, talks - into chapters for a media player's chapter list. You "
    "are given a timestamped transcript in which every line has an id, and you "
    "answer with JSON only, naming lines by their ids.")

_TITLE_RULES = (
    "Titles are 2 to 8 words, specific to what is said (names, subjects, the "
    "question discussed), in the language that is spoken in the recording, "
    "with no chapter number, no word \"Chapter\" and no quotation marks. Leave out "
    "what every title would share - the show's name, its format - and say what "
    "sets this chapter apart. A greeting, a sponsor read or a sign-off may be "
    "titled as what it is.")


def model(program: str, say: Callable[[str], None] = runlog.log):
    """The model the roster gives ``program`` for chapters, following the run's
    instructions where it has any, which is then said; None when none is set
    up, which has been said."""
    text = run_instructions.given()
    task = llmroster.chapters_task(text)
    llm = llmroster.require(program, task)
    if llm is None:
        return None
    run_instructions.announce([task], say)
    return llm.following(text)


def _asked(instructions: str, what: str) -> str:
    """The user's own instructions as a paragraph of a prompt, ahead of the
    answer's form, or nothing when there are none. ``what`` says what this
    request is to do with them."""
    if not instructions.strip():
        return ""
    return ("The person these chapters are for asks for this as well. It was "
            "given for the whole run and may also concern other steps: follow "
            "what concerns the chapters and ignore the rest. %s Where "
            "it differs from the guidance above, it goes first; the answer's "
            "JSON form and the ids stay as asked.\n<<<\n%s\n>>>\n\n"
            % (what, instructions.strip()))


_FOR_SUMMARIES = ("The chapters are drawn from these summaries later, so keep in "
                  "them whatever it needs.")
_FOR_CHAPTERS = "Follow it in dividing the recording and in the titles."
_FOR_REFINE = "Follow it in placing this start and in its title."
_FOR_REVIEW = "Follow it in settling the list and its titles."


@dataclass
class _Line:
    """One line of what the outline is drawn from: a passage, or a summary of
    several, and the passage it starts at."""

    passage: int
    start: int
    text: str


def _render(lines: Sequence[_Line], prefix: str = "P") -> str:
    return "\n".join("[%s%d %s] %s" % (prefix, line.passage + 1,
                                        time_label(line.start), line.text)
                     for line in lines)


def _cost(line: _Line) -> int:
    """What a line costs in tokens, with its id and its time."""
    return transcriptwindow.tokens(line.text) + 6


def _passage_id(value, count: int) -> int | None:
    """The passage index an answer's id names, or None for one that names
    none of them."""
    match = re.fullmatch(r"\s*P?(\d+)\s*", str(value), re.IGNORECASE)
    if not match:
        return None
    index = int(match.group(1)) - 1
    return index if 0 <= index < count else None


def _ask_json(llm, prompt: str, wanted: str, log,
              tally: llmclient.Tally | None = None) -> dict | None:
    """The model's answer as a dict holding ``wanted``, asked again once when
    the first answer is not one. None when neither was, or the run is being
    stopped. Each request is counted into ``tally``."""
    for attempt in range(2):
        if safety.abort_requested():
            return None
        try:
            answer = llmclient.longest_json(llm.ask(_SYSTEM, prompt, tally))
        except llmclient.LlmError as error:
            log("    the model gave no answer: %s" % error)
            return None
        if isinstance(answer, list) and wanted in ("chapters", "sections"):
            answer = {wanted: answer}
        if isinstance(answer, dict) and wanted in answer:
            return answer
        if not attempt:
            log("    the model's answer was not the JSON asked for, asking again")
    return None


def _summarise(lines: Sequence[_Line], llm, duration: int, count: int,
               log, instructions: str = "",
               tally: llmclient.Tally | None = None) -> list[_Line]:
    """The lines summarised a window at a time, one summary per stretch on a
    single topic. A window the model gives no usable answer for is kept as a
    single line holding the start of its text, so the outline still knows the
    stretch is there."""
    windows = transcriptwindow.windows(
        lines, transcriptwindow.budget(llm.context_tokens), _cost)
    per_window = max(2, round(count / len(windows) * 2))
    log("    the transcript is longer than the model's window: summarising it "
        "in %d parts first" % len(windows))

    def one(numbered):
        number, window = numbered
        prompt = (
            "Below is part %d of %d of the transcript of a recording that runs "
            "%s in all; this part covers %s to %s. Each line is a passage: its "
            "id, the time it starts, and what is said.\n\n"
            "List the topics this part goes through, in order, as sections: "
            "where each section starts (a passage id) and two or three sentences "
            "on what is said in it, with the names and subjects that come up. "
            "Start a new section wherever the topic clearly changes - about %d "
            "sections for this part, fewer if it stays on one subject. The first "
            "section starts at %s.\n\n%s"
            'Answer with JSON only: {"sections": [{"start": "<passage id>", '
            '"summary": "<what is said>"}, ...]}\n\nTranscript:\n%s\n'
            % (number + 1, len(windows), time_label(duration),
               time_label(window[0].start),
               time_label(window[-1].start), per_window,
               "P%d" % (window[0].passage + 1),
               _asked(instructions, _FOR_SUMMARIES), _render(window)))
        answer = _ask_json(llm, prompt, "sections", log, tally)
        by_passage = {line.passage: line for line in window}
        found = []
        for section in (answer or {}).get("sections") or []:
            if not isinstance(section, dict):
                continue
            index = _passage_id(section.get("start"), 1 << 30)
            summary = str(section.get("summary") or "").strip()
            if index is not None and index in by_passage and summary:
                found.append(_Line(index, by_passage[index].start, summary))
        if not found:
            first = window[0]
            return [_Line(first.passage, first.start,
                          " ".join(line.text for line in window)[:600])]
        found.sort(key=lambda line: line.passage)
        if found[0].passage != window[0].passage:
            found[0] = _Line(window[0].passage, window[0].start, found[0].text)
        return found

    parts = llmclient.at_once(list(enumerate(windows)), one, llm.lanes())
    return [line for part in parts for line in part]


_KINDS = ("opening", "segment", "closing")
# How much of an episode is read for its opening.
_OPENING_PASSAGES = 8


@dataclass
class _Mark:
    """A chapter of the outline: the passage it starts at, and what it is to the
    episode or part it is in, one of :data:`_KINDS`."""

    passage: int
    title: str
    kind: str = "segment"


class _Chosen(NamedTuple):
    """A chapter start after the second look: its cue, its title and the one the
    outline gave it."""

    cue: int
    title: str
    first: str
    opens: bool = False


def _outline(lines: Sequence[_Line], summarised: bool, total: int, llm,
             duration: int, typical_minutes: int, min_minutes: float | None,
             log, instructions: str = "",
             tally: llmclient.Tally | None = None) -> tuple[str, list[_Mark]] | None:
    """The first pass: the whole recording divided at once. None when the
    model gave no usable outline."""
    shortest = "No chapter shorter than %s" % span_label(_shortest(min_minutes))
    if min_minutes is None:
        shortest += ", except the opening of an episode or part (see below)"
    what = ("a section of the recording, already summarised: its id, the time "
            "it starts, and what is said in it"
            if summarised else
            "a passage: its id, the time it starts, and what is said")
    prompt = (
        "Below is the transcript of a recording that runs %s. Each line is %s.\n\n"
        "Divide the whole recording into chapters, the way a careful editor "
        "would for a chapter list:\n"
        "- Read all of it first and think about it as a whole: its overall arc, "
        "recurring segments, and where the big transitions are.\n"
        "- A chapter starts where the recording turns to a new topic, segment or "
        "story - not at every change of speaker or every new question.\n"
        "- Let the content decide how many. As a rough guide a chapter runs "
        "about %d minutes, but where the recording has more real segments than "
        "that, each still gets its own chapter, and where it stays on one subject "
        "longer, so does the chapter. %s.\n"
        "- A recording can be nested - several episodes or programmes in a row, "
        "each with its own segments, or parts made of chapters. Then give one flat "
        "list, with every episode or part divided the same way, the first and the "
        "last included: a chapter for its opening, and one for each of its main "
        "segments, the first of them too.\n"
        "  - The opening is the greeting, the introductions and the like, up to "
        "where the first segment is announced. It is a chapter of its own even "
        "where it is short.\n"
        "  - The first segment is never part of the opening: it starts where it is "
        "announced, and has a chapter of its own like the others.\n"
        "  - Results, credits and goodbyes at its end are its closing.\n"
        "  - Never let a chapter run across the start of an episode or part, and never "
        "merge two of its segments into one. One that comes twice is divided "
        "again like any other.\n"
        "- Where every segment is one speaker's on a subject, each title names both "
        "the speaker and the subject. Use the name that is said, and the first name "
        "alone where no more of it is: never add one from what you know.\n"
        "- The first chapter starts at %s.\n"
        "- %s\n\n%s"
        'Answer with JSON only: {"summary": "<two or three sentences on what the '
        'whole recording is about>", "chapters": [{"start": "<line id>", '
        '"title": "<title>", "kind": "<opening, segment or closing>"}, ...]}. In a recording '
        'that is not nested every chapter is a "segment".'
        '\n\nTranscript:\n%s\n'
        % (time_label(duration), what, typical_minutes, shortest,
           "P%d" % (lines[0].passage + 1), _TITLE_RULES,
           _asked(instructions, _FOR_CHAPTERS), _render(lines)))
    answer = _ask_json(llm, prompt, "chapters", log, tally)
    if answer is None:
        return None
    marks: dict[int, _Mark] = {}
    for chapter in answer.get("chapters") or []:
        if not isinstance(chapter, dict):
            continue
        index = _passage_id(chapter.get("start"), total)
        title = clean_title(chapter.get("title"))
        if index is not None and title and index not in marks:
            kind = str(chapter.get("kind")).strip().lower()
            marks[index] = _Mark(index, title, kind if kind in _KINDS else "segment")
    known = [line.passage for line in lines]
    kept = sorted((mark for mark in marks.values() if known[0] <= mark.passage),
                  key=lambda mark: mark.passage)
    if not kept:
        return None
    kept[0].passage = known[0]
    return str(answer.get("summary") or "").strip(), kept


def _whole(value) -> int | None:
    """The whole number an answer gave, None for anything else."""
    match = re.fullmatch(r"\s*(\d{1,4})\s*", str(value))
    return int(match.group(1)) if match else None


class _Said:
    """The words of a recording, to tell a name that is said in it from one the
    model adds of its own knowledge."""

    def __init__(self, found: Sequence[Passage]) -> None:
        self.words = {word for passage in found for word in
                      re.findall(r"[^\W\d_]+", passage.text.casefold())}

    def _heard(self, word: str) -> bool:
        # A recogniser's spelling of a name is no more than a guess.
        word = word.casefold()
        return word in self.words or bool(
            difflib.get_close_matches(word, self.words, 1, 0.8))

    @staticmethod
    def _speaker(title: str) -> re.Match | None:
        """The two capitalised words a title opens with, before a colon or
        another word that is not capitalised."""
        match = re.match(r"([^\W\d_]+) ([^\W\d_]+)(?=:| [^\W\d_A-Z]| - )", title)
        return match if match and all(
            word[0].isupper() for word in match.groups()) else None

    def adds_to(self, title: str) -> bool:
        """Whether ``title`` opens with a name nobody says."""
        match = self._speaker(title)
        return match is not None and not all(map(self._heard, match.groups()))

    def only(self, title: str) -> str:
        """``title`` with the first name alone where nobody says the surname."""
        match = self._speaker(title)
        if match is None or not self._heard(match[1]) or self._heard(match[2]):
            return title
        return match[1] + title[match.end():]


def _episode_starts(marks: Sequence[_Mark]) -> list[int]:
    """Which of the outline's marks begin one of several episodes or parts, by
    index: every opening, and in a recording with several closings what follows
    one. None in a recording that is one."""
    closed = sum(mark.kind == "closing" for mark in marks) > 1
    starts = [index for index, mark in enumerate(marks) if mark.kind == "opening"
              or closed and mark.kind == "segment"
              and (not index or marks[index - 1].kind == "closing")]
    return starts if 1 < len(starts) < len(marks) else []


def _with_openings(marks: Sequence[_Mark], found: Sequence[Passage], llm, log,
                   tally: llmclient.Tally | None = None) -> list[_Mark]:
    """The outline with the opening of every episode a chapter of its own, and
    all of them titled alike, "Episode 2" or "Episode 2: Its name".

    Asked for apart, from the start of each episode alone: a title written among
    those of the segments says who takes part, or that it is an introduction,
    and an outline may have the first segment in the opening. They are counted
    unless the numbers they are announced with run on. Without an answer the
    outline stays as it is."""
    starts = _episode_starts(marks)
    if not starts:
        return list(marks)

    def beginning(index: int) -> str:
        first = marks[index].passage
        return " ".join("[P%d] %s" % (at + 1, found[at].text) for at in range(
            first, min(first + _OPENING_PASSAGES, len(found))))

    prompt = (
        "A recording holds %d episodes or parts, one after the other. Below is how "
        "each of them begins, in passages that each have an id: first a greeting, "
        "introductions or rules, as a rule, and then the turn to its first segment.\n\n"
        'Answer with JSON only: {"word": "<what one of them is called, in the '
        'language spoken: Episode, Part, Lecture, ...>", "openings": [{"id": '
        '"<id of the passage it begins with>", "number": <the number it is '
        'announced with, or null>, "name": "<the name of its own it is announced '
        'with, or null>", "turns_to_first_segment": "<id of the passage in which '
        'the first speaker or subject is announced, after all that>"}, ...]}. A '
        "name is one that is said there and that only this one has, as a holiday "
        "special or a book's part may: not the name of the show, nor who takes "
        "part.\n\n%s\n"
        % (len(starts), "\n\n".join(beginning(index) for index in starts)))
    answer = _ask_json(llm, prompt, "openings", log, tally) or {}
    word = clean_title(answer.get("word"))
    if not word:
        return list(marks)
    said: dict[int, dict] = {}
    for entry in answer.get("openings") or []:
        passage = _passage_id(entry.get("id"), len(found)) \
            if isinstance(entry, dict) else None
        if passage is not None:
            said.setdefault(passage, entry)
    told = [said.get(marks[index].passage, {}) for index in starts]
    given = [number for entry in told
             if (number := _whole(entry.get("number"))) is not None]
    runs_on = len(given) == len(starts) and given == sorted(set(given))
    settled = list(marks)
    # From the last, so that what is put in moves no index still to come.
    for place, index in reversed(list(enumerate(starts))):
        mark, entry = marks[index], told[place]
        title = "%s %d" % (word, given[place] if runs_on else place + 1)
        name = clean_title(entry.get("name"))
        heard = set(re.findall(r"\w+", beginning(index).casefold()))
        if not set(re.findall(r"\w+", name.casefold())) <= heard:
            name = ""
        if name and not chapterreview.same(name, word):
            title = clean_title("%s: %s" % (title, name))
        opened = [_Mark(mark.passage, title, "opening")]
        until = mark.passage + _OPENING_PASSAGES
        if index + 1 == len(marks) or marks[index + 1].passage >= until:
            # Too long for an opening: the first segment is in it.
            first = _passage_id(entry.get("turns_to_first_segment"), len(found))
            if first is not None and mark.passage < first < until:
                opened.append(_Mark(first, mark.title))
            elif not name:
                opened[0].title = clean_title("%s: %s" % (title, mark.title))
        settled[index:index + 1] = opened
    return settled


def _settled_kinds(marks: list[_Mark], found: Sequence[Passage], end: int,
                   least: int) -> list[_Mark]:
    """The outline of a recording of several episodes without the closings
    shorter than ``least``, which are left to the segment before them. In any
    other recording every chapter is a segment."""
    openings = sum(mark.kind == "opening" for mark in marks)
    if openings < 2 or not any(mark.kind == "segment" for mark in marks):
        return [_Mark(mark.passage, mark.title) for mark in marks]
    ends = [found[mark.passage].start for mark in marks[1:]] + [end]
    return [mark for position, (mark, until) in enumerate(zip(marks, ends, strict=True))
            if not position or mark.kind != "closing"
            or until - found[mark.passage].start >= least]


def _gap_label(ms: int) -> str:
    """A distance as the model is told it: 40 seconds, 5 minutes 31 seconds."""
    seconds = max(ms, 0) // _MS_PER_SECOND
    minutes, seconds = divmod(seconds, 60)
    parts = []
    if minutes:
        parts.append("%d minute%s" % (minutes, "" if minutes == 1 else "s"))
    if seconds or not minutes:
        parts.append("%d second%s" % (seconds, "" if seconds == 1 else "s"))
    return " ".join(parts)


def _neighbour(cues: Sequence[Cue], title: str, first: int, here_start: int,
               low: int, high: int, word: str) -> str:
    """Where the chapter before or after the one being looked at starts, as
    that second look is told: at a line of the transcript it is given, or so
    far before or after the start it is looking at, outside it. ``word`` is
    "before" or "after"."""
    if low <= first <= high:
        return ("The chapter %s it, \"%s\", starts at about line L%d (%s), "
                "inside this transcript." % (
                    word, title, first + 1, time_label(cues[first].start)))
    return ("The chapter %s it, \"%s\", starts about %s %s the start of this one, "
            "outside this transcript." % (
                word, title, _gap_label(abs(cues[first].start - here_start)), word))


def _refine(cues: Sequence[Cue], found: Sequence[Passage], marks: list[_Mark],
            summary: str, llm, duration: int, log,
            instructions: str = "",
            tally: llmclient.Tally | None = None,
            said: _Said | None = None) -> list[_Chosen]:
    """The second pass: every chapter start after the first looked at again in
    the transcript around it, the first chapter on the first cue; a start the
    model answers nothing usable for stays where the outline put it."""
    listing = [(found[mark.passage].start, mark.title) for mark in marks]

    def one(position: int):
        mark = marks[position]
        here = found[mark.passage]
        opens = mark.kind == "opening"
        stays = _Chosen(here.first, mark.title, mark.title, opens)
        low = found[max(mark.passage - REFINE_PASSAGES, 0)].first
        high = found[min(mark.passage + REFINE_PASSAGES, len(found) - 1)].last
        window = "\n".join("[L%d %s] %s" % (index + 1, time_label(cues[index].start),
                                            cues[index].text)
                           for index in range(low, high + 1))
        outline = "\n".join("%s %s%s" % (time_label(start), title,
                                         "   <-- this one" if index == position else "")
                            for index, (start, title) in enumerate(listing))
        before = marks[position - 1]
        after = marks[position + 1] if position + 1 < len(marks) else None
        before_first = found[before.passage].first
        neighbours = _neighbour(cues, before.title, before_first, here.start,
                                low, high, "before")
        if before.kind == "opening":
            neighbours += (" That one is only the opening of an episode or part, up "
                           "to where this one is announced.")
        after_first = None
        if after is None:
            neighbours += " There is no chapter after it."
        else:
            after_first = found[after.passage].first
            neighbours += " " + _neighbour(cues, after.title, after_first,
                                           here.start, low, high, "after")
        prompt = (
            "A recording that runs %s is being divided into chapters.%s\n\n"
            "The chapter list so far:\n%s\n\n"
            "Below is the transcript around where the chapter \"%s\" is placed "
            "to start (%s), line by line, each with its id and start time. %s "
            "Those neighbours are settled: only this chapter's start and title "
            "are yours to decide, and its start has to come after the one before "
            "it and before the one after it.\n\n"
            "Find the line where \"%s\" really begins: the first line that "
            "belongs to it, such as the sentence that introduces the new topic "
            "or leads over to it - not a line in the middle of it. A chapter that "
            "opens an episode or part begins where that episode or part opens, "
            "not where its first segment does. If the title does not fit what is "
            "said there, give a better one, keeping an episode or part number it "
            "starts with. %s If this is not a change of topic at all, answer null "
            "as the start.\n\n%s"
            'Answer with JSON only: {"start": "<line id, or null>", '
            '"title": "<title>"}\n\nTranscript:\n%s\n'
            % (time_label(duration),
               " What it is: " + summary if summary else "",
               outline, mark.title, time_label(here.start),
               neighbours, mark.title, _TITLE_RULES,
               _asked(instructions, _FOR_REFINE), window))
        answer = _ask_json(llm, prompt, "start", log, tally)
        if answer is None:
            return stays
        title = clean_title(answer.get("title")) or mark.title
        if said is not None and (opens or said.adds_to(title)):
            title = mark.title
        start = answer.get("start")
        if chapterreview.same(title, before.title) or (
                before.kind == "opening"
                and title.casefold().startswith(before.title.split(":")[0].casefold())):
            # It found the chapter before it again.
            return stays
        if start is None or str(start).strip().lower() in ("", "null", "none"):
            return None
        match = re.fullmatch(r"\s*L?(\d+)\s*", str(start), re.IGNORECASE)
        index = int(match.group(1)) - 1 if match else -1
        floor = max(low, before_first + 1)
        ceiling = high if after_first is None else min(high, after_first - 1)
        if not floor <= index <= ceiling or (
                before.kind == "opening" and cues[index].start
                < found[before.passage].start + OPENING_MINUTES * _MS_PER_MINUTE):
            index = here.first
        return _Chosen(index, title, mark.title, opens)

    refined = llmclient.at_once(range(1, len(marks)), one, llm.lanes())
    dropped = refined.count(None)
    if dropped:
        log("    %d chapter start(s) dropped on a second look" % dropped)
    first = marks[0]
    return ([_Chosen(0, first.title, first.title, first.kind == "opening")]
            + [mark for mark in refined if mark is not None])


def clean_title(value) -> str:
    """A title as a chapter list shows it: one line, no surrounding quotes, no
    number or "Chapter n" in front, at most :data:`MAX_TITLE` characters."""
    if not isinstance(value, str):
        return ""
    return chaptertitles.clean(value, MAX_TITLE, unnumbered=True, shorten=True)


def _place(cues: Sequence[Cue], index: int) -> int:
    """Where a chapter starting on this cue is marked: into the pause before
    its first word by up to :data:`LEAD_MS`, never before the previous cue
    ends."""
    if index <= 0:
        return 0
    gap = cues[index].start - cues[index - 1].end
    return max(cues[index].start - min(LEAD_MS, max(gap, 0) // 2), 0)


def _starts(cues: Sequence[Cue], chosen: Sequence[_Chosen],
            shortest_opening: int | None = None) -> list[chapterreview.Start]:
    """The marks in time order, at their places, the first at 0. One the second
    look retitled keeps the outline's title as a note. Those that open an
    episode or part may be as short as ``shortest_opening``."""
    starts: list[chapterreview.Start] = []
    for mark in sorted(chosen, key=lambda mark: mark.cue):
        notes = ["opens an episode or part"] if mark.opens else []
        if mark.first != mark.title:
            notes.append('first draft: "%s"' % mark.first)
        starts.append(chapterreview.Start(
            _place(cues, mark.cue) if starts else 0, mark.title,
            "; ".join(notes), shortest_opening if mark.opens else None))
    return starts


# The passes the model is asked in, in the order they run.
PHASES = ("summarise", "outline", "refine", "review")


class Meter:
    """The model's work phase by phase - on one recording, or added up over
    a run: the stretches of time each phase was under way, and the requests
    it made as a :class:`modelmeter.Tally`. A phase run more than once (a
    transcript summarised in two rounds, a run of many recordings) adds up.
    Safe to time phases into from many threads.

    A phase's wall-clock, and :attr:`span` over every phase, join the
    stretches that overlap: recordings chaptered side by side count the time
    they shared once, and a pause between them - the model waiting on a
    transcript - not at all."""

    def __init__(self) -> None:
        self.spans: dict[str, modelmeter.Spans] = {}
        self.tallies: dict[str, modelmeter.Tally] = {}
        self._lock = threading.Lock()

    @property
    def wall(self) -> dict[str, float]:
        """Each phase's wall-clock seconds."""
        with self._lock:
            spans = dict(self.spans)
        return {name: phase.seconds for name, phase in spans.items()}

    @property
    def span(self) -> float:
        """The wall-clock the model was asked in, over every phase."""
        with self._lock:
            spans = list(self.spans.values())
        return modelmeter.joined(stretch for phase in spans
                                 for stretch in phase.all())

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[modelmeter.Tally]:
        """The tally to count ``name``'s requests into, the block timed as
        one stretch of its wall-clock."""
        with self._lock:
            tally = self.tallies.setdefault(name, modelmeter.Tally())
            spans = self.spans.setdefault(name, modelmeter.Spans())
        with spans.timing():
            yield tally

    def add(self, other: Meter) -> None:
        """``other``'s phases added into this one's."""
        with other._lock:
            phases = [(name, other.spans[name], other.tallies[name])
                      for name in other.spans]
        with self._lock:
            for name, spans, tally in phases:
                self.tallies.setdefault(name, modelmeter.Tally()).merge(tally)
                self.spans.setdefault(name, modelmeter.Spans()).merge(spans)

    def lines(self) -> list[str]:
        """A line per phase that asked the model and one for them all
        (:func:`modelmeter.rate_line`), the total over :attr:`span`. Empty
        when the model was never asked."""
        wall = self.wall
        with self._lock:
            phases = [(name, wall[name], self.tallies[name])
                      for name in PHASES
                      if name in wall and self.tallies[name].requests]
        if not phases:
            return []
        total = modelmeter.Tally()
        for _, _, tally in phases:
            total.merge(tally)
        return ([modelmeter.rate_line(name, seconds, tally)
                 for name, seconds, tally in phases]
                + [modelmeter.rate_line("all", self.span, total)])


def _shortest(min_minutes: float | None) -> float:
    return DEFAULT_MIN_MINUTES if min_minutes is None else min_minutes


def too_short(duration: int, min_minutes: float | None = None) -> bool:
    """Whether a recording of ``duration`` ms is too short for two chapters -
    asked before it is transcribed, since :func:`generate` would answer
    nothing for it whatever its transcript said. An unknown length (0) is
    not too short."""
    return 0 < duration < 2 * _shortest(min_minutes) * _MS_PER_MINUTE


# The longest recording divided at once, in milliseconds. The outline is one answer
# that lists every chapter, and past a day of them it is longer than what a model
# writes in one go.
STRETCH_MS = 24 * 3600 * _MS_PER_SECOND

# How far from an even share a stretch may end, to end in the longest pause.
_STRETCH_SLACK_MS = 30 * _MS_PER_MINUTE


def stretches(cues: Sequence[Cue]) -> list[list[Cue]]:
    """The cues of a recording longer than :data:`STRETCH_MS` cut into even
    stretches that are not, each ending in the longest pause near its share -
    between two books of a collection, where there is one. Any other recording is
    one stretch."""
    duration = max(cue.end for cue in cues)
    parts = -(-duration // STRETCH_MS)
    cuts = [0]
    for index in range(1, parts):
        share = duration * index // parts
        near = [at for at in range(cuts[-1] + 1, len(cues))
                if abs(cues[at].start - share) <= _STRETCH_SLACK_MS]
        if near:
            cuts.append(max(near, key=lambda at: cues[at].start - cues[at - 1].end))
    return [list(cues[first:last])
            for first, last in zip(cuts, [*cuts[1:], len(cues)], strict=True)]


def _in_stretches(parts: Sequence[Sequence[Cue]], chapter: Callable[
        [Sequence[Cue]], list[tuple[int, str]]],
        log: Callable[[str], None]) -> list[tuple[int, str]]:
    """The chapters of every stretch, each divided as a recording of its own.
    Empty when one of them has none: a list with hours missing would pass for
    the whole."""
    marks: list[tuple[int, str]] = []
    for number, part in enumerate(parts, 1):
        begin = part[0].start if number > 1 else 0
        log("    part %d of %d, from %s" % (number, len(parts), time_label(begin)))
        found = chapter([replace(cue, start=cue.start - begin, end=cue.end - begin)
                         for cue in part])
        if not found:
            log("    no chapters for part %d, so none at all" % number)
            return []
        marks += [(start + begin, title) for start, title in found]
    return marks


def generate(cues: Sequence[Cue], llm, *, min_minutes: float | None = None,
             typical_minutes: int = DEFAULT_TYPICAL_MINUTES,
             log: Callable[[str], None] = lambda line: None,
             meter: Meter | None = None,
             raise_if_down: bool = False) -> list[tuple[int, str]]:
    """The chapters of a recording, as (start ms, title), the first at 0.
    With ``raise_if_down``, a model server that does not answer is
    :class:`llmclient.NoServerError` instead of no chapters.

    Each pass the model is asked in is timed into ``meter`` with the
    requests it made.

    The model's instructions (:meth:`llmclient.Llm.following`) - the user's
    own word on how to divide and what the titles name - go into every
    request.

    No chapter is shorter than ``min_minutes``. Without it that is
    :data:`DEFAULT_MIN_MINUTES`, and :data:`OPENING_MINUTES` for what opens one
    of several episodes.

    One longer than a day is divided a stretch at a time (:func:`stretches`).

    Empty when there is nothing to divide - a recording too short for two
    chapters, or one the model gave no usable outline for.
    """
    instructions = llm.instructions
    if not cues:
        return []
    duration = max(cue.end for cue in cues)
    if too_short(duration, min_minutes):
        return []
    parts = stretches(cues)
    if len(parts) > 1:
        return _in_stretches(parts, lambda part: generate(
            part, llm, min_minutes=min_minutes, typical_minutes=typical_minutes,
            log=log, meter=meter, raise_if_down=raise_if_down), log)
    found = passages(cues)
    count = max(2, round(duration / (typical_minutes * _MS_PER_MINUTE)))
    held = (llm.serving(log) if isinstance(llm, llmclient.Llm)
            else contextlib.nullcontext(llm))
    try:
        with held as served:
            return _chapters(cues, found, served, duration, count,
                             typical_minutes, min_minutes, log, instructions,
                             meter or Meter())
    except llmclient.NoServerError as error:
        if raise_if_down:
            raise
        log("    no model to ask: %s" % error)
        return []
    except llmclient.LlmError as error:
        log("    no model to ask: %s" % error)
        return []


def _chapters(cues: Sequence[Cue], found: list[Passage], llm, duration: int,
              count: int, typical_minutes: int, min_minutes: float | None,
              log: Callable[[str], None], instructions: str,
              meter: Meter) -> list[tuple[int, str]]:
    """:func:`generate`'s work, on the server the model is held on."""
    min_ms = int(_shortest(min_minutes) * _MS_PER_MINUTE)
    opening_ms = int(OPENING_MINUTES * _MS_PER_MINUTE) if min_minutes is None else min_ms
    lines = [_Line(index, passage.start, passage.text)
             for index, passage in enumerate(found)]
    summarised = False
    for _ in range(MAX_SUMMARY_LEVELS):
        if sum(map(_cost, lines)) <= transcriptwindow.budget(llm.context_tokens):
            break
        with meter.phase("summarise") as tally:
            shorter = _summarise(lines, llm, duration, count, log, instructions,
                                 tally)
        if len(shorter) >= len(lines):
            break
        lines, summarised = shorter, True

    with meter.phase("outline") as tally:
        outline = _outline(lines, summarised, len(found), llm, duration,
                           typical_minutes, min_minutes, log, instructions, tally)
    if outline is None:
        return []
    summary, marks = outline
    said = None if instructions.strip() else _Said(found)
    if said is not None:
        for mark in marks:
            mark.title = said.only(mark.title)
    if not instructions.strip():
        with meter.phase("outline") as tally:
            marks = _with_openings(marks, found, llm, log, tally)
    marks = _settled_kinds(marks, found, duration,
                           max(min_ms, DEFAULT_MIN_MINUTES * _MS_PER_MINUTE))
    log("    outline: %d chapter(s); placing each start" % len(marks))
    with meter.phase("refine") as tally:
        chosen = _refine(cues, found, marks, summary, llm, duration, log,
                         instructions, tally, said)
    with meter.phase("review") as tally:
        listed = _review(_starts(cues, chosen, opening_ms), summary, llm, duration, min_ms, log,
                         instructions, tally, said)
        return listed if instructions.strip() else _looked_over(
            listed, summary, llm, log, tally)


def _looked_over(marks: list[tuple[int, str]], summary: str, llm,
                 log: Callable[[str], None],
                 tally: llmclient.Tally) -> list[tuple[int, str]]:
    """``marks`` with their titles made better the way every chapter list's are
    (:mod:`medialib.lib.chapterimprove`), by the model that found them."""
    def ask(system: str, question: str) -> str:
        try:
            return llm.ask(system, question, tally) or ""
        except llmclient.LlmError as error:
            log("    no look over the titles: %s" % error)
            return ""
    return [(at, title) for (at, _title), title in zip(
        marks, chapterimprove.looked_over([title for _at, title in marks], summary,
                                          ask=ask, log=log), strict=True)]


_REVIEW_RULES = (
    "- Every title was written while looking at only a few minutes of the "
    "recording, so they may not agree with one another. Where the title was "
    "changed after the first draft, the first draft's title is given behind it: "
    "either may be the right one, so keep the one that fits the list, or take "
    "from both what each gets right.\n"
    "- What opens an episode or part is marked so, and stays beside the segments "
    "in it: a list of several has both. A segment's title is about that segment "
    "alone, also right after an opening: never a list of those that follow.\n"
    "- Titles that follow a pattern (an episode or part number, a speaker's "
    "name, a topic after \"on\") should follow it all the way through, in "
    "the same form.\n"
    "- A number should keep to the order of the list. It may repeat only "
    "where the recording itself repeats a part; do not renumber to hide "
    "that.\n"
    "- Put right a title that contradicts the instructions below. Add or "
    "change a fact only when the list or a first draft shows it: you have "
    "not seen the recording.\n"
    "- Leave a title that is right exactly as it is.\n\n" + _TITLE_RULES + "\n")


def _review_id(entry, count: int) -> int | None:
    """Which start an entry of the review is about."""
    match = re.fullmatch(r"\s*C?(\d+)\s*", str(entry.get("id")), re.IGNORECASE) \
        if isinstance(entry, dict) else None
    index = int(match.group(1)) - 1 if match else -1
    return index if 0 <= index < count else None


def _review(starts: list[chapterreview.Start], summary: str, llm, duration: int,
            min_ms: int, log, instructions: str = "",
            tally: llmclient.Tally | None = None,
            said: _Said | None = None) -> list[tuple[int, str]]:
    """The third pass: the list read once as a whole
    (:func:`chapterreview.look`), against the user's instructions. Two starts
    are not worth it. Empty when fewer than two chapters are left."""
    def ask(prompt: str) -> list | None:
        answer = _ask_json(llm, prompt, "chapters", log, tally)
        found = answer.get("chapters") if answer else None
        if not isinstance(found, list):
            return None
        if said is not None:
            for entry in found:
                index = _review_id(entry, len(starts))
                if index is not None and said.adds_to(clean_title(entry.get("title"))):
                    entry["title"] = starts[index].title
        return found

    if len(starts) < 3:
        settled = chapterreview.apart(starts, duration, min_ms)
    else:
        settled = chapterreview.look(
            starts, duration, min_ms, ask, place=time_label, length=_gap_label,
            clean=clean_title,
            intro="A recording that runs %s has been divided into chapters.%s"
            % (time_label(duration),
               " What it is: " + summary if summary else ""),
            rules=_REVIEW_RULES, asked=_asked(instructions, _FOR_REVIEW), log=log)
    return [(start.place, start.title) for start in settled] \
        if len(settled) > 1 else []


def chapter_rows(marks: Sequence[tuple[int, str]]) -> list[str]:
    """The marks as OGM rows, CHAPTERnn= and CHAPTERnnNAME= in turn."""
    rows = []
    for number, (start, title) in enumerate(marks, 1):
        rows.append(cuechapters.time_row(number, start))
        rows.append(cuechapters.name_row(number, title))
    return rows


def transcribe(items: Sequence[tuple[str, str]], stage_root: str,
               transcript_root: str, script_dir: str = "",
               step: bool = False) -> int:
    """Transcripts for ``items`` - (relative path, audio file) pairs - made by
    transcribe-audio, the first phase as that command already does it, each
    at ``<transcript_root>/<relative stem>.srt``.

    transcribe-audio takes a folder, so the files are linked into
    ``stage_root`` under their relative paths and that folder is handed over:
    only what still needs a transcript is transcribed, wherever it lives.
    With ``step``, for files the user does not know and work the caller has
    announced, only -v shows the command's progress.
    Returns the command's own exit status.
    """
    for relative, audio in items:
        link = os.path.join(stage_root, relative)
        os.makedirs(os.path.dirname(link) or stage_root, exist_ok=True)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(audio), link)
    # Started from the package's own directory, which ``python -m`` puts on
    # the child's path: a caller may have moved into its input folder, and
    # from there a package that is not installed cannot be imported.
    return commands.run_command("transcribe-audio",
                                ["-f", "srt", os.path.abspath(stage_root),
                                 os.path.abspath(transcript_root)],
                                script_dir=script_dir, relay=console.relay(),
                                env=({**os.environ, runlog.STEP_VARIABLE: "1"}
                                     if step else None),
                                cwd=commands.package_root()).returncode


_Item = TypeVar("_Item")
_Result = TypeVar("_Result")

# How often a hosted run looks for transcripts the transcription has finished.
POLL_SECONDS = 1.0


def as_ready(items: Sequence[_Item], transcript_of: Callable[[_Item], str],
             transcribe: Callable[[], object] | None, llm,
             chapter: Callable[[_Item, str], _Result],
             begin: Callable[[], None] = lambda: None) -> list[_Result]:
    """``chapter(item, transcript)`` for every item, the results in item
    order. ``transcript`` is where :func:`find_transcript` found the item's
    transcript, "" when it has none; ``transcribe`` makes the ones still
    missing. ``begin`` is called once the chaptering starts.

    A local model shares the machine with whisper, and its own requests
    already keep it busy: everything is transcribed first and the items are
    chaptered one after another. A hosted model is waited on by nothing:
    transcription runs alongside, and each item is chaptered the moment its
    transcript is there, all of them at once - an item already transcribed
    is under way before whisper has loaded.
    """
    if getattr(llm, "local", True):
        if transcribe is not None:
            transcribe()
        safety.exit_if_aborted()
        begin()
        results = []
        for item in items:
            safety.exit_if_aborted()
            results.append(chapter(item, transcript_of(item)))
        return results

    transcriber = None
    if transcribe is not None:
        transcriber = threading.Thread(target=transcribe, name="transcribe",
                                       daemon=True)
        transcriber.start()
    begin()
    pool = ThreadPoolExecutor(max_workers=max(1, len(items)))
    width = runcontext.thread_width() * max(1, len(items))

    def shared(item, source: str) -> _Result:
        # One of the items chaptered side by side: each sends the model
        # that many times fewer requests at once (llmclient.Llm.lanes).
        with runcontext.threads_of(width):
            return chapter(item, source)

    futures: dict[int, Future[_Result]] = {}
    try:
        while True:
            finished = transcriber is None or not transcriber.is_alive()
            for index, item in enumerate(items):
                if index not in futures:
                    source = transcript_of(item)
                    if source or finished:
                        futures[index] = pool.submit(shared, item, source)
            if finished:
                break
            safety.exit_if_aborted()
            time.sleep(POLL_SECONDS)
        results = [futures[index].result() for index in range(len(items))]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    safety.exit_if_aborted()
    return results
