"""Asking a language model that can search the web for a book's table of
contents, where concat-audio named the joined book's chapters after its files
and the files only number them: ``01.mp3``, ``Track 02``, ``CD1 - 03`` come
out as chapters called "01", "02", which tells a listener nothing the chapter
list's own numbering does not.

A model that can search and read pages - Claude with its own search, any
other model through an agent harness - is told what the run knows of the
book, the same account the cover search gets (:func:`aicover.account`), and
the chapters as they stand: each one's start, length and name. It answers
with the book's own chapter titles, one a chapter, in order. Only an answer
with exactly as many entries as the book has chapters is taken: another count
means the files are not cut where the book's chapters are, and titles laid
on them anyway would name the wrong stretch. Otherwise the numbered names
stand, as does the number of a chapter whose entry is only the first words of its
text. The user's own instructions (-P) go with the question: they can say what
the titles are to be, never where a chapter starts.

Where some of the names are known, such as those heard in the recording
(:mod:`medialib.lib.chapteropenings`), the model gives the table of contents as it
is printed instead, and :func:`lined_up` finds by those names which entry belongs to
which chapter.

The task is the roster's :data:`llmroster.CONTENTS_SEARCH`, which needs web
search: a model that cannot look the book up could only make titles up. The
:data:`SWITCH_VARIABLE` setting turns it off. What the model was asked is
counted (:mod:`medialib.lib.modelmeter`), said under the book, and recorded
for the run's total.
"""

from __future__ import annotations

import difflib
import itertools
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence

from medialib.lib import (
    aicover,
    chapters,
    chaptertitles,
    formatting,
    instructions,
    llmclient,
    llmladder,
    llmroster,
    onlinecover,
    runlog,
    settings,
    titlematch,
)

__all__ = ["SWITCH_VARIABLE", "PURPOSE", "SYSTEM", "SYSTEM_FILLING",
           "MOST_CHAPTERS", "enabled", "says_nothing", "bare", "numbered",
           "lined_up", "filled", "works", "prompt", "titles", "renamed",
           "ask_searching", "book_titles"]

# Whether the model is asked at all: on unless set to off.
SWITCH_VARIABLE = "contentsSearchLlm"

# What the model's requests are for, which names a harness's sessions.
PURPOSE = "contents"

# A book is asked about when at least this share of its chapter names say
# nothing but a number: a book whose files are named "Prologue", "02" ...
# "41", "Epilogue" is a numbered book with two named ends.
NUMBERED_SHARE = 0.75

# Fewer chapters than this are no table of contents worth looking up.
MIN_CHAPTERS = 2

# The longest title taken; anything longer is a paragraph, not a title.
MAX_TITLE_CHARS = 200

# With more chapters a recording is a collection, looked up one work at a time.
MOST_CHAPTERS = 300

# Words that only say which piece of the book a file is, in the languages the
# library's books come in, so "Track 03" or "CD2 Teil 4" says nothing more than
# "03" does.
_PIECE_WORDS = frozenset((
    "track", "tracks", "piste", "pista", "spur", "titel",
    "chapter", "chap", "ch", "chapitre", "kapitel", "hoofdstuk", "capitulo",
    "capítulo", "capitolo",
    "part", "pt", "partie", "teil", "deel", "parte",
    "cd", "disc", "disk", "side", "seite",
    "no", "nr", "num", "number", "nummer", "numero", "número", "of", "von", "van",
    "sur",
))

_LAST_PART = re.compile(r"[:–—]|\s-\s")

# How much of two names is the same where they are one, and how many of the names a
# recording has must stand in a table of contents that is its own, of 1.
_ALIKE = 0.7
_AGREEING = 0.8

# What it is told of one work out of a collection.
_ONE_WORK = """
This list is only entries %d to %d of a collection of several works; what is said \
above is about the whole collection. Find out which one work, or which part of one, \
these entries are, and answer with the table of contents of that one alone.
"""

# A roman numeral, as written: "iv", "xii" - but not "mid" or "civil".
_ROMAN = re.compile(titlematch.ROMAN)

# The end of a name that breaks off, as the first words of a text do in a track list.
_BREAKS_OFF = re.compile(r"(?:…|\.\.\.)[\s'\"’”»)]*$")

# The end of a sentence, which in a list of first words is one that was short enough.
_SENTENCE = re.compile(r"[.!?][\s'\"’”»)]*$")

# So many entries, and this share of them, have to be first words before a list is
# held to be one of those. A few can be names that are written or read so.
_MIN_FIRST_WORDS = 3
_FIRST_WORDS_SHARE = 0.2

# A run of letters or a run of digits: "CD1" is "cd" and "1".
_WORD = re.compile(r"[^\W\d_]+|\d+")

# The tens that numbers from twenty on are spelt with: other languages write theirs
# as one word, or with an "and", and those are not read.
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}

# Number words that are ordinary ones in a title, but not where names count on.
_IN_A_COUNT = {**dict.fromkeys((
    "un", "une", "uno", "una", "um", "uma", "ein", "een", "en", "et", "ett"), 1),
    "due": 2, "sei": 6, "dix": 10, "elf": 11, "onze": 11, "once": 11, "seize": 16}

# So many names have to count on, one right after the other, before numbers that are
# not known to be those of chapters are taken for them. Fewer can be the parts of a
# work, or a title that happens to end in a number.
_MIN_COUNTING = 3

# What is numbered at the back of a work, from one again, and begins no other.
_AT_THE_BACK = frozenset((
    "appendix", "anhang", "annexe", "annex", "appendice", "apendice", "bijlage"))

SYSTEM = """You name the chapters of an audiobook in a personal audio \
library. You can search the web and read pages. You are given what is known \
about one book whose chapters are named only by number, and you answer with \
the titles of its chapters from the book's own table of contents - in the \
language of the recording, as the edition it is read from gives them.

The chapters were cut where the book's files were joined, so they need not \
be the book's own chapters: an audiobook's files are often cut every so many \
minutes, a disc's tracks every few. Give titles only when the book's table \
of contents has exactly as many entries as the recording has chapters, in \
the same order, and their lengths are plausible for them - counting an \
opening (credits, a foreword, a prologue) and a closing (an epilogue, an \
afterword, credits) as entries where the recording plainly has them. Where \
you are not sure, give no titles: numbered chapters are better than wrong \
names.

A publisher's track list often gives a track the first words of its text for a \
name, as in "The ladder gave way…" or "'Who is there?' said he.". Those are no \
titles, whoever printed them. Give "" for such an entry: that chapter then keeps \
its number, while the real titles in the same list are used. Where you find \
nothing but such first words, give no titles at all.

Answer with JSON only, in this form:
{"chapters": ["the first chapter's title", "the second's", "..."], \
"source": "the page you found the table of contents on", \
"why": "one sentence on why these are this recording's chapters"}
{"chapters": []} when you found nothing you are sure of."""

# The system prompt where some of the names are known.
SYSTEM_FILLING = """You find the table of contents of a work whose recording is in a \
personal audio library. You can search the web and read pages. You are given what \
is known about the recording and its chapters in order. Some have names, heard by \
speech recognition or written in the file; others have only a number.

The names, which can be misspelt, and the places they stand in tell you which work \
this is. Search for that work's whole table of contents, never for single chapters. \
Take one in the language of the recording, and of the same translation if it is \
one: its names must be those that were heard.

Answer with the table of contents as it is printed: every entry in its order, each \
with its name in full. It need not have as many entries as the recording has \
chapters, which can have credits or a preface as well; leave the lining up to the \
one who asks, and make up no entry for them. Leave the word "chapter" and the \
number out. An entry that is only the first words of its text, as in "The ladder \
gave way…", has no name: keep its place with "".

Answer with JSON only, in this form:
{"chapters": ["the first entry's name", "the second's", "..."], \
"source": "the page you found the table of contents on"}
{"chapters": []} when you did not find it, or when the work names no chapters."""

_log = runlog.log
_detail = runlog.detail


def enabled() -> bool:
    """Whether a run asks the model at all: unless the setting says off."""
    return settings.switched_on(SWITCH_VARIABLE)


def says_nothing(name: str) -> bool:
    """Whether a chapter name is only a number: digits, a roman numeral and
    words that say which piece of the book it is, or nothing at all."""
    return all(word.isdigit() or word in _PIECE_WORDS or _ROMAN.fullmatch(word)
               for word in _WORD.findall(name.casefold()))


def numbered(names: Sequence[str]) -> bool:
    """Whether a book's chapter names are, nearly all of them, numbers."""
    if len(names) < MIN_CHAPTERS:
        return False
    return sum(map(says_nothing, names)) >= NUMBERED_SHARE * len(names)


def prompt(input_path: str, output_name: str, tracks: Sequence[str],
           subject: onlinecover.Subject, rows: Sequence[tuple[int, str]],
           seconds: float,
           probe: Callable[[str], dict] = onlinecover.probe_tags,
           fill: bool = False) -> str:
    """What the model is told about the book joined from ``input_path`` and
    its chapters, ``rows`` of (start in milliseconds, name) - with ``fill`` for
    :data:`SYSTEM_FILLING`."""
    ends = [start for start, _ in rows[1:]] + [int(seconds * 1000)]
    listed = []
    for number, ((start, name), end) in enumerate(zip(rows, ends, strict=True), 1):
        length = (" (%s long)" % formatting.fmt_clock(str((end - start) / 1000))
                  if end > start else "")
        listed.append("%d. at %s%s: %s" % (
            number, formatting.fmt_clock(str(start / 1000)), length,
            name or "(no name)"))
    account = aicover.account(input_path, output_name, tracks, subject, probe)
    if fill:
        return "\n\n".join([
            "Find this work's table of contents.", *account,
            "## The recording's %d chapters\n\n%s" % (len(rows), "\n".join(listed))]) + "\n"
    sections = [
        "Name this book's chapters from its table of contents.",
        *account,
        "## Its chapters as they stand\n\nThe book has %d chapters, one where "
        "each file began, named from the file names:\n%s\n\nAnswer with "
        "exactly %d titles, or none." % (len(rows), "\n".join(listed), len(rows)),
    ]
    return "\n\n".join(sections) + "\n"


def titles(answer: str, count: int | None = None) -> tuple[list[str] | None, str]:
    """The titles the model answered with when there are exactly ``count``
    of them, or any number without it, each a line of text - else None - and why
    or where from. "" is an entry without a title, such as one a track list gives
    only the first words of."""
    found = llmclient.longest_json(answer)
    why = ""
    if isinstance(found, dict):
        why = " ".join(str(found.get("source") or found.get("why") or "").split())
        found = found.get("chapters")
    if not isinstance(found, list) or not found:
        return None, "it found no table of contents it was sure of"
    names = chaptertitles.calmed(
        [chaptertitles.clean(item, MAX_TITLE_CHARS) for item in found])
    if count is not None and len(names) != count:
        return None, "it gave %d titles for %d chapters" % (len(names), count)
    if not any(names):
        return None, "what it found gives no titles"
    return names, why


def _runs_on(name: str, said: str) -> bool:
    """Whether ``name`` is heard in what is ``said`` where a chapter starts, and the
    sentence goes on after it. After a title there is a break, but speech recognition
    can write a passage without any, and all in small letters: that shows nothing."""
    if said.islower():
        return False
    end = chaptertitles.heard_until(name, said)
    if end is None:
        return False
    after = said[end:].lstrip(" ,;")
    return after[:1].islower()


def without_first_words(names: Sequence[str], said: Mapping[int, str]) -> list[str]:
    """``names``, the entries of a table of contents, with "" for those that are only
    the first words of their text. ``said`` is what is heard at the start of the
    chapters, by the place of their entry.

    A list is taken as it is unless the recording shows several of its entries to be
    the text itself. Where nothing was heard, entries that break off show it."""
    broken_off = {at for at, name in enumerate(names) if _BREAKS_OFF.search(name)}
    if said:
        shown = {at for at, text in said.items() if names[at] and (
            _runs_on(names[at], text) or at in broken_off
            and chaptertitles.heard_until(names[at], text) is not None)}
        among = len(said)
    else:
        shown, among = broken_off, len(names)
    if len(shown) < max(_MIN_FIRST_WORDS, _FIRST_WORDS_SHARE * among):
        return list(names)
    return ["" if at in shown or at in broken_off or _SENTENCE.search(name) else name
            for at, name in enumerate(names)]


def _own(name: str) -> str:
    """A title without the number, and what that belongs to, in front of its name."""
    parts = name.split(": ")
    last = max((at for at, part in enumerate(parts) if part and says_nothing(part)),
               default=-1)
    return ": ".join(parts[last + 1:])


def _alike(name: str, other: str) -> float:
    """How much of two names is the same, of 1, whatever their numbers."""
    one, two = ("".join(_WORD.findall(_own(text).casefold())) for text in (name, other))
    return difflib.SequenceMatcher(None, one, two, False).ratio()


def bare(title: str) -> bool:
    """Whether a title gives only a number, on its own or after what it belongs to,
    as in "Harbour Tales: Part Two: Chapter 5"."""
    last = _LAST_PART.split(title)[-1]
    return any(map(str.isalnum, last)) and says_nothing(last)


def _missing(name: str) -> bool:
    return says_nothing(name) or bare(name)


def lined_up(held: Sequence[str], found: Sequence[str]) -> dict[int, int]:
    """The place in ``found``, a table of contents, of each entry of ``held``, the
    names of a recording's chapters, of which some are missing. Empty where they are
    not of the same work.

    The names there are go to the same names there, in order. A chapter without one
    goes between them where both have as many entries in between."""
    known = [index for index, name in enumerate(held) if not _missing(name)]
    # The longest run of names that stand in the same order in both.
    best: list[tuple[int, list[tuple[int, int]]]] = []
    for index in known:
        for place, other in enumerate(found):
            if _alike(held[index], other) >= _ALIKE:
                before = max((run for end, run in best
                              if end < place and run[-1][0] < index),
                             key=len, default=[])
                best.append((place, [*before, (index, place)]))
    pairs = max((run for _end, run in best), key=len, default=[])
    if not pairs or len(pairs) < _AGREEING * len(known):
        return {}
    places = dict(pairs)
    edges = [None, *pairs, None]
    for left, right in itertools.pairwise(edges):
        first = left[0] + 1 if left else 0
        last = right[0] if right else len(held)
        if left and right and right[0] - left[0] != right[1] - left[1]:
            continue
        shift = left[1] - left[0] if left else right[1] - right[0] if right else 0
        for index in range(first, last):
            if _missing(held[index]) and 0 <= index + shift < len(found):
                places[index] = index + shift
    return places


def filled(held: Sequence[str], found: Sequence[str],
           heard: Collection[int]) -> list[str]:
    """The names ``held`` with the missing ones taken from ``found``, a table of
    contents that is :func:`lined_up` with them, and those at ``heard``, which are
    spelt by ear, spelt as there. The number in front stays."""
    made = list(held)
    for index, place in lined_up(held, found).items():
        name, own, new = held[index], _own(held[index]), _own(found[place])
        if not new:
            continue
        if _missing(name):
            # What all titles announce is cut off later, or stays on all.
            made[index] = "%s: %s" % (name, new) if name else new
        elif index in heard:
            made[index] = name[:len(name) - len(own)] + new
    return made


def _value(word: str) -> int:
    """The number a word is, in digits, Roman or spelt out, or 0."""
    if word.isdecimal():
        return int(word)
    if word in _IN_A_COUNT:
        return _IN_A_COUNT[word]
    if word and _ROMAN.fullmatch(word):
        return titlematch.roman_value(word)
    return titlematch.NUMBER_WORDS.get(word) or _TENS.get(word, 0)


def _folded(name: str) -> list[str]:
    """The words of a name in small letters without accents or punctuation, but
    for the hyphens."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", name.casefold())
                    if not unicodedata.combining(char))
    return re.sub(r"[^\w\s-]|_", " ", plain).split()


def _counted(name: str) -> tuple[str, int] | None:
    """What a name counts, "" where it does not say, and the number: "Stave Two" is
    the second stave. None for a name that is anything else."""
    words = _folded(name)
    spelt = " ".join(words).replace("-", " ").split()
    if len(spelt) == 2 and spelt[0] in _TENS and 0 < _value(spelt[1]) < 10:
        return "", _TENS[spelt[0]] + _value(spelt[1])
    if len(words) == 1 and _value(words[0]):
        return "", _value(words[0])
    if len(words) > 1 and not _value(words[0]):
        rest = _counted(" ".join(words[1:]))
        if rest and not rest[0]:
            return words[0], rest[1]
    return None


def _counting(firsts: Sequence[str]) -> dict[int, tuple[str, int]]:
    """What the names count, by their place, where they show to be a work's chapters:
    several count on with nothing else that is numbered between them. "Book One" and
    "Book Two" with the chapters of each after them do not."""
    read = [(at, *counted) for at, first in enumerate(firsts)
            if (counted := _counted(first))]
    # A name that several entries in a row have is that of a part they belong to.
    parts = {one[1] for one, other in itertools.pairwise(read)
             if other == (one[0] + 1, *one[1:])}
    runs: list[list[int]] = []
    latest: dict[str, list[int]] = {}
    for place, (_at, label, number) in enumerate(read):
        if label in parts or label in _AT_THE_BACK:
            continue
        run = latest.get(label)
        if run is None or number != read[run[-1]][2] + 1:
            run = latest[label] = []
            runs.append(run)
        run.append(place)
    counting = [run for run in runs if _most_together(run) >= _MIN_COUNTING]
    chapters_there = {place for run in counting for place in run}
    found = {}
    for run in counting:
        before, after = run[0] - 1, run[-1] + 1
        if before in chapters_there and after < len(read) \
                and read[after][1:] == (read[before][1], read[before][2] + 1):
            # The chapters around them count on: they stand within a work.
            continue
        found.update({read[place][0]: read[place][1:] for place in run})
    return found


def _most_together(places: Sequence[int]) -> int:
    """How many of the ``places`` follow right after one another, at most."""
    most = length = 1
    for before, after in itertools.pairwise(places):
        length = length + 1 if after == before + 1 else 1
        most = max(most, length)
    return most


def works(names: Sequence[str]) -> list[range]:
    """The entries of each work in a collection: one begins where the titles start
    with the name of another, or where the numbers begin again. What stands before
    the first number, such as the work's name and a preface, belongs to it.

    Numbers in digits count where the name says nothing else. Others, as in "Stave
    One" or "Chapter IV", have to count on like chapters (:func:`_counting`)."""
    firsts = [name.split(": ")[0] for name in names]
    shared = Counter(first for first, name in zip(firsts, names, strict=True)
                     if ": " in name)
    counting = _counting(firsts)
    starts, opening, work, last, label = [0], 0, "", 0, ""
    for index, first in enumerate(firsts):
        digits = re.search(r"\d+", first) if says_nothing(first) else None
        counts, number = counting.get(index, ("", 0))
        if digits:
            number = int(digits.group())
            ahead = counting.get(index + 1)
            if index not in counting and ahead and ahead[1] == 1:
                # "Part 2" right before its first chapter: a heading, no chapter.
                continue
        if label and not number and _folded(first)[:1] == [label]:
            # A chapter of the same work, with a number that is not read.
            opening = index + 1 if opening == index else opening
            continue
        of = first if shared[first] >= MIN_CHAPTERS and not number \
            and not says_nothing(first) else ""
        if not of and not number:
            continue
        if of != work or number and number <= last:
            starts.append(opening)
        work, last, opening, label = of, number, index + 1, counts
    return [range(start, end) for start, end in itertools.pairwise(
        [*sorted(set(starts)), len(names)])]


def renamed(chapter_lines: Sequence[str], names: Sequence[str]) -> list[str]:
    """The OGM rows with their names, in order, replaced by ``names``."""
    pending = iter(names)
    lines = []
    for line in chapter_lines:
        key, _, _value = line.partition("=")
        if key.startswith("CHAPTER") and key.endswith("NAME"):
            line = "%s=%s" % (key, next(pending))
        lines.append(line)
    return lines


def ask_searching(searchers: Sequence[llmclient.Llm], purpose: str,
                  system: str, request: str, *, meter_file: str = "",
                  failed: str = "    No answer from %s: %s") -> str:
    """The first answer to ``request`` from those of ``searchers`` that can
    search the web (:meth:`llmclient.Llm.searching`), best first - "" when
    none can or none answered. A model that fails is said with ``failed``
    (its name, the error) and the next is asked. What was asked is said and,
    with ``meter_file``, recorded there for the run, under ``purpose``.

    The book's table of contents here and a comic's (aicomicchapters) are
    both this one question put to a searching model; only what they ask and
    how they read the answer differ."""
    def said(name: str, error: llmclient.LlmError) -> None:
        _log(failed % (name, error))

    with llmladder.metered(purpose, _detail if meter_file else _log, meter_file,
                           indent="    ") as used:
        given = llmladder.ask(searchers, system, request, used, purpose, said,
                              search=llmladder.ONLY)
    return given.text


def book_titles(input_path: str, output_name: str,
                chapter_lines: Sequence[str], tracks: Sequence[str],
                joined: str, *, subject: onlinecover.Subject | None = None,
                seconds: float | None = None,
                searchers: Sequence[llmclient.Llm] | None = None,
                meter_file: str = "",
                probe: Callable[[str], dict] = onlinecover.probe_tags,
                heard: Collection[int] | None = None,
                openings: Mapping[int, str] | None = None) -> list[str]:
    """The chapter rows of the book joined from ``input_path`` into
    ``joined``, named from the book's table of contents where its names are
    numbers and a model found titles for every one of them - else the rows
    as they were.

    With ``heard``, the places of the names that were taken from the recording,
    chapters without a name are named however few they are, from a table of contents
    that agrees with the names there are (:func:`lined_up`). The names at ``heard``
    take its spelling. A collection is looked up one work at a time.

    ``openings`` is what is heard where chapters start, by their place: entries that
    are only the first words there are not taken (:func:`without_first_words`).

    ``searchers`` are the models that may search, best first, the roster's
    ladder unless given; ``seconds`` and ``subject`` are read off ``joined``
    and the tracks unless given. What the model was asked is said under the
    book and, with ``meter_file``, recorded there for the run."""
    rows = chapters._row_chapters(chapter_lines)
    held = [name for _, name in rows]
    missing = [_missing(name) for name in held]
    fill = heard is not None and any(missing) and not all(missing)
    if fill:
        parts = [range(len(held))] if len(held) <= MOST_CHAPTERS else works(held)
        parts = [part for part in parts if MIN_CHAPTERS <= len(part) <= MOST_CHAPTERS
                 and any(missing[at] for at in part)
                 and not all(missing[at] for at in part)]
    else:
        parts = [range(len(held))] if numbered(held) and len(held) <= MOST_CHAPTERS else []
    if not parts:
        return list(chapter_lines)
    if not enabled():
        _detail("    No model asked for the chapter names: the %s setting is off"
                % SWITCH_VARIABLE)
        return list(chapter_lines)
    if searchers is None:
        searchers, why = llmroster.optional(llmroster.CONTENTS_SEARCH)
        if not searchers:
            _detail("    No model asked for the chapter names: %s" % why)
            return list(chapter_lines)
    if seconds is None:
        seconds = onlinecover.media_seconds(joined) if joined else 0.0
    if subject is None:
        stereo = bool(joined) and onlinecover.media_channels(joined) >= 2
        subject = onlinecover.book_subject(input_path, tracks, seconds, stereo,
                                           probe)
    made = list(held)
    for part in parts:
        whole = len(part) == len(held)
        end = rows[part.stop][0] / 1000 if part.stop < len(rows) else seconds
        request = prompt(input_path, output_name, tracks, subject,
                         rows[part.start:part.stop], end, probe, fill)
        if not whole:
            request += _ONE_WORK % (part.start + 1, part.stop)
        where = "" if whole else " %d to %d" % (part.start + 1, part.stop)
        answer = ask_searching(searchers, PURPOSE,
                               instructions.after(SYSTEM_FILLING if fill else SYSTEM,
                                                  llmroster.CONTENTS_SEARCH),
                               request, meter_file=meter_file,
                               failed="    No chapter names from %s: %s")
        if not answer:
            continue
        names, why = titles(answer, None if fill else len(part))
        if names is None:
            _log("    Chapters%s keep their numbers: %s" % (where, why))
            continue
        known = held[part.start:part.stop]
        places = lined_up(known, names) if fill else {at: at for at in range(len(part))}
        names, listed = without_first_words(names, {
            place: (openings or {})[part.start + at] for at, place in places.items()
            if part.start + at in (openings or {})}), names
        dropped = sum(map(bool, listed)) - sum(map(bool, names))
        if dropped:
            _log("    %d of the %d entries found%s are only the first words of the text: "
                 "those chapters keep their numbers" % (dropped, len(listed), where))
        if not any(names):
            continue
        if fill:
            names = filled(known, names, {at - part.start for at in heard or ()})
            if names == known:
                _log("    Chapters%s stay as they are: the table of contents found "
                     "has nothing for them" % where)
                continue
        else:
            names = [name or held[at] for at, name in zip(part, names, strict=True)]
        _log("    Chapter names%s from the book's table of contents%s"
             % (where, ": " + why if why else ""))
        made[part.start:part.stop] = names
    return renamed(chapter_lines, made) if made != held else list(chapter_lines)
