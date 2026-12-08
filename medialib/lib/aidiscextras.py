"""Asking a web-searching language model what a disc image's titles are: the
names of the extras, and of another cut of the film, that neither the disc
itself nor dvdcompare.net's listing gave.

Only under ``-A``, and only for the titles still unnamed once the disc's own
names and a listing's lengths have been read
(:mod:`medialib.cli.ingest_movies_discs`, and a show's season's in
:mod:`medialib.cli.ingest_series_discs`). The model is told the film the
disc is of, the disc's kind and names, and each title's length, chapter
count, size, source file and languages - and the listing, where there is one
- and looks the release up.

A name is taken only when the model says it is sure of it, and only for a
title it was asked about; it is made safe to write as a file name by the
caller. An answer it is not sure of leaves the title with its numbered name.

The ``discExtrasLlm`` setting turns this off. What the model was asked is
counted (:mod:`medialib.lib.modelmeter`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from medialib.lib import formatting, llmclient, llmroster, modelmeter, runlog, settings

__all__ = ["SWITCH_VARIABLE", "PURPOSE", "Asked", "enabled", "prompt",
           "parse_answer", "name_titles"]

# Whether the model is asked at all, under -A: on unless set to off.
SWITCH_VARIABLE = "discExtrasLlm"

# What the model's requests are for, which names a harness's sessions and
# modelmeter rate lines.
PURPOSE = "disc-extras"

CONFIDENT_LEVELS = frozenset({"high", "confident"})

# The longest name taken from the model.
MAX_NAME = 120

SYSTEM = """You identify the titles on a DVD, Blu-ray or 4K Blu-ray disc \
image for a personal video library. You can search the web and read pages \
(dvdcompare.net, blu-ray.com, the studio's own pages, reviews that list a \
disc's special features with their running times).

You are given the film - or the season of a show - the disc is of, the \
disc's own names, and the titles read off it: each with a key, its role \
(the film's other cut, or an extra), its running time, chapter count, \
size, the disc file it plays and its audio and subtitle languages. A \
release listing, when one was found, is given too.

Rules:
1. Find the release this disc is (its kind and, where the names say, its \
edition or market), and its list of special features with running times.
2. Name a title only when its running time, and what else is known of it, \
matches one listed feature and no other. A running time read off a player \
is usually within a few seconds of the disc's.
3. Use the release's own name for the feature (e.g. "The Making of ...", \
"Deleted Scenes", "Theatrical Trailer"). For the film's other cut, name the \
cut (e.g. "Director's Cut", "Extended Edition").
4. A wrong name is worse than none: leave out any title you cannot match \
with certainty.

Answer with JSON only, in this exact shape:
{"titles": [{"key": "1:7", "name": "The Making of ...", \
"confidence": "high"}], "release": "what release you matched, or empty", \
"source": "https://... or source name"}
Use "confidence": "high" only when you are certain; otherwise "low"."""


@dataclass(frozen=True)
class Asked:
    """One title the model is asked about: its key, role ("version" or
    "extra"), and what is known of it."""

    key: str
    role: str
    seconds: int
    chapters: int = 0
    size: int = 0
    source: str = ""
    disc: str = ""
    audio: tuple[str, ...] = ()
    subtitles: tuple[str, ...] = ()


def enabled() -> bool:
    """Whether a run asks the model for the titles' names: unless off."""
    return settings.switched_on(SWITCH_VARIABLE)


def _gigabytes(size: int) -> str:
    return "%.1f GB" % (size / 1e9) if size else "?"


def prompt(film: str, year: str, kind: str, disc_names: Sequence[str],
           titles: Sequence[Asked], listing: Sequence[str] = (),
           subject: str = "Film") -> str:
    """What the model is told about one film's discs - or, with ``subject``
    "Show", one season's of a show, ``film`` naming the show and season."""
    kinds = {"uhd": "4K Blu-ray", "bluray": "Blu-ray", "dvd": "DVD"}
    lines = ["%s: %s%s" % (subject, film, " (%s)" % year if year else ""),
             "Disc kind: %s" % kinds.get(kind, kind or "unknown")]
    for name in disc_names:
        if name:
            lines.append("Disc name: %s" % name)
    rows = []
    for title in titles:
        rows.append(
            "- key %s: %s, %s, %d chapter(s), %s, plays %s%s%s%s" % (
                title.key,
                "another cut of the film" if title.role == "version"
                else "an extra",
                formatting.fmt_clock(title.seconds), title.chapters,
                _gigabytes(title.size), title.source or "?",
                " on %s" % title.disc if title.disc else "",
                "; audio %s" % ", ".join(title.audio) if title.audio else "",
                "; subtitles %s" % ", ".join(title.subtitles)
                if title.subtitles else ""))
    sections = [
        "Name these titles of a disc image.",
        "## Disc\n\n" + "\n".join(lines),
        "## Titles to name\n\n" + "\n".join(rows),
    ]
    if listing:
        sections.append("## dvdcompare.net's listing of the film's releases\n\n"
                        + "\n".join("- " + line for line in listing))
    return "\n\n".join(sections) + "\n"


def parse_answer(answer: str, keys: Sequence[str]) -> dict[str, str]:
    """The names the model is sure of, by key: only keys it was asked about,
    each named once, and nothing it was not sure of."""
    data = llmclient.longest_json(answer)
    if not isinstance(data, dict) or not isinstance(data.get("titles"), list):
        return {}
    wanted = set(keys)
    names: dict[str, str] = {}
    for entry in data["titles"]:
        if not isinstance(entry, dict):
            continue
        key = entry.get("key")
        name = entry.get("name")
        confidence = entry.get("confidence")
        if not isinstance(key, str) or key not in wanted or key in names:
            continue
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(confidence, str) \
                or confidence.strip().lower() not in CONFIDENT_LEVELS:
            continue
        names[key] = " ".join(name.split())[:MAX_NAME]
    return names


def name_titles(film: str, year: str, kind: str, disc_names: Sequence[str],
                titles: Sequence[Asked], listing: Sequence[str] = (), *,
                searchers: Sequence[llmclient.Llm] | None = None,
                log: Callable[[str], None] = runlog.log,
                meter_file: str = "", subject: str = "Film",
                on_answer: Callable[[], None] | None = None) -> dict[str, str]:
    """The names a web-searching model is sure of, by title key; {} when the
    setting is off, no model can search, or none is sure. ``on_answer`` is
    told when a model did answer, sure of anything or not."""
    if not titles:
        return {}
    if not enabled():
        runlog.detail("  No model asked to name the disc's titles: the %s "
                      "setting is off" % SWITCH_VARIABLE)
        return {}
    if searchers is None:
        searchers, why = llmroster.optional(llmroster.DISC_EXTRAS)
        if not searchers:
            runlog.detail("  No model asked to name the disc's titles: %s"
                          % why)
            return {}
    request = prompt(film, year, kind, disc_names, titles, listing, subject)
    tally, spans = modelmeter.Tally(), modelmeter.Spans()
    answer = ""
    used = ""
    try:
        for llm in searchers:
            searcher = llm.searching(PURPOSE)
            if searcher is None:
                continue
            try:
                with spans.timing():
                    answer = searcher.ask(SYSTEM, request, tally)
                used = llm.name
                break
            except llmclient.LlmError as error:
                log("  No names for the disc's titles from %s: %s"
                    % (llm.name, error))
    finally:
        if tally.requests:
            log("  " + modelmeter.rate_line(PURPOSE, spans.seconds, tally))
        if meter_file:
            modelmeter.record(meter_file, spans, tally)
    if not answer:
        return {}
    if on_answer is not None:
        on_answer()
    names = parse_answer(answer, [title.key for title in titles])
    log("  Model%s named %d of the %d title(s) the disc and the listing left "
        "unnamed" % (" (%s)" % used if used else "", len(names), len(titles)))
    return names
