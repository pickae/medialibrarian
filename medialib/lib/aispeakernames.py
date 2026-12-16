"""Who says each line of a transcript that tells its speakers apart.

WhisperX labels the voices it tells apart ``SPEAKER_00``, ``SPEAKER_01`` and so
on, and writes each line it can name a speaker for as ``[SPEAKER_00]: ...`` -
in a plain transcript at the start of the line, in a subtitle at the start of
the cue's text, in a tsv at the start of its text column. Those labels say who
spoke with whom, not who anyone is.

Under -A a model is shown what the recording is (its file and folder names, or
the film and the commentary track's own name), the opening of the transcript -
where speakers introduce themselves and each other - and a sample of each
voice's lines from the rest of it, and asked who each voice is. A model that
can search may look the recording up: a commentary's participants are usually
listed somewhere, and what a voice talks about - writing the script, playing a
part - tells which of them it is. Only a name the model is sure of is used; any
other voice is written ``Speaker N``, numbered in the order the voices are
first heard, and so is every voice when no model is asked. A transcript that
comes out with a single name - one voice, or every voice named the same
person - has its labels taken off.

The task in the roster (:mod:`medialib.lib.llmroster`) is
:data:`llmroster.SPEAKER_NAMES`, which prefers web search and reasoning. The
:data:`SWITCH_VARIABLE` setting turns it off.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence

from medialib.lib import llmclient, llmroster, modelmeter, runlog, settings

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "SYSTEM",
    "OPENING_CHARS",
    "SAMPLE_LINES",
    "MAX_NAME_CHARS",
    "LABEL",
    "labels",
    "called",
    "speaker_prompt",
    "parse_answer",
    "relabel",
    "relabel_file",
    "voices",
    "name_speakers",
    "models_asked",
]

# Whether the model is asked at all: on unless set to off.
SWITCH_VARIABLE = "speakerNamesLlm"

# What the model's requests are for, which names harness sessions and meter
# lines.
PURPOSE = "speakers"

# How much of the transcript's opening the model reads: introductions come
# first, and ten minutes of talk is about this many characters.
OPENING_CHARS = 9000

# How many of each voice's lines from after the opening the model is shown:
# spread over the whole recording, where a name said in passing turns up.
SAMPLE_LINES = 12

# The longest name taken: a person's name, not a sentence about them.
MAX_NAME_CHARS = 60

# A speaker label as WhisperX writes it in front of a line.
LABEL = re.compile(r"\[(SPEAKER_\d+)\]:[ \t]?")

# What a name may not be: a label of its own, or a number dressed as one.
_GENERIC = re.compile(r"^(speaker|voice|narrator|unknown|person)[\s_\d]*$",
                      re.IGNORECASE)

SYSTEM = """You identify the speakers of a recording whose transcript tells \
its voices apart.

Each voice is labelled SPEAKER_00, SPEAKER_01 and so on. You are told what \
the recording is (its file and folder names, or the film and the name of \
its commentary track) and shown the opening of the transcript and a sample \
of each voice's lines from the rest of it. The transcript may be in any \
language.

Work out who each voice is from:
- introductions ("Hi, I'm ...", "I'm here with ...", "Welcome, ...", \
"Hallo, ich bin ..."), and names the others call a voice by;
- what is known about the recording: if you can search the web, look it up - \
a film commentary's participants are usually listed by the disc's publisher \
or in reviews, a podcast episode's hosts and guests on its page - and match \
each voice to one of them by what it says (writing the script, directing, \
playing a part, being the host who asks the questions).

Rules:
- A wrong name is worse than none. Set "confidence" to "high" ONLY when the \
transcript itself names the voice, or when the participants are known and \
what the voice says leaves no doubt which of them it is. Otherwise set \
"name" to null.
- Give a person's name only ("Jane Doe"), never a role or a sentence. Two \
labels may be the same person when the voice was split in two.
- Never invent people who are neither named in the transcript nor found in \
what you looked up.

Answer with JSON only, one entry for every label:
{"speakers": [{"label": "SPEAKER_00", "name": "<name or null>", \
"confidence": "high|medium|low", \
"why": "<one sentence: the introduction or source it rests on>"}]}"""

_log = runlog.log
_detail = runlog.detail


def labels(text: str) -> list[str]:
    """The speaker labels in a transcript, in the order they are first
    heard."""
    found: list[str] = []
    for match in LABEL.finditer(text):
        if match.group(1) not in found:
            found.append(match.group(1))
    return found


def _spoken(text: str) -> list[tuple[str, str]]:
    """Every labelled line as (label, what it says), in order: a line's
    timing and anything before its label - a tsv's times, a vtt's cue - are
    not what the model needs."""
    lines = []
    for line in text.splitlines():
        match = LABEL.search(line)
        if match:
            words = line[match.end():].strip()
            if words:
                lines.append((match.group(1), words))
    return lines


def _spread(items: list, count: int) -> list:
    """At most ``count`` of ``items``, evenly spread over them."""
    if len(items) <= count:
        return items
    step = len(items) / count
    return [items[int(index * step)] for index in range(count)]


def speaker_prompt(text: str, about: str) -> str:
    """What the model is told about one transcript: what the recording is,
    its opening, and a sample of each voice's later lines."""
    spoken = _spoken(text)
    opening: list[str] = []
    used = 0
    for label, words in spoken:
        line = "%s: %s" % (label, words)
        if used + len(line) > OPENING_CHARS and opening:
            break
        opening.append(line)
        used += len(line) + 1
    rest = spoken[len(opening):]
    counts = {label: 0 for label in labels(text)}
    for label, _words in spoken:
        counts[label] += 1
    samples = []
    for label in counts:
        later = [words for heard, words in rest if heard == label]
        block = "%s (%d lines in all)" % (label, counts[label])
        if later:
            block += ":\n" + "\n".join("- " + words
                                       for words in _spread(later,
                                                            SAMPLE_LINES))
        else:
            block += ": nothing after the opening"
        samples.append(block)
    sections = [
        "Identify the %d voices of this recording." % len(counts),
        "## The recording\n\n" + (about.strip() or "(nothing known)"),
        "## The opening of the transcript\n\n" + "\n".join(opening),
        "## Each voice's lines from the rest of it\n\n"
        + "\n\n".join(samples),
        "For every label (%s): a name with confidence \"high\", or null."
        % ", ".join(counts),
    ]
    return "\n\n".join(sections) + "\n"


def _clean_name(raw) -> str:
    """A name the guard lets through, or ""."""
    if not isinstance(raw, str):
        return ""
    name = " ".join(raw.split()).strip(" .,;")
    if (not name or len(name) > MAX_NAME_CHARS or _GENERIC.match(name)
            or any(mark in name for mark in ":[]\n")
            or name.lower() in ("null", "none", "unsure", "unknown")):
        return ""
    return name


def parse_answer(answer: str, wanted: Sequence[str]) -> dict[str, str]:
    """The names the model is sure of, by label: only labels the transcript
    has, only a "high" confidence, only a name that is a name. Anything else
    is left out, and its voice stays a numbered speaker."""
    found = llmclient.longest_json(answer)
    if not isinstance(found, dict):
        return {}
    listed = found.get("speakers")
    if not isinstance(listed, list):
        return {}
    names: dict[str, str] = {}
    for entry in listed:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if not isinstance(label, str) or label not in wanted or label in names:
            continue
        if str(entry.get("confidence") or "").strip().lower() != "high":
            continue
        name = _clean_name(entry.get("name"))
        if name:
            names[label] = name
    return names


def relabel(text: str, names: dict[str, str]) -> str:
    """The transcript with every ``[SPEAKER_NN]: `` turned into the voice's
    name, or ``Speaker N`` for a voice without one - numbered from 1 in the
    order the voices are first heard. Where that leaves a single name - one
    voice heard, or every voice named the same person - the labels are taken
    off instead: they would say nothing."""
    named = called(text, names)
    if len(set(named.values())) == 1:
        return LABEL.sub("", text)
    return LABEL.sub(lambda match: "%s: " % named[match.group(1)], text)


def called(text: str, names: dict[str, str]) -> dict[str, str]:
    """What every voice of the transcript is called, by label: its name in
    ``names``, or ``Speaker N`` - numbered from 1 in the order the voices are
    first heard."""
    return {label: names.get(label) or "Speaker %d" % number
            for number, label in enumerate(labels(text), start=1)}


def _ask(system: str, request: str, *,
         models: Sequence[llmclient.Llm] | None,
         log: Callable[[str], None]) -> tuple[str, str]:
    """The first usable model's answer, searching where it can:
    ``(answer, model name)``, or ``("", "")``."""
    if models is None:
        models, why = llmroster.optional(llmroster.SPEAKER_NAMES)
        if not models:
            _detail("  No model asked who the speakers are: %s" % why)
            return "", ""
    tally, spans = modelmeter.Tally(), modelmeter.Spans()
    try:
        for llm in models:
            try:
                searcher = llm.searching(PURPOSE)
                if searcher is not None:
                    with spans.timing():
                        return searcher.ask(system, request, tally), llm.name
                with llm.serving(_detail) as bound, spans.timing():
                    return bound.ask(system, request, tally), llm.name
            except llmclient.LlmError as error:
                log("  No answer about the speakers from %s: %s"
                    % (llm.name, error))
    finally:
        if tally.requests:
            log("  " + modelmeter.rate_line(PURPOSE, spans.seconds, tally))
    return "", ""


def models_asked() -> list[llmclient.Llm]:
    """The models this run may ask who the speakers are, best first: none
    without -A, or with the :data:`SWITCH_VARIABLE` setting off."""
    if not settings.switched_on(SWITCH_VARIABLE):
        return []
    return llmroster.optional(llmroster.SPEAKER_NAMES)[0]


def voices(path: str, about: str, *,
           models: Sequence[llmclient.Llm] | None = None,
           log: Callable[[str], None] = _log) -> dict[str, str]:
    """What every voice of the transcript at ``path`` is called, by label
    (:func:`called`), the file left as it is. ``about`` is what the recording
    is, as the model is told it.

    The model is asked only when the :data:`SWITCH_VARIABLE` setting is on
    and the run has one (-A), and only where more than one voice is heard.
    A transcript with no labels has no voices.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return {}
    return called(text, _model_names(text, path, about, models, log))


def _model_names(text: str, path: str, about: str,
                 models: Sequence[llmclient.Llm] | None,
                 log: Callable[[str], None]) -> dict[str, str]:
    """The names the model is sure of, by label - see :func:`voices`."""
    heard = labels(text)
    if len(heard) < 2:
        return {}
    if not settings.switched_on(SWITCH_VARIABLE):
        _detail("  No model asked who the speakers are: the %s setting is "
                "off" % SWITCH_VARIABLE)
        return {}
    answer, answered_by = _ask(SYSTEM, speaker_prompt(text, about),
                               models=models, log=log)
    if not answer:
        return {}
    names = parse_answer(answer, heard)
    _detail("  %s named %d of %d voices%s: %s"
            % (answered_by, len(names), len(heard),
               (" (%s)" % ", ".join(names.values())) if names else "",
               os.path.basename(path)))
    return names


def name_speakers(path: str, about: str, *,
                  models: Sequence[llmclient.Llm] | None = None,
                  log: Callable[[str], None] = _log) -> dict[str, str]:
    """Put a name - or ``Speaker N`` - in front of every labelled line of the
    transcript at ``path``, in place, as :func:`voices` names them; a single
    voice has its labels taken off (:func:`relabel`). Returns the names the
    model gave, by label. A transcript with no labels is left as it is.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return {}
    if not labels(text):
        return {}
    names = _model_names(text, path, about, models, log)
    _write(path, relabel(text, names))
    return names


def _write(path: str, text: str) -> None:
    """``text`` in place of the file at ``path``, whole or not at all."""
    staged = path + ".part"
    with open(staged, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(staged, path)


def relabel_file(path: str, names: dict[str, str]) -> None:
    """:func:`relabel` the transcript at ``path`` in place - another format
    of the same run, whose labels are the same voices."""
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return
    if labels(text):
        _write(path, relabel(text, names))
