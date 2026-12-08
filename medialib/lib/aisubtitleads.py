"""Asking a language model to spot advert cues in a subtitle when subcleaner
cannot clean it: either because subcleaner has no word list for the language,
or because subcleaner is not installed.

Where subcleaner has a profile for a language it always runs first, and this
module is never asked. Only when subcleaner refuses the language or is absent
are the subtitle's first :data:`HEAD_CUES` and last :data:`TAIL_CUES` cues
shown to a model from the :data:`llmroster.SUBTITLE_ADS` task. The model lists
only cue numbers from those shown cues that are ripper, sync, translator-plug,
or subtitle-site adverts. Any cue number outside the shown window, any non-int
value, or a response that asks to remove too many (or all) cues is refused,
leaving the subtitle untouched.

Several subtitles known together - a film's or an episode's languages - are
asked about in one request (:func:`clean_files`), as many as the
``subtitleAdsBatch`` setting allows for the model, numbered, and the answer
names each one's advert cues by its number. Each is guarded exactly as when
asked alone; a batch that gets no readable answer is asked again one
subtitle at a time.

The ``subtitleAdsLlm`` setting turns this fallback off alone. What the model
was asked is counted (:mod:`medialib.lib.modelmeter`), logged, and recorded
for the run's total.
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass

from medialib.lib import languages, llmbatch, llmclient, llmroster, modelmeter, runlog, settings

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "HEAD_CUES",
    "TAIL_CUES",
    "MAX_REMOVALS",
    "MAX_REMOVAL_FRACTION",
    "MAX_CUE_CHARS",
    "SYSTEM",
    "BATCH_SYSTEM",
    "Cue",
    "SubtitleFile",
    "Result",
    "Job",
    "enabled",
    "parse_subtitle",
    "read_subtitle",
    "render_subtitle",
    "write_subtitle",
    "sample_cues",
    "prompt",
    "batch_prompt",
    "max_removals",
    "parse_ad_cues",
    "parse_batch_ads",
    "metering",
    "clean_file",
    "clean_files",
    "clean",
]

# Whether the model is asked at all: on unless set to off.
SWITCH_VARIABLE = "subtitleAdsLlm"

# What the model's requests are counted under in modelmeter.
PURPOSE = "sub-ads"

# How many cues from the opening and closing of the subtitle are shown.
HEAD_CUES = 20
TAIL_CUES = 20

# Strict sanity caps: never remove more than MAX_REMOVALS cues or more than
# MAX_REMOVAL_FRACTION of the subtitle, and never remove every cue in a file.
MAX_REMOVALS = 10
MAX_REMOVAL_FRACTION = 0.25

# Cap on each cue's text shown in the prompt so a malformed block cannot bloat
# the request.
MAX_CUE_CHARS = 300

# Matches SRT (HH:MM:SS,mmm --> HH:MM:SS,mmm) and WebVTT timing lines.
_TIMING_LINE = re.compile(
    r"^\s*(?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{3}"
)

_RULES = """Remove ONLY cues that are clearly one of:
1. Subtitle website plugs, URLs, or invitations to register, donate, download, \
or advertise (for example OpenSubtitles, Subscene, Addic7ed, Podnapisi, YIFY, \
or any website/domain).
2. Uploader, ripper, encoder, syncer, or fan-translator credits (for example \
"Synced and corrected by ...", "Subtitles by ...", "Translated by ...", \
"Ripped by ...", "Encoded by ...", Telegram/Discord/social handles).
3. Commercial spam, gambling, betting, VPN, or promotional banners injected \
into the subtitle file.

NEVER remove:
- Spoken dialogue, narration, song lyrics, sound descriptions ([music], \
(sighs)), on-screen signs, or title cards.
- The film or show's own opening or closing credits ("Directed by ...", \
"Starring ...", "Based on ...").
When in doubt, keep the cue: losing a real line is worse than leaving an advert.

List ONLY cue numbers from the cues shown to you. Never invent or guess cue \
numbers that were not shown."""

SYSTEM = """You inspect the opening and closing cues of a film or TV subtitle \
file to find advertising and credit-spam cues added by subtitle sites, \
uploaders, rippers, encoders, or syncers - NOT part of the film or show.

""" + _RULES + """

Answer with JSON only, in this form:
{"ads": [1, 2], "why": "one short sentence naming what the removed cues are"}
Use {"ads": [], "why": ""} when none of the shown cues are adverts."""

BATCH_SYSTEM = """You inspect the opening and closing cues of several film or \
TV subtitle files, numbered, to find in each the advertising and credit-spam \
cues added by subtitle sites, uploaders, rippers, encoders, or syncers - NOT \
part of the film or show. Judge each subtitle on its own cues: cue numbers \
belong to the subtitle they are shown under.

""" + _RULES + """

Answer with JSON only, in this form, with one entry for every subtitle shown:
{"subtitles": [{"n": 1, "ads": [1, 2], "why": "one short sentence naming \
what the removed cues are"}, {"n": 2, "ads": [], "why": ""}]}
Use "ads": [] for a subtitle none of whose shown cues are adverts."""

_detail = runlog.detail
_meter_file: str = ""


@dataclass(frozen=True)
class Cue:
    """One timed subtitle cue, numbered sequentially from 1."""

    number: int
    timing: str
    text: str
    identifier: str = ""


@dataclass(frozen=True)
class SubtitleFile:
    """A parsed SRT or WebVTT file, keeping non-cue blocks and format details
    so removing selected cues leaves everything else intact."""

    kind: str  # "srt" or "vtt"
    blocks: tuple[Cue | str, ...]
    encoding: str = "utf-8"
    newline: str = "\n"

    @property
    def cues(self) -> list[Cue]:
        return [block for block in self.blocks if isinstance(block, Cue)]


@dataclass(frozen=True)
class Result:
    """Outcome of asking a model to clean one subtitle file."""

    removed: int
    asked: bool
    why: str = ""


def enabled() -> bool:
    """Whether a run asks the model when subcleaner cannot clean a language:
    on unless the setting says off."""
    return settings.switched_on(SWITCH_VARIABLE)


@contextlib.contextmanager
def metering(path: str) -> Iterator[None]:
    """Record every subtitle-advert model request made inside this block to
    ``path`` (:func:`modelmeter.record`) when a call does not pass its own
    ``meter_file``."""
    global _meter_file
    previous = _meter_file
    _meter_file = path
    try:
        yield
    finally:
        _meter_file = previous


def _decode_bytes(raw: bytes) -> tuple[str, str]:
    """Decode subtitle bytes while remembering the encoding to write back."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1"), "latin-1"


def parse_subtitle(text: str, *, encoding: str = "utf-8") -> SubtitleFile | None:
    """Parse an SRT or WebVTT string into a :class:`SubtitleFile`, or None when
    it has no valid timed cues (so callers never clobber unknown or corrupt
    files)."""
    newline = "\r\n" if "\r\n" in text else "\n"
    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalised.lstrip("\ufeff").strip()
    if not stripped:
        return None
    raw_blocks = re.split(r"\n[ \t]*\n+", stripped)
    first_line = raw_blocks[0].splitlines()[0].strip() if raw_blocks else ""
    kind = "vtt" if first_line.startswith("WEBVTT") else "srt"

    blocks: list[Cue | str] = []
    cue_number = 0
    for index, raw_block in enumerate(raw_blocks):
        lines = raw_block.splitlines()
        if not lines:
            continue
        if kind == "vtt" and index == 0:
            blocks.append(raw_block)
            continue
        timing_at: int | None = None
        if _TIMING_LINE.match(lines[0]):
            timing_at = 0
        elif len(lines) >= 2 and _TIMING_LINE.match(lines[1]):
            if kind == "vtt" or lines[0].strip().isdigit():
                timing_at = 1
        if timing_at is None:
            # Keep WebVTT NOTE/STYLE/REGION blocks verbatim; in SRT, a stray
            # non-cue block is also kept intact rather than dropped.
            blocks.append(raw_block)
            continue
        cue_number += 1
        identifier = lines[0] if timing_at == 1 else ""
        timing = lines[timing_at]
        body = "\n".join(lines[timing_at + 1:])
        blocks.append(Cue(number=cue_number, timing=timing, text=body,
                          identifier=identifier))

    if cue_number == 0:
        return None
    return SubtitleFile(kind=kind, blocks=tuple(blocks), encoding=encoding,
                        newline=newline)


def read_subtitle(path: str) -> SubtitleFile | None:
    """Read and parse ``path`` as SRT or WebVTT; None on read or parse failure."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError:
        return None
    text, encoding = _decode_bytes(raw)
    return parse_subtitle(text, encoding=encoding)


def render_subtitle(sub: SubtitleFile, remove: Collection[int]) -> str:
    """Render ``sub`` with only cue numbers in ``remove`` omitted, renumbering
    SRT cues cleanly from 1 and preserving WebVTT headers and cue identifiers."""
    drop = set(remove)
    rendered: list[str] = []
    next_number = 0
    for block in sub.blocks:
        if not isinstance(block, Cue):
            rendered.append(block)
            continue
        if block.number in drop:
            continue
        next_number += 1
        if sub.kind == "srt":
            lines = [str(next_number), block.timing]
            if block.text:
                lines.append(block.text)
            rendered.append("\n".join(lines))
        else:
            lines = []
            if block.identifier:
                lines.append(block.identifier)
            lines.append(block.timing)
            if block.text:
                lines.append(block.text)
            rendered.append("\n".join(lines))
    out = "\n\n".join(rendered) + "\n"
    if sub.newline != "\n":
        out = out.replace("\n", sub.newline)
    return out


def write_subtitle(path: str, sub: SubtitleFile, remove: Collection[int]) -> bool:
    """Atomically write ``sub`` without the cues in ``remove`` to ``path``.
    Never leaves a half-written file behind; returns False on write failure."""
    rendered = render_subtitle(sub, remove)
    try:
        data = rendered.encode(sub.encoding)
    except UnicodeEncodeError:
        data = rendered.encode("utf-8")
    target = os.path.abspath(path)
    directory = os.path.dirname(target)
    tmp_path = ""
    try:
        mode = os.stat(target).st_mode & 0o777
    except OSError:
        mode = None
    try:
        descriptor, tmp_path = tempfile.mkstemp(
            dir=directory, prefix=".subtitleads.", suffix=".tmp")
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
        if mode is not None:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        os.replace(tmp_path, target)
        return True
    except OSError:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False


def sample_cues(cues: Sequence[Cue], head: int = HEAD_CUES,
                tail: int = TAIL_CUES) -> tuple[list[Cue], list[Cue]]:
    """The first ``head`` and last ``tail`` cues, with no duplicates when the
    file is short enough that the two windows meet or overlap.

    When ``len(cues) <= head + tail``, returns ``(list(cues), [])`` so every
    cue appears once.
    """
    if len(cues) <= head + tail:
        return list(cues), []
    return list(cues[:head]), list(cues[-tail:])


def _language_label(language_code: str) -> str:
    code = (language_code or "").strip()
    if not code:
        return "unknown"
    info = languages.language(code)
    if info is not None:
        return "%s (%s)" % (info.sub_word, code)
    return code


def _format_cue(cue: Cue) -> str:
    text = " / ".join(line.strip() for line in cue.text.splitlines() if line.strip())
    if len(text) > MAX_CUE_CHARS:
        text = text[:MAX_CUE_CHARS] + "..."
    return "[%d] %s\n%s" % (cue.number, cue.timing.strip(), text or "(empty)")


def prompt(head_cues: Sequence[Cue], tail_cues: Sequence[Cue],
           language_code: str, total_cues: int) -> str:
    """Build the user prompt showing only the sampled head and tail cues."""
    sections = ["Identify advert cues in this subtitle file."]
    sections.extend(_subtitle_sections(head_cues, tail_cues, language_code,
                                       total_cues, "##"))
    return "\n\n".join(sections) + "\n"


def _subtitle_sections(head_cues: Sequence[Cue], tail_cues: Sequence[Cue],
                       language_code: str, total_cues: int,
                       heading: str) -> list[str]:
    """One subtitle's language, cue count and sampled cues, under headings
    of ``heading``'s level."""
    sections = ["Language: %s\nTotal cues in file: %d" % (
        _language_label(language_code), total_cues)]
    if not tail_cues:
        sections.append("%s All %d cues\n\n%s" % (
            heading, len(head_cues),
            "\n\n".join(_format_cue(cue) for cue in head_cues)))
    else:
        omitted = max(0, total_cues - len(head_cues) - len(tail_cues))
        sections.append("%s First %d cues\n\n%s" % (
            heading, len(head_cues),
            "\n\n".join(_format_cue(cue) for cue in head_cues)))
        sections.append("(... %d middle cues omitted ...)" % omitted)
        sections.append("%s Last %d cues\n\n%s" % (
            heading, len(tail_cues),
            "\n\n".join(_format_cue(cue) for cue in tail_cues)))
    return sections


def batch_prompt(subtitles: Sequence[tuple[Sequence[Cue], Sequence[Cue], str,
                                           int]]) -> str:
    """Build the user prompt for several subtitles - each its sampled head
    and tail cues, its language and its total cue count - numbered from 1 as
    the answer names them."""
    sections = ["Identify advert cues in each of these %d subtitle files."
                % len(subtitles)]
    for number, (head_cues, tail_cues, language_code, total_cues) in enumerate(
            subtitles, 1):
        sections.append("## Subtitle %d" % number)
        sections.extend(_subtitle_sections(head_cues, tail_cues, language_code,
                                           total_cues, "###"))
    return "\n\n".join(sections) + "\n"


def max_removals(total_cues: int) -> int:
    """The strict upper bound on how many cues may be removed from a subtitle
    with ``total_cues`` cues. Never allows removing all cues."""
    if total_cues <= 1:
        return 0
    by_fraction = max(1, int(total_cues * MAX_REMOVAL_FRACTION))
    return min(MAX_REMOVALS, by_fraction, total_cues - 1)


def parse_ad_cues(answer: str, allowed: Collection[int],
                  total_cues: int) -> tuple[list[int], str, str]:
    """Strictly parse and guard the model's JSON answer.

    Returns ``(cue_numbers, why, refusal)``:
    - ``cue_numbers``: sorted unique valid cue numbers strictly inside
      ``allowed`` (rejects non-int, ``bool``, and any number outside
      ``allowed``).
    - ``why``: the model's brief explanation, whitespace-normalised.
    - ``refusal``: non-empty when the response tried to remove all cues or more
      than :func:`max_removals` allows, in which case ``cue_numbers`` is ``[]``.
    """
    found = llmclient.longest_json(answer)
    if not isinstance(found, dict):
        return [], "", "answer held no JSON object"
    return _guard(found, allowed, total_cues)


def _guard(found: dict, allowed: Collection[int],
           total_cues: int) -> tuple[list[int], str, str]:
    """:func:`parse_ad_cues` for one subtitle's answer, already read as a
    JSON object holding its ``ads`` and ``why``."""
    raw_ads = found.get("ads")
    if not isinstance(raw_ads, list):
        return [], "", "answer JSON had no 'ads' list"
    why = " ".join(str(found.get("why") or "").split())

    allowed_set = set(allowed)
    kept: list[int] = []
    seen: set[int] = set()
    for item in raw_ads:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if item not in allowed_set or item in seen:
            continue
        seen.add(item)
        kept.append(item)
    kept.sort()

    if not kept:
        return [], why, ""

    if total_cues <= 1 or len(kept) >= total_cues:
        return [], why, ("model suggested removing all %d of %d cues - refused"
                         % (len(kept), total_cues))
    cap = max_removals(total_cues)
    if len(kept) > cap:
        return [], why, ("model suggested removing %d of %d cues (cap %d) - "
                         "refused" % (len(kept), total_cues, cap))
    return kept, why, ""


def parse_batch_ads(answer: str, samples: Sequence[tuple[Collection[int], int]]
                    ) -> dict[int, tuple[list[int], str, str]] | None:
    """Strictly parse the model's JSON answer about several subtitles, each
    given as (the cue numbers shown of it, its total cue count) and numbered
    from 1: each subtitle's :func:`parse_ad_cues` outcome by its number.

    An entry whose number is not one shown, repeats an earlier one, or is not
    a JSON object is dropped, as is a subtitle the answer leaves out. None
    when the answer holds no JSON object with a ``subtitles`` list."""
    found = llmclient.longest_json(answer)
    if not isinstance(found, dict):
        return None
    listed = found.get("subtitles")
    if not isinstance(listed, list):
        return None
    outcomes: dict[int, tuple[list[int], str, str]] = {}
    for entry in listed:
        if not isinstance(entry, dict):
            continue
        number = entry.get("n")
        if (not isinstance(number, int) or isinstance(number, bool)
                or not 1 <= number <= len(samples) or number in outcomes):
            continue
        allowed, total_cues = samples[number - 1]
        outcomes[number] = _guard(entry, allowed, total_cues)
    return outcomes


@dataclass(frozen=True)
class Job:
    """One subtitle to clean: its file, its language, and where what is said
    of it goes."""

    srt: str
    language_code: str
    log: Callable[[str], None]


@dataclass(frozen=True)
class _Sample:
    """A subtitle read for asking: the file, and the cues shown of it."""

    sub: SubtitleFile
    head: list[Cue]
    tail: list[Cue]

    @property
    def total(self) -> int:
        return len(self.sub.cues)

    @property
    def allowed(self) -> set[int]:
        return {cue.number for cue in self.head} | {cue.number for cue in self.tail}


def _models(models: Sequence[llmclient.Llm] | None
            ) -> Sequence[llmclient.Llm] | None:
    """The models to ask, or None when none is: the setting is off, or the
    roster has none for the task."""
    if not enabled():
        _detail("    No model asked for subtitle adverts: the %s setting is off"
                % SWITCH_VARIABLE)
        return None
    if models is None:
        models, why_none = llmroster.optional(llmroster.SUBTITLE_ADS)
        if not models:
            _detail("    No model asked for subtitle adverts: %s" % why_none)
            return None
    return models


def _sample(srt: str) -> _Sample | None:
    """``srt`` read and sampled, or None when it cannot be read or has fewer
    than two cues."""
    sub = read_subtitle(srt)
    if sub is None or len(sub.cues) < 2:
        return None
    head_cues, tail_cues = sample_cues(sub.cues)
    return _Sample(sub, head_cues, tail_cues)


def _ask(models: Sequence[llmclient.Llm], system: str, request: str,
         log: Callable[[str], None], meter_file: str) -> tuple[str, str]:
    """The first answer a model in ``models`` gives, and which model gave it;
    ("", "") when all fail. Each failure is said through ``log``, and the
    requests are counted and recorded."""
    tally, spans = modelmeter.Tally(), modelmeter.Spans()
    answer = ""
    used_model = ""
    target_meter = meter_file or _meter_file
    try:
        for llm in models:
            try:
                with llm.serving(_detail) as bound:
                    with spans.timing():
                        answer = bound.ask(system, request, tally)
                    used_model = bound.model or llm.name
                break
            except llmclient.LlmError as error:
                log("subtitle advert model (%s) failed: %s" % (llm.name, error))
    finally:
        if tally.requests:
            _detail("    " + modelmeter.rate_line(PURPOSE, spans.seconds, tally))
        if target_meter:
            modelmeter.record(target_meter, spans, tally)
    return answer, used_model


def _settle(srt: str, sample: _Sample, outcome: tuple[list[int], str, str],
            used_model: str, log: Callable[[str], None]) -> Result:
    """Carry out what the model answered of one subtitle - its guarded
    (cue numbers, why, refusal) - and say what came of it."""
    to_remove, why, refusal = outcome
    if refusal:
        log("WARNING: model (%s) %s - left untouched" % (used_model, refusal))
        return Result(0, True, why)
    if not to_remove:
        log("model (%s) found no advert cues%s" % (
            used_model, ": " + why if why else ""))
        return Result(0, True, why)
    if not write_subtitle(srt, sample.sub, to_remove):
        log("WARNING: model (%s) found %d advert cue%s, but could not write "
            "the cleaned subtitle - left untouched" % (
                used_model, len(to_remove), "" if len(to_remove) == 1 else "s"))
        return Result(0, True, why)
    log("model (%s) removed %d advert cue%s%s" % (
        used_model, len(to_remove), "" if len(to_remove) == 1 else "s",
        ": " + why if why else ""))
    return Result(len(to_remove), True, why)


def clean_file(srt: str, language_code: str, log: Callable[[str], None], *,
               models: Sequence[llmclient.Llm] | None = None,
               meter_file: str = "") -> Result:
    """Ask a language model to spot and remove advert cues from ``srt`` in
    place, returning a :class:`Result` with how many cues went and whether a
    model actually inspected the file."""
    models = _models(models)
    if models is None:
        return Result(0, False)
    sample = _sample(srt)
    if sample is None:
        return Result(0, False)
    return _clean_sampled(Job(srt, language_code, log), sample, models,
                          meter_file)


def _clean_sampled(job: Job, sample: _Sample, models: Sequence[llmclient.Llm],
                   meter_file: str) -> Result:
    """:func:`clean_file` for a subtitle already read and sampled."""
    request = prompt(sample.head, sample.tail, job.language_code, sample.total)
    answer, used_model = _ask(models, SYSTEM, request, job.log, meter_file)
    if not answer:
        return Result(0, False)
    return _settle(job.srt, sample,
                   parse_ad_cues(answer, sample.allowed, sample.total),
                   used_model, job.log)


def clean_files(jobs: Sequence[Job], *,
                models: Sequence[llmclient.Llm] | None = None,
                meter_file: str = "") -> list[Result]:
    """:func:`clean_file` for several subtitles, a :class:`Result` for each
    in order, asking about them together, numbered, the answer naming each
    one's advert cues by its number. They are shared out among as many
    requests at once as the first model takes (:meth:`llmclient.Llm.lanes`), none
    holding more than the task batches for it (:func:`llmroster.batch_size`:
    up to the ``subtitleAdsBatch`` setting, fewer for a small window).

    Each subtitle's cues are guarded as strictly as when it is asked alone.
    A batch no model answered, or whose answer cannot be read, is asked
    again one subtitle at a time, as is a subtitle its batch's answer left
    out; an entry for a subtitle not in the batch is dropped."""
    results = [Result(0, False)] * len(jobs)
    if not jobs:
        return results
    models = _models(models)
    if models is None:
        return results
    sampled = [(index, sample) for index, job in enumerate(jobs)
               for sample in [_sample(job.srt)] if sample is not None]
    first = models[0] if models else None
    count = llmroster.batch_size(llmroster.SUBTITLE_ADS, first)
    lanes = first.lanes() if first else 1

    def ask(batch: Sequence[tuple[int, _Sample]]) -> None:
        outcomes = None
        used_model = ""
        if len(batch) > 1:
            _detail("    Asking a model about %d subtitles' adverts at once"
                    % len(batch))
            request = batch_prompt([
                (sample.head, sample.tail, jobs[index].language_code,
                 sample.total) for index, sample in batch])
            answer, used_model = _ask(models, BATCH_SYSTEM, request, _detail,
                                      meter_file)
            outcomes = parse_batch_ads(
                answer, [(sample.allowed, sample.total)
                         for _index, sample in batch]) if answer else None
            if outcomes is None:
                _detail("    No answer about the %d subtitles together - "
                        "asking one at a time" % len(batch))
        for number, (index, sample) in enumerate(batch, 1):
            job = jobs[index]
            if outcomes is not None and number in outcomes:
                results[index] = _settle(job.srt, sample, outcomes[number],
                                         used_model, job.log)
            else:
                results[index] = _clean_sampled(job, sample, models, meter_file)

    llmclient.at_once(llmbatch.spread(sampled, count, lanes), ask, lanes)
    return results


def clean(srt: str, language_code: str, log: Callable[[str], None], *,
          models: Sequence[llmclient.Llm] | None = None,
          meter_file: str = "") -> int:
    """Take advert cues identified by a language model out of ``srt`` in place,
    and return how many cues went: 0 when none were found, the setting is off,
    or no model was available."""
    return clean_file(srt, language_code, log, models=models,
                      meter_file=meter_file).removed
