"""Ask a language model about ambiguous movie folders, differing cuts, and
the editions a named film's stray words carry.

Three situations leave ``ingest-movies`` unable to settle names by rules
alone:

1. An ambiguous film folder holds stray video files that name rules cannot
   assign (another cut, a sequel, a different film, or an extra).
2. Two cuts of the same film differ by more than a minute
   (:func:`medialib.lib.plexcompare.different_versions`) without edition tags
   saying which cut each one is.
3. A named film's files carry words past its name - a cut, a restoration, a
   download's own marks - that the vocabulary shipped with the code
   (:mod:`medialib.lib.editions`) settles neither way.

For the first two the model's proposals are **suggestions only**: they are
logged in the run's output and written into ``ingest-movies-ambiguous-*.txt``
for a person to act on. For the third (:func:`name_editions`) the answers
are the naming: the caller writes the sanitized ones into the files' names,
and an empty answer leaves the words standing under the id tag. Either way
nothing here renames or moves a file itself.

Every proposal is strictly validated before it is accepted:

* Referenced files MUST match one of the exact file names supplied in the
  request.
* Stray classifications MUST be one of :data:`STRAY_KINDS`.
* Suggested edition names are sanitized so they contain no path separators,
  braces, or control characters and stay within :data:`MAX_EDITION_CHARS`.

Switched off by ``ambiguousEditionsLlm=off`` (:data:`SWITCH_VARIABLE`). Only a
model that can search the web is asked (the ``ambiguous-editions`` task in
:mod:`medialib.lib.llmroster`).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from medialib.lib import (
    durationcheck,
    filmfolders,
    formatting,
    llmclient,
    llmladder,
    llmroster,
    modelmeter,
    plexnames,
    runlog,
    settings,
)
from medialib.lib.visibletext import one_line

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "STRAY_KINDS",
    "MAX_LISTED_FILES",
    "MAX_EDITION_CHARS",
    "MAX_REASON_CHARS",
    "StrayProposal",
    "CutInfo",
    "CutProposal",
    "EditionProposal",
    "enabled",
    "models_available",
    "sanitize_edition",
    "stray_prompt",
    "parse_strays",
    "classify_strays",
    "cuts_prompt",
    "parse_cuts",
    "identify_cuts",
    "research_cuts",
    "editions_prompt",
    "parse_editions",
    "name_editions",
    "format_stray_proposal",
    "format_cut_proposal",
    "format_edition_proposal",
    "format_stray_report_lines",
    "format_cut_report_lines",
    "suggest_for_ambiguous",
]

# The setting that switches the model off. Read each time so tests can flip it
# through the environment.
SWITCH_VARIABLE = "ambiguousEditionsLlm"

# Passed to Llm.searching and modelmeter.rate_line.
PURPOSE = "editions"

# Allowed classifications for a stray video file inside an ambiguous folder.
STRAY_KINDS = ("same_film_edition", "sequel", "another_film", "extra",
               "unsure")

# Cap on directory entries included in a folder prompt.
MAX_LISTED_FILES = 200

# Bounds on sanitized edition labels and explanations.
MAX_EDITION_CHARS = 80
MAX_REASON_CHARS = 300

# The most scenes, or seconds of them, two cuts are believed to differ by.
MAX_FIGURE = 36000

# Words a model may emit in an edition field to mean "no edition known".
_UNSURE_WORDS = frozenset({"unsure", "unknown", "none", "n/a", "na", "null"})

# Matches a wrapped Plex edition tag such as "{edition-Director's Cut}".
_WRAPPED_EDITION_RE = re.compile(r"^\{\s*edition\s*[-:]\s*(.*?)\s*\}$",
                                 re.IGNORECASE)

# Characters forbidden in a sanitized edition name (path separators and braces).
_FORBIDDEN_EDITION_CHARS = frozenset("/\\{}")

# What an edition tag may name, in the same words in both system prompts
# below so the two cannot drift apart: the film's own cut or version, and
# never the downloaded file the film happens to sit in.
_EDITION_RULES = """\
Keep download details, file details, file formats etc. out of edition tags:
not a resolution, an audio track or codec, a source (Blu-ray, DVD,
streaming, broadcast), an encoder or a release group. Edition tags are
exclusively about the movie, never the file. It is normal that in many
cases there is no edition tag at all."""

STRAY_SYSTEM = """\
You are classifying stray video files inside a movie folder that automated
filename rules could not resolve.

You may search the web to check film titles, foreign or alternative titles,
sequels, spin-offs, cuts/editions, and bonus features.

For each stray video file listed, classify it as exactly one of:
- "same_film_edition": another cut, restoration, release, or language version
  of this folder's film. Also provide "edition": a short, clean edition name
  for a Plex {edition-...} tag (e.g. "Director's Cut", "Extended",
  "Unrated", "Colorized", "German"), or "" if you cannot name the edition.
- "sequel": a sequel, prequel, or other installment in the same series
  (belongs in its own film folder).
- "another_film": a different film altogether (belongs in its own folder).
- "extra": bonus material, featurette, making-of, interview, trailer, deleted
  scene, or short (belongs in a bonus subfolder).
- "unsure": uncertain; do not guess when evidence is weak.

""" + _EDITION_RULES + """

Echo each file's exact name from the prompt. Do not invent file names.

Reply with JSON only, no prose around it:
{"files": [{"file": "<exact file name>",
            "kind": "same_film_edition|sequel|another_film|extra|unsure",
            "edition": "<short edition name or empty>",
            "reason": "<one concise sentence>"}]}"""

CUTS_SYSTEM = """\
You are identifying which known cut or edition of a film each video file is,
given the film's title, year, TMDb/IMDb id, file names, and exact runtimes.

You may search the web (IMDb alternate versions, TMDb, DVDCompare,
Movie-Censorship, Wikipedia) to match each runtime against known cuts of this
film (for example: "Theatrical", "Director's Cut", "Extended", "Unrated",
"Final Cut", "International", "Special Edition", "Workprint").

""" + _EDITION_RULES + """ Two downloads of one cut are that cut, whatever
their quality.

A wrong edition name is worse than saying unsure: if the runtimes do not
clearly match known cuts of the film, set "edition" to "unsure".

Echo each cut's exact file name from the prompt. Do not invent file names.

Reply with JSON only, no prose around it:
{"cuts": [{"file": "<exact file name>",
           "edition": "<short edition name or unsure>",
           "reason": "<one concise sentence citing the matched runtime or why unsure>"}]}"""

# Added to the above where the files are the cuts of one film, and how much they
# differ by is wanted as well.
DIFFERENCES_SYSTEM = CUTS_SYSTEM + """

The files are cuts of the same film. For every file but the longest, also look up
what is published about how it differs from the longest one's cut, and add to its
object:
  "scenes": <how many scenes differ, 0 if nothing says>,
  "seconds": <how long the differing scenes are together, in seconds, 0 if nothing says>,
  "source": "<the address of the page that says so, or empty>"
Give only what a source says. Never work it out from the runtimes above, and give
0 where the source describes other cuts than these."""

EDITIONS_SYSTEM = """\
You are naming the editions of a film in a personal video library. Some of
its video files carry words beyond the film's name - a cut, a restoration,
a colouring, a language version, or simply what the download said about
itself. You may search the web (TMDb, IMDb alternate versions, DVDCompare,
Movie-Censorship, Wikipedia) to check what a cut of this film is called.

For each listed file, say which cut or version of the film it is when the
words say: give the short, clean edition name for a Plex {edition-...} tag
(e.g. "Director's Cut", "Extended", "Colorized", "German"), or "" when the
words name no cut of the film - they describe the file rather than the
film, or you cannot tell. A wrong edition name is worse than none.

""" + _EDITION_RULES + """

Echo each file's exact name from the prompt. Do not invent file names.

Reply with JSON only, no prose around it:
{"editions": [{"file": "<exact file name>",
               "edition": "<short edition name or empty>",
               "reason": "<one concise sentence>"}]}"""


@dataclass(frozen=True)
class StrayProposal:
    """One stray video file's classification suggested by the model."""

    file: str
    kind: str
    edition: str = ""
    reason: str = ""


@dataclass(frozen=True)
class CutInfo:
    """One version of a film held up against another cut."""

    file: str
    seconds: float
    edition: str = ""
    role: str = ""


@dataclass(frozen=True)
class CutProposal:
    """One cut's suggested edition name, or unsure. ``scenes`` and ``seconds`` are how
    much it is published to differ from the longest cut, 0 where nothing says, and
    ``source`` the page that says so."""

    file: str
    edition: str = ""
    unsure: bool = False
    reason: str = ""
    scenes: int = 0
    seconds: float = 0.0
    source: str = ""


@dataclass(frozen=True)
class EditionProposal:
    """One file's named edition, or none: ``edition`` is empty where the
    words carried by its name say no cut of the film, and the caller then
    leaves them standing."""

    file: str
    edition: str = ""
    reason: str = ""


def enabled() -> bool:
    """Whether a run asks the model at all: unless the setting says off."""
    return settings.switched_on(SWITCH_VARIABLE)


def models_available() -> bool:
    """Whether this run could ask the model what an edition of a film is:
    -A given, the setting on, and a web-capable model on the roster. A run
    that could ask does not let the renaming rules settle an edition on
    their own (:mod:`medialib.lib.tmdblookup`)."""
    if not enabled():
        return False
    return bool(_resolve_searchers(None))


def _detail(message: str) -> None:
    """Why no model was asked - quiet unless verbose, like aicover."""
    if runlog.verbosity() >= runlog.VERBOSE:
        runlog.detail(message)


def _clean_reason(value: object) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = one_line(value)
    if len(cleaned) > MAX_REASON_CHARS:
        cleaned = cleaned[:MAX_REASON_CHARS].rstrip()
    return cleaned


def sanitize_edition(value: object) -> str:
    """Clean a model-suggested edition name for safe display as
    ``{edition-...}``.

    Strips wrapping ``{edition-...}`` if present, removes path separators,
    braces, and control characters, collapses whitespace, rejects placeholder
    words such as ``"unsure"``, takes out what a download says about its own
    file (:func:`medialib.lib.plexnames.without_download_details`), and caps
    length at :data:`MAX_EDITION_CHARS`. Returns ``""`` when nothing valid
    remains.
    """
    if not isinstance(value, str):
        return ""
    text = one_line(value)
    wrapped = _WRAPPED_EDITION_RE.match(text)
    if wrapped:
        text = wrapped.group(1).strip()
    if not text or text.casefold() in _UNSURE_WORDS:
        return ""
    # Remove path separators and braces so no edition label can smuggle paths
    # or break Plex's {edition-...} syntax.
    text = "".join(" " if ch in _FORBIDDEN_EDITION_CHARS else ch for ch in text)
    text = " ".join(text.split()).strip(plexnames.SEPARATORS + " -_.,:;")
    if not text or text.casefold() in _UNSURE_WORDS:
        return ""
    if not any(ch.isalnum() for ch in text):
        return ""
    text = plexnames.without_download_details(text)
    if not any(ch.isalnum() for ch in text):
        return ""
    if len(text) > MAX_EDITION_CHARS:
        text = text[:MAX_EDITION_CHARS].rstrip(plexnames.SEPARATORS + " -_.,:;")
    return text


def _format_runtime(seconds: float) -> str:
    """Human-readable runtime with both minutes and clock form."""
    rounded = int(round(seconds))
    minutes, rem = divmod(rounded, 60)
    return "%dm %02ds (%s, %ds)" % (
        minutes, rem, formatting.fmt_clock(seconds), rounded)


def _folder_entries(folder_path: str) -> list[str]:
    """Files directly inside ``folder_path`` with human-readable sizes, capped
    at :data:`MAX_LISTED_FILES`."""
    try:
        entries = sorted(os.listdir(folder_path))
    except OSError:
        return []
    shown: list[str] = []
    for name in entries[:MAX_LISTED_FILES]:
        full = os.path.join(folder_path, name)
        try:
            if os.path.isdir(full):
                shown.append("  %s/" % name)
            else:
                shown.append("  %s  (%s)" % (
                    name, formatting.fmt_bytes(os.path.getsize(full))))
        except OSError:
            shown.append("  %s" % name)
    if len(entries) > MAX_LISTED_FILES:
        shown.append("  ... (%d more)" % (len(entries) - MAX_LISTED_FILES))
    return shown


def stray_prompt(folder_path: str, reason: str, strays: Sequence[str], *,
                 title: str = "", year: str = "", tag: str = "",
                 all_files: Sequence[str] | None = None,
                 runtimes: Mapping[str, float] | None = None) -> str:
    """Build the user prompt for classifying stray video files in an ambiguous
    movie folder."""
    folder_name = os.path.basename(folder_path.rstrip("/\\")) or folder_path
    parent_name = os.path.basename(os.path.dirname(folder_path.rstrip("/\\")))
    lines = ["Folder: %s" % folder_name]
    if parent_name:
        lines.append("Parent folder: %s" % parent_name)
    if title:
        lines.append("Film title: %s" % title)
    if year:
        lines.append("Year: %s" % year)
    if tag:
        lines.append("ID tag: %s" % tag)
    if reason:
        lines.append("Flagged because: %s" % reason)

    if all_files is not None:
        listed = ["  %s" % name for name in all_files[:MAX_LISTED_FILES]]
        if len(all_files) > MAX_LISTED_FILES:
            listed.append("  ... (%d more)" % (len(all_files) - MAX_LISTED_FILES))
    else:
        listed = _folder_entries(folder_path)
    if listed:
        lines.append("")
        lines.append("All files in folder:")
        lines.extend(listed)

    lines.append("")
    lines.append("Stray video files to classify (use these exact file names):")
    for name in strays:
        seconds = (runtimes or {}).get(name, 0.0)
        if seconds > 0:
            lines.append("  - %s  [runtime: %s]" % (
                name, _format_runtime(seconds)))
        else:
            lines.append("  - %s" % name)
    return "\n".join(lines)


def parse_strays(answer: str,
                 allowed_files: Sequence[str]) -> list[StrayProposal]:
    """Parse and strictly validate the model's stray-file classifications.

    Every returned proposal has ``file`` equal to one of ``allowed_files``,
    ``kind`` in :data:`STRAY_KINDS`, and a sanitized ``edition`` (kept only
    for ``same_film_edition``). Unrecognized files or invalid kinds are
    dropped.
    """
    data = llmclient.longest_json(answer)
    if isinstance(data, dict):
        items = data.get("files")
    elif isinstance(data, list):
        items = data
    else:
        return []
    if not isinstance(items, list):
        return []

    allowed = set(allowed_files)
    by_file: dict[str, StrayProposal] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("file")
        if not isinstance(name, str) or name not in allowed or name in by_file:
            continue
        raw_kind = item.get("kind")
        if not isinstance(raw_kind, str):
            continue
        kind = raw_kind.strip().lower()
        if kind not in STRAY_KINDS:
            continue
        edition = (sanitize_edition(item.get("edition"))
                   if kind == "same_film_edition" else "")
        reason = _clean_reason(item.get("reason"))
        by_file[name] = StrayProposal(
            file=name, kind=kind, edition=edition, reason=reason)

    return [by_file[name] for name in allowed_files if name in by_file]


def cuts_prompt(title: str, year: str, cuts: Sequence[CutInfo], *,
                tmdb: str = "", imdb: str = "") -> str:
    """Build the user prompt for identifying known cuts/editions from file
    names and runtimes."""
    lines: list[str] = []
    if title:
        lines.append("Film title: %s" % title)
    if year:
        lines.append("Year: %s" % year)
    if tmdb:
        lines.append("TMDb id: %s" % tmdb)
    if imdb:
        lines.append("IMDb id: %s" % imdb)
    lines.append("")
    lines.append("Cuts to identify (use these exact file names):")
    for cut in cuts:
        bits = ["runtime: %s" % _format_runtime(cut.seconds)]
        if cut.edition:
            bits.append("existing edition tag: %s" % cut.edition)
        if cut.role:
            bits.append("copy: %s" % cut.role)
        lines.append("  - %s  [%s]" % (cut.file, "; ".join(bits)))
    if len(cuts) >= 2:
        runtimes = [cut.seconds for cut in cuts if cut.seconds > 0]
        if len(runtimes) >= 2:
            gap = max(runtimes) - min(runtimes)
            lines.append("")
            lines.append("Runtime difference: %s" % _format_runtime(gap))
    return "\n".join(lines)


def editions_prompt(title: str, year: str, tag: str, files: Sequence[str],
                    runtimes: Mapping[str, float] | None = None) -> str:
    """Build the user prompt for naming the editions that a set of files'
    stray words carry."""
    lines: list[str] = []
    if title:
        lines.append("Film title: %s" % title)
    if year:
        lines.append("Year: %s" % year)
    if tag:
        lines.append("ID tag: %s" % tag)
    lines.append("")
    lines.append("Video files carrying words beyond the film's name "
                 "(use these exact file names):")
    for name in files:
        seconds = (runtimes or {}).get(name, 0.0)
        if seconds > 0:
            lines.append("  - %s  [runtime: %s]" % (
                name, _format_runtime(seconds)))
        else:
            lines.append("  - %s" % name)
    return "\n".join(lines)


def parse_cuts(answer: str,
               allowed_files: Sequence[str]) -> list[CutProposal]:
    """Parse and strictly validate the model's cut/edition proposals.

    Every returned proposal has ``file`` equal to one of ``allowed_files``.
    Any unrecognized file name is dropped. An empty, null, or ``"unsure"``
    edition becomes ``CutProposal(..., edition="", unsure=True)``.
    """
    data = llmclient.longest_json(answer)
    if isinstance(data, dict):
        items = data.get("cuts")
    elif isinstance(data, list):
        items = data
    else:
        return []
    if not isinstance(items, list):
        return []

    allowed = set(allowed_files)
    by_file: dict[str, CutProposal] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("file")
        if not isinstance(name, str) or name not in allowed or name in by_file:
            continue
        if "edition" not in item and item.get("unsure") is not True:
            continue
        edition = ("" if item.get("unsure") is True
                   else sanitize_edition(item.get("edition")))
        source = _source(item.get("source"))
        by_file[name] = CutProposal(
            file=name, edition=edition, unsure=not edition,
            reason=_clean_reason(item.get("reason")), source=source,
            # A figure without the page it is from is a guess.
            scenes=int(_figure(item.get("scenes"))) if source else 0,
            seconds=_figure(item.get("seconds")) if source else 0.0)

    return [by_file[name] for name in allowed_files if name in by_file]


def parse_editions(answer: str,
                   allowed_files: Sequence[str]) -> list[EditionProposal]:
    """Parse and strictly validate the model's edition namings.

    Every returned proposal has ``file`` equal to one of ``allowed_files``,
    and its ``edition`` sanitized - empty where the answer named no cut of
    the film, which is an answer and not a failure. Unrecognized files and
    malformed entries are dropped.
    """
    data = llmclient.longest_json(answer)
    if isinstance(data, dict):
        items = data.get("editions")
    elif isinstance(data, list):
        items = data
    else:
        return []
    if not isinstance(items, list):
        return []

    allowed = set(allowed_files)
    by_file: dict[str, EditionProposal] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("file")
        if not isinstance(name, str) or name not in allowed or name in by_file:
            continue
        by_file[name] = EditionProposal(
            file=name,
            edition=sanitize_edition(item.get("edition")),
            reason=_clean_reason(item.get("reason")))

    return [by_file[name] for name in allowed_files if name in by_file]


def _figure(value: object) -> float:
    """A count or a length a model gave, 0 for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value) if 0 < value < MAX_FIGURE else 0.0


def _source(value: object) -> str:
    text = _clean_reason(value)
    return text if re.fullmatch(r"https?://\S+", text) else ""


def format_stray_proposal(proposal: StrayProposal) -> str:
    """One-line human-readable suggestion for a stray video file."""
    label = proposal.kind
    if proposal.kind == "same_film_edition" and proposal.edition:
        label = "%s ({edition-%s})" % (proposal.kind, proposal.edition)
    line = 'model suggestion for "%s": %s' % (proposal.file, label)
    if proposal.reason:
        line += " - " + proposal.reason
    return line


def format_cut_proposal(proposal: CutProposal) -> str:
    """One-line human-readable suggestion for a film cut/edition."""
    label = ("unsure" if proposal.unsure or not proposal.edition
             else "{edition-%s}" % proposal.edition)
    line = 'model suggestion for "%s": %s' % (proposal.file, label)
    if proposal.reason:
        line += " - " + proposal.reason
    return line


def format_edition_proposal(proposal: EditionProposal) -> str:
    """One-line human-readable line for a file's named edition. Unlike the
    suggestions for ambiguous folders and differing cuts, the answers here
    are written into the files' names - an empty one leaves them as they
    are."""
    label = ("no edition named" if not proposal.edition
             else "{edition-%s}" % proposal.edition)
    line = 'model answer for "%s": %s' % (proposal.file, label)
    if proposal.reason:
        line += " - " + proposal.reason
    return line


def format_stray_report_lines(proposals: Sequence[StrayProposal]) -> list[str]:
    """Lines ready to embed under an ambiguous folder in
    ``ingest-movies-ambiguous-*.txt``."""
    return [format_stray_proposal(proposal) for proposal in proposals]


def format_cut_report_lines(proposals: Sequence[CutProposal]) -> list[str]:
    """Lines ready to embed under a differing-cut entry in
    ``ingest-movies-ambiguous-*.txt``."""
    return [format_cut_proposal(proposal) for proposal in proposals]


def _resolve_searchers(
    searchers: Sequence[llmclient.Llm] | None,
) -> Sequence[llmclient.Llm]:
    """Return the models to try, or an empty sequence if none are available."""
    if searchers is not None:
        return searchers
    ladder, why = llmroster.optional(llmroster.AMBIGUOUS_EDITIONS)
    if not ladder:
        _detail("    No model asked for ambiguous editions: %s" % why)
        return ()
    return ladder


def _ask(system: str, request: str, *,
         searchers: Sequence[llmclient.Llm] | None = None,
         meter_file: str = "",
         log: Callable[[str], None] = runlog.log,
         tally: modelmeter.Tally | None = None,
         spans: modelmeter.Spans | None = None) -> str:
    """Send one request through the web-capable ladder, metering and recording
    usage."""
    ladder = _resolve_searchers(searchers)
    if not ladder:
        return ""

    def failed(name: str, error: llmclient.LlmError) -> None:
        log("    No edition suggestion from %s: %s" % (name, error))

    into = modelmeter.Usage()
    with llmladder.metered(PURPOSE, log, meter_file, into,
                           indent="    ") as used:
        given = llmladder.ask(ladder, system, request, used, PURPOSE, failed,
                              search=llmladder.ONLY)
    if tally is not None:
        tally.merge(into.tally)
    if spans is not None:
        spans.merge(into.spans)
    return given.text


def classify_strays(folder_path: str, reason: str, strays: Sequence[str], *,
                    title: str = "", year: str = "", tag: str = "",
                    all_files: Sequence[str] | None = None,
                    runtimes: Mapping[str, float] | None = None,
                    searchers: Sequence[llmclient.Llm] | None = None,
                    meter_file: str = "",
                    log: Callable[[str], None] = runlog.log,
                    tally: modelmeter.Tally | None = None,
                    spans: modelmeter.Spans | None = None
                    ) -> list[StrayProposal]:
    """Ask the model to classify stray video files in an ambiguous folder.

    Logs every validated model decision to ``log``. Never renames or moves any
    file.
    """
    if not strays:
        return []
    if not enabled():
        _detail("    No model asked for ambiguous editions: the %s setting "
                "is off" % SWITCH_VARIABLE)
        return []
    request = stray_prompt(
        folder_path, reason, strays, title=title, year=year, tag=tag,
        all_files=all_files, runtimes=runtimes)
    answer = _ask(STRAY_SYSTEM, request, searchers=searchers,
                  meter_file=meter_file, log=log, tally=tally, spans=spans)
    if not answer:
        return []
    proposals = parse_strays(answer, strays)
    if proposals:
        for proposal in proposals:
            log("    " + format_stray_proposal(proposal))
    else:
        log("    Model gave no valid stray-file suggestions")
    return proposals


def identify_cuts(title: str, year: str, cuts: Sequence[CutInfo], *,
                  tmdb: str = "", imdb: str = "",
                  searchers: Sequence[llmclient.Llm] | None = None,
                  meter_file: str = "",
                  log: Callable[[str], None] = runlog.log,
                  tally: modelmeter.Tally | None = None,
                  spans: modelmeter.Spans | None = None
                  ) -> list[CutProposal]:
    """Ask the model which known cut/edition each runtime matches.

    Logs every validated model decision to ``log``. Never renames or moves any
    file.
    """
    if len(cuts) < 2:
        return []
    if not enabled():
        _detail("    No model asked for ambiguous editions: the %s setting "
                "is off" % SWITCH_VARIABLE)
        return []
    request = cuts_prompt(title, year, cuts, tmdb=tmdb, imdb=imdb)
    answer = _ask(CUTS_SYSTEM, request, searchers=searchers,
                  meter_file=meter_file, log=log, tally=tally, spans=spans)
    if not answer:
        return []
    proposals = parse_cuts(answer, [cut.file for cut in cuts])
    if proposals:
        for proposal in proposals:
            log("    " + format_cut_proposal(proposal))
    else:
        log("    Model gave no valid cut/edition suggestions")
    return proposals


def research_cuts(title: str, year: str, cuts: Sequence[CutInfo], *,
                  tmdb: str = "", imdb: str = "",
                  searchers: Sequence[llmclient.Llm] | None = None,
                  log: Callable[[str], None] = runlog.log) -> list[CutProposal]:
    """What the files, cuts of one film, are called, and how much each is published to
    differ from the longest of them. Asked whatever :data:`SWITCH_VARIABLE` says: the
    caller has a switch of its own."""
    answer = _ask(DIFFERENCES_SYSTEM, cuts_prompt(title, year, cuts, tmdb=tmdb, imdb=imdb),
                  searchers=searchers, log=log)
    return parse_cuts(answer, [cut.file for cut in cuts]) if answer else []


def _probe_runtimes(folder_path: str,
                    names: Sequence[str]) -> dict[str, float]:
    """Measure durations of files that exist on disk; returns empty when
    ffprobe is absent or files are stubs."""
    runtimes: dict[str, float] = {}
    for name in names:
        full = os.path.join(folder_path, name)
        if not os.path.isfile(full):
            continue
        seconds = durationcheck.running_time([full])
        if seconds > 0:
            runtimes[name] = seconds
    return runtimes


def name_editions(folder_path: str, title: str, year: str, tag: str,
                  files: Sequence[str], *,
                  searchers: Sequence[llmclient.Llm] | None = None,
                  meter_file: str = "",
                  log: Callable[[str], None] = runlog.log,
                  tally: modelmeter.Tally | None = None,
                  spans: modelmeter.Spans | None = None,
                  probe_runtimes: bool = True) -> dict[str, str]:
    """Ask the model which edition each file's stray words name, and hand
    back ``{file name: sanitized edition}`` for those whose words name a
    cut of the film - the caller writes those into the files' names. Absent
    where nothing valid came back: no answer means no edition, never a
    guess. Probes the files' runtimes unless told not to, and logs every
    validated answer to ``log``."""
    if not files:
        return {}
    if not enabled():
        _detail("    No model asked for editions: the %s setting is off"
                % SWITCH_VARIABLE)
        return {}
    request = editions_prompt(
        title, year, tag, files,
        runtimes=(_probe_runtimes(folder_path, files)
                  if probe_runtimes else {}))
    answer = _ask(EDITIONS_SYSTEM, request, searchers=searchers,
                  meter_file=meter_file, log=log, tally=tally, spans=spans)
    if not answer:
        return {}
    proposals = parse_editions(answer, files)
    named: dict[str, str] = {}
    for proposal in proposals:
        log("    " + format_edition_proposal(proposal))
        if proposal.edition:
            named[proposal.file] = proposal.edition
    if not proposals:
        log("    Model gave no valid edition answers")
    return named


def suggest_for_ambiguous(
    folders: Sequence[tuple[str, str, Sequence[str]]], *,
    searchers: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
    log: Callable[[str], None] = runlog.log,
    tally: modelmeter.Tally | None = None,
    spans: modelmeter.Spans | None = None,
    probe_runtimes: bool = True,
) -> dict[str, list[str]]:
    """Ask the model for suggestions on each ambiguous folder from tagging.

    Returns a mapping ``folder_path -> formatted suggestion lines`` ready for
    :func:`medialib.lib.tmdbworklists.write_ambiguous_list`. Never renames or
    moves any file.
    """
    if not folders:
        return {}
    if not enabled():
        _detail("    No model asked for ambiguous editions: the %s setting "
                "is off" % SWITCH_VARIABLE)
        return {}
    ladder = _resolve_searchers(searchers)
    if not ladder:
        return {}

    suggestions: dict[str, list[str]] = {}
    for folder_path, reason, movies in folders:
        if not movies:
            continue
        folder_name = os.path.basename(folder_path.rstrip("/\\"))
        base, raw_tag, title, year, _edition = filmfolders.read_folder(
            folder_name)
        if not base:
            base, raw_tag = plexnames.untagged_base(folder_name)
        tag = plexnames.canonical_id(raw_tag) if raw_tag else ""
        runtimes = (_probe_runtimes(folder_path, movies)
                    if probe_runtimes else {})
        log('  Model check for ambiguous folder "%s":' % (base or folder_path))
        proposals = classify_strays(
            folder_path, reason, movies, title=title, year=year, tag=tag,
            runtimes=runtimes, searchers=ladder, meter_file=meter_file,
            log=log, tally=tally, spans=spans)
        if proposals:
            suggestions[folder_path] = format_stray_report_lines(proposals)
    return suggestions
