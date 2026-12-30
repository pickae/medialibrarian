"""Asking a light language model which Plex bonus folder an unmatched extra
belongs in: the optional fallback after ``ingest-movies``'s keyword rules find
no match.

The deterministic keyword table handles the clear cases first. Only when no
keyword matches - names like "Photo Gallery", "Storyboard Comparison" or
"Making the Music" - is a light model (:data:`llmroster.BONUS_CATEGORY`) asked
to pick an exact category name from the Plex bonus folders, or ``"none"`` to
leave the file in ``Featurettes``.

The model is given the extra's file name, the film's title and year, and - when
already cached on disk under ``data/dvdcompare`` - the disc's extras listing
from :mod:`medialib.lib.dvdcompare`. It never forces a network scrape. Only an
exact known category returned with high confidence moves the file; anything
else (``"none"``, low confidence, an unknown name, bad JSON, an error, the
setting off, or no model set up) leaves the file where it is.

A film's unmatched extras share that film and that listing, so
:func:`classify_many` asks about them in batches: the film and the listing
said once a request, the extras numbered, and the answer naming each by its
number. How many go in one request is the task's batch size
(:func:`llmroster.batch_size`: up to the ``bonusCategoryBatch`` setting, fewer
for a small window or a high reasoning effort). Each answer is held to the
same rules as one asked alone; a number not asked about, or answered twice,
is dropped. A batch that fails or whose answer cannot be read is asked again
one extra at a time, as :func:`classify` asks.

What the model was asked is counted (:mod:`medialib.lib.modelmeter`), logged,
and recorded for the run's total.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

from medialib.lib import (
    bonuscategories,
    dvdcompare,
    llmbatch,
    llmclient,
    llmjudge,
    llmladder,
    llmroster,
    mediafacts,
    runlog,
    settings,
)
from medialib.lib.enums import shell_lower

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "CATEGORIES",
    "SYSTEM",
    "BATCH_SYSTEM",
    "enabled",
    "prompt",
    "batch_prompt",
    "parse_verdict",
    "parse_batch",
    "classify",
    "classify_many",
]

# Whether the model is asked at all: on unless set to off.
SWITCH_VARIABLE = "bonusCategoryLlm"

# What the model's requests are counted under in modelmeter.
PURPOSE = "bonus"

# The Plex bonus subfolders an extra may be moved into from Featurettes.
CATEGORIES = bonuscategories.TARGET_CATEGORIES

# Cap on cached dvdcompare lines handed to the model so large multi-disc sets
# stay compact.
MAX_EXTRAS_LINES = 80
MAX_EXTRA_LINE_CHARS = 200

_FOLDERS = """What each folder holds:
- Behind The Scenes: making-of documentaries, production/set/VFX/music/score/\
costume/storyboard breakdowns and comparisons
- Deleted Scenes: deleted, extended, unused, or alternate scenes or endings
- Interviews: interviews, Q&As, cast/crew conversations, panels, press \
conferences
- Shorts: standalone short films or animated shorts
- Trailers: trailers, teasers, previews, TV spots, promos
- Scenes: bloopers, gag reels, outtakes, screen tests, selected scenes
- Other: photo or still galleries, trivia, reviews, essays, miscellaneous \
extras that fit none of the folders above
- none: a general featurette or anything you are unsure about (stays in \
Featurettes)"""

SYSTEM = """You sort movie bonus extras into the Plex bonus folder they \
belong in.

The extra currently sits in the film's Featurettes folder. Pick one of the \
allowed Plex bonus folders ONLY when you are clearly sure it belongs there; \
otherwise answer "none" so it stays in Featurettes. A wrong folder is worse \
than leaving it in Featurettes.

""" + _FOLDERS + """

Answer with JSON only, in this form:
{"category": "<exact folder name from the list above, or none>", \
"confidence": "high" | "medium" | "low", \
"why": "<one short sentence>"}"""

BATCH_SYSTEM = """You sort movie bonus extras into the Plex bonus folder they \
belong in.

Each numbered extra currently sits in the film's Featurettes folder. For each \
one, pick one of the allowed Plex bonus folders ONLY when you are clearly sure \
it belongs there; otherwise answer "none" so it stays in Featurettes. A wrong \
folder is worse than leaving it in Featurettes. Judge each extra on its own.

""" + _FOLDERS + """

Answer with JSON only, one entry for each numbered extra, in this form:
{"extras": [{"n": <the extra's number>, \
"category": "<exact folder name from the list above, or none>", \
"confidence": "high" | "medium" | "low", \
"why": "<one short sentence>"}]}"""

_log = runlog.log
_detail = runlog.detail


def enabled() -> bool:
    """Whether a run asks the model to sort unmatched extras: unless the
    setting says off."""
    return settings.switched_on(SWITCH_VARIABLE)


def _film(film_title: str, film_year: str) -> str:
    """The film as the model is told it: its title and year, or unknown."""
    film = film_title.strip()
    if film and film_year.strip():
        return "%s (%s)" % (film, film_year.strip())
    return film or "(unknown)"


def _listing(disc_extras: Sequence[str]) -> str:
    """The cached disc extras listing as the model is shown it, capped, or
    "" when there is none."""
    cleaned = [" ".join(line.split())[:MAX_EXTRA_LINE_CHARS]
               for line in disc_extras if line and line.strip()]
    if not cleaned:
        return ""
    shown = cleaned[:MAX_EXTRAS_LINES]
    listing = "\n".join("- " + line for line in shown)
    if len(cleaned) > len(shown):
        listing += "\n- ... and %d more line(s)" % (len(cleaned) - len(shown))
    return "Cached disc extras listing (dvdcompare):\n" + listing


def prompt(extra_name: str, film_title: str = "", film_year: str = "",
           disc_extras: Sequence[str] = (),
           categories: Sequence[str] = CATEGORIES,
           media_facts: mediafacts.MediaFacts | None = None,
           transcript_snippet: str = "") -> str:
    """What the model is told about one unmatched extra."""
    stem = os.path.splitext(extra_name)[0]
    sections = [
        "Sort this bonus extra into one of the allowed Plex bonus folders, "
        'or "none" to leave it in Featurettes.',
        "Film: %s\nExtra file: %s\nExtra title: %s"
        % (_film(film_title, film_year), extra_name, stem),
        "Allowed categories: %s" % ", ".join(categories),
    ]
    if media_facts is not None:
        rendered = mediafacts.format_for_prompt(media_facts)
        if rendered:
            sections.append(rendered)
    if transcript_snippet and transcript_snippet.strip():
        sections.append("Opening transcript snippet:\n"
                        + " ".join(transcript_snippet.split())[:600])
    listing = _listing(disc_extras)
    if listing:
        sections.append(listing)
    return "\n\n".join(sections) + "\n"


def batch_prompt(extra_names: Sequence[str], film_title: str = "",
                 film_year: str = "", disc_extras: Sequence[str] = (),
                 categories: Sequence[str] = CATEGORIES,
                 media_facts_map: Mapping[str, mediafacts.MediaFacts] | None = None,
                 transcript_snippets: Mapping[str, str] | None = None) -> str:
    """What the model is told about several unmatched extras of one film:
    the film and its listing once, the extras numbered from 1 as the answer
    names them."""
    lines: list[str] = []
    for number, name in enumerate(extra_names, 1):
        line = "%d. Extra file: %s; extra title: %s" % (
            number, name, os.path.splitext(name)[0])
        facts = media_facts_map.get(name) if media_facts_map else None
        if facts is not None:
            rendered = mediafacts.format_for_prompt(facts)
            if rendered:
                line += "\n   " + rendered.replace("\n", "\n   ")
        snippet = (transcript_snippets.get(name, "")
                   if transcript_snippets else "")
        if snippet and snippet.strip():
            line += "\n   Opening transcript: " + " ".join(snippet.split())[:300]
        lines.append(line)
    numbered = "\n".join(lines)
    sections = [
        "Sort each of these bonus extras into one of the allowed Plex bonus "
        'folders, or "none" to leave it in Featurettes.',
        "Film: %s" % _film(film_title, film_year),
        "Allowed categories: %s" % ", ".join(categories),
        "Extras:\n" + numbered,
    ]
    listing = _listing(disc_extras)
    if listing:
        sections.append(listing)
    return "\n\n".join(sections) + "\n"


def _verdict(verdict: dict,
             categories: Sequence[str]) -> tuple[str, str]:
    """The chosen category and reason from one answer object, or ("", why)
    unless it is an exact known category given with high confidence."""
    why = " ".join(str(verdict.get("why") or "").split())
    raw = verdict.get("category")
    if not isinstance(raw, str):
        return "", why
    choice = raw.strip()
    if shell_lower(choice) in ("", "none", "unsure", "featurettes"):
        return "", why
    if choice not in categories:
        return "", why
    confidence = shell_lower(str(verdict.get("confidence") or "").strip())
    if confidence != "high":
        return "", why
    return choice, why


def parse_verdict(answer: str,
                  categories: Sequence[str] = CATEGORIES) -> tuple[str, str]:
    """The chosen category and reason from the model's answer, or ("", why).

    Only an exact match in ``categories`` with ``confidence == "high"`` is
    accepted. ``"none"``, ``"unsure"``, ``"Featurettes"``, lower confidence,
    unknown categories, and malformed replies all return ``""``.
    """
    verdict = llmclient.longest_json(answer)
    if not isinstance(verdict, dict):
        return "", ""
    return _verdict(verdict, categories)


def parse_batch(answer: str, count: int,
                categories: Sequence[str] = CATEGORIES
                ) -> dict[int, tuple[str, str]] | None:
    """Each extra's category and reason by its number from 1 to ``count``,
    as the model answered a batch - each held to :func:`parse_verdict`'s
    rules - or None when the answer cannot be read as one.

    A number outside 1 to ``count``, or one answered more than once, is
    dropped; an extra the answer leaves out is not in the result.
    """
    found = llmclient.longest_json(answer)
    listed = found.get("extras") if isinstance(found, dict) else found
    if not isinstance(listed, list):
        return None
    verdicts: dict[int, tuple[str, str]] = {}
    repeated: set[int] = set()
    for entry in listed:
        if not isinstance(entry, dict):
            continue
        number = entry.get("n")
        if (not isinstance(number, int) or isinstance(number, bool)
                or not 1 <= number <= count):
            continue
        if number in verdicts:
            repeated.add(number)
            continue
        verdicts[number] = _verdict(entry, categories)
    for number in repeated:
        del verdicts[number]
    return verdicts


def _resolved(models: Sequence[llmclient.Llm] | None,
              about: str) -> Sequence[llmclient.Llm]:
    """The models to ask about ``about``: none when the setting is off,
    ``models`` when given, else the roster's ladder."""
    if not enabled():
        _detail("  No model asked for bonus category of %s: the %s setting is off"
                % (about, SWITCH_VARIABLE))
        return ()
    if models is None:
        models, why_none = llmroster.optional(llmroster.BONUS_CATEGORY)
        if not models:
            _detail("  No model asked for bonus category of %s: %s"
                    % (about, why_none))
        return models
    return models


def _ask(models: Sequence[llmclient.Llm], system: str, request: str,
         about: str, meter_file: str, *, search: str = "") -> llmladder.Answer:
    """The first answer down the ``models`` ladder; the request metered and
    logged."""
    def failed(name: str, error: llmclient.LlmError) -> None:
        _log("  No bonus category from %s for %s: %s"
             % (name, about, error))

    given = llmjudge.ask_json(
        llmroster.BONUS_CATEGORY, system, request,
        purpose=PURPOSE, models=models, meter_file=meter_file,
        search=search, log=_detail, on_error=failed, indent="  ",
    )
    return llmladder.Answer(given.raw, given.model, given.served_by,
                            given.not_now)


def _logged(answered_by: str, extra_name: str, category: str, why: str) -> str:
    """``category``, after logging the model's decision on ``extra_name``."""
    reason = " (%s)" % why if why else ""
    if category:
        _log("  Bonus category (%s): %s -> %s%s"
             % (answered_by, extra_name, category, reason))
    else:
        _log("  Bonus category (%s): %s -> left in Featurettes%s"
             % (answered_by, extra_name, reason))
    return category


def _disc_extras(disc_extras: Sequence[str], dvdcompare_dir: str,
                 film_title: str, film_year: str) -> list[str]:
    """``disc_extras`` when given, else the listing cached on disk."""
    extras = list(disc_extras)
    if not extras and dvdcompare_dir and film_title and film_year:
        extras = dvdcompare.cached_extras(dvdcompare_dir, film_title, film_year)
    return extras


def classify(extra_name: str, *, film_title: str = "", film_year: str = "",
             disc_extras: Sequence[str] = (), dvdcompare_dir: str = "",
             categories: Sequence[str] = CATEGORIES,
             media_facts: mediafacts.MediaFacts | None = None,
             transcript_snippet: str = "",
             allow_search: bool = False,
             models: Sequence[llmclient.Llm] | None = None,
             meter_file: str = "") -> str:
    """Which Plex bonus folder a light model places ``extra_name`` in, or ""
    to leave it in Featurettes.

    ``models`` is the roster's ladder for :data:`llmroster.BONUS_CATEGORY`
    unless given. ``disc_extras`` is used as given when non-empty; otherwise,
    when ``dvdcompare_dir`` is set, cached extras are read from disk there
    without contacting the network. When ``allow_search`` is true and no
    cached disc extras listing is available, a searching model on the ladder
    may look the release up online (:data:`llmladder.FIRST`). Every decision
    is logged, and usage is recorded into ``meter_file`` when given.
    """
    models = _resolved(models, extra_name)
    if not models:
        return ""
    extras = _disc_extras(disc_extras, dvdcompare_dir, film_title, film_year)
    search_mode = (
        llmladder.FIRST
        if (allow_search and not extras
            and any(hasattr(m, "searching") for m in models))
        else ""
    )
    request = prompt(extra_name, film_title, film_year, extras, categories,
                     media_facts=media_facts,
                     transcript_snippet=transcript_snippet)
    given = _ask(models, SYSTEM, request, extra_name, meter_file,
                 search=search_mode)
    answer, answered_by = given.text, given.model
    if not answer:
        return ""
    category, why = parse_verdict(answer, categories)
    return _logged(answered_by, extra_name, category, why)


def classify_many(extra_names: Sequence[str], *, film_title: str = "",
                  film_year: str = "", disc_extras: Sequence[str] = (),
                  dvdcompare_dir: str = "",
                  categories: Sequence[str] = CATEGORIES,
                  media_facts_map: Mapping[str, mediafacts.MediaFacts] | None = None,
                  transcript_snippets: Mapping[str, str] | None = None,
                  allow_search: bool = False,
                  models: Sequence[llmclient.Llm] | None = None,
                  meter_file: str = "") -> list[str]:
    """Which Plex bonus folder a light model places each of one film's
    ``extra_names`` in, in their order, "" for one left in Featurettes.

    The extras are shared out among as many requests at once as the first
    model of the ladder takes (:meth:`llmclient.Llm.lanes`), none holding more
    than the task's batch size for it, the film and its disc listing said
    once a request. A batch with no answer, or one that cannot be read, is asked
    again one extra at a time through :func:`classify`. An extra a readable
    answer leaves out stays in Featurettes. Everything else is as
    :func:`classify`.
    """
    names = list(extra_names)
    results = [""] * len(names)
    if not names:
        return results
    models = _resolved(models, "%d extra(s)" % len(names))
    if not models:
        return results
    extras = _disc_extras(disc_extras, dvdcompare_dir, film_title, film_year)
    search_mode = (
        llmladder.FIRST
        if (allow_search and not extras
            and any(hasattr(m, "searching") for m in models))
        else ""
    )

    def one(name: str) -> str:
        facts = media_facts_map.get(name) if media_facts_map else None
        snippet = (transcript_snippets.get(name, "")
                   if transcript_snippets else "")
        return classify(name, film_title=film_title, film_year=film_year,
                        disc_extras=extras, categories=categories,
                        media_facts=facts, transcript_snippet=snippet,
                        allow_search=allow_search,
                        models=models, meter_file=meter_file)

    count = llmroster.batch_size(llmroster.BONUS_CATEGORY, models[0])
    lanes = models[0].lanes()

    def ask(at: Sequence[int]) -> None:
        start, batch = at[0], [names[index] for index in at]
        if len(batch) == 1:
            results[start] = one(batch[0])
            return
        about = "%d extras" % len(batch)
        _detail("  Asking a model for the bonus category of %s at once" % about)
        request = batch_prompt(batch, film_title, film_year, extras, categories,
                               media_facts_map=media_facts_map,
                               transcript_snippets=transcript_snippets)
        given = _ask(models, BATCH_SYSTEM, request, about, meter_file,
                     search=search_mode)
        if given.not_now:
            return
        answer, answered_by = given.text, given.model
        verdicts = parse_batch(answer, len(batch), categories) if answer else None
        if verdicts is None:
            if answer:
                _log("  Unreadable bonus categories from %s for %s: asking "
                     "one at a time" % (answered_by, about))
            for offset, name in enumerate(batch):
                results[start + offset] = one(name)
            return
        for offset, name in enumerate(batch):
            if offset + 1 not in verdicts:
                _log("  Bonus category (%s): %s -> left in Featurettes "
                     "(not answered)" % (answered_by, name))
                continue
            category, why = verdicts[offset + 1]
            results[start + offset] = _logged(answered_by, name, category, why)

    llmclient.at_once(llmbatch.spread(range(len(names)), count, lanes), ask,
                      lanes)
    return results
