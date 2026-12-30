"""The language models a user has, and which of them each use of a model asks.

A use of a model is a :class:`Task`: what it needs a model to be, what it
would rather the model be, and which way it leans between a small, cheap and
fast model and a large, slow, costly and more precise one. Searching the web
for a cover cannot be done without web search; chaptering a recording can,
but goes better with reasoning, and with the user's own instructions better
still with web search too, to check what they ask to have checked. Looking
at a few pictures is light work.

The models are the user's roster: the file :data:`MODELS_VARIABLE` names, a
TOML table per model -

    [models.qwen-local]
    url = "http://localhost:8081/v1"
    model = "qwen3.6-35b-a3b"
    harness = "opencode"
    harness_model = "ninfer/qwen3.6-35b-a3b"

    [models.claude]
    api = "anthropic"
    model = "claude-opus-5-5"
    traits = { cost_in = 5, cost_out = 25 }

    [tasks.chapters]
    lean = "light"

- each with the fields of :func:`medialib.lib.llmclient.build` - and the model
the single-model settings (``llmUrl`` and the rest) describe, called ``llm``,
after the file's. What each model is - :mod:`medialib.lib.llmtraits` - is
found out, or declared under ``traits``. A model's ``tasks`` keeps it to
those; a task's ``models`` gives its ladder outright, and its ``lean``
overrides the task's own, as :data:`LEAN_VARIABLE` does for every task.
A task that asks about many items in one request has a :attr:`Task.batching`,
whose setting says how many (:func:`batch_size`, :mod:`medialib.lib.llmbatch`).
One whose items can each be looked up apart says how many subagents it could
share them out among (:attr:`Task.subagents`); a model says how many its
setup runs at once (its ``subagents``), and a request through a harness is
told the lesser (:meth:`medialib.lib.llmclient.Llm.sharing`).

:meth:`Roster.ladder` is a task's models, best first: those without what it
needs left out; then those with more of what it prefers first; then by its
lean - the cheapest, fastest, smallest first for a light one, the largest,
reasoning ones first for a precise one; and in the roster's order where all
that is even, so the order the user wrote is the last word.
"""

from __future__ import annotations

import os
import threading
import tomllib
from dataclasses import dataclass

from medialib.lib import (
    llmbatch,
    llmclient,
    llmtraits,
    runcontext,
    runlog,
    safety,
    settings,
)

__all__ = ["MODELS_VARIABLE", "LEAN_VARIABLE", "LEANS", "Task", "TASKS", "CHAPTERS",
           "CHAPTERS_INSTRUCTED", "CHAPTERDB_CHOOSE", "COVER_SEARCH", "COVER_LOOK",
           "CONTENTS_SEARCH", "CHAPTER_TITLES", "SUBTITLE_OCR", "PDF_OCR", "PDF_STRUCTURE",
           "DOCUMENT_LATEX", "DOCUMENT_TIKZ", "DOCUMENT_ADS", "SCAN_SHEETS",
           "VIDEO_PROFILE",
           "MUSIC_SEARCH",
           "PODCAST_ADS", "FRAGMENT_CLASSIFY", "GAPS_CHECK", "LETTERBOXD_MATCH",
           "BOOK_LANGUAGE", "BOOK_IMAGE_CHECK", "ERROR_TRIAGE",
           "COMIC_PAGE_CHECK", "COMIC_ADS", "COMIC_PDF_JUDGE",
           "COMIC_CHAPTERS", "COMIC_CONTENTS", "BOOK_TAGS", "AUDIO_CONTENT",
           "FILM_YEAR", "PAPER_READ", "PAPER_IDENTIFY", "PAPER_COLLECTION",
           "PAPER_DATE", "FILM_IDENTIFY", "EPISODE_NAMES",
           "AMBIGUOUS_EDITIONS",
           "COMMENTARY_NAMES", "SPEAKER_NAMES", "DISC_EXTRAS",
           "BONUS_CATEGORY", "TRACK_ROLE",
           "COMMENTARY_JUDGE", "SUBTITLE_ADS", "CURATED_LISTS", "Roster",
           "RosterError", "load", "require", "optional", "chapters_task",
           "batch_size"]

MODELS_VARIABLE = "llmModels"
LEAN_VARIABLE = "llmLean"
MODELS_NAME = "models.toml"

LEANS = ("light", "balanced", "precise")

# The settings giving the most items one request of a batching task takes.
COVER_SEARCH_BATCH_VARIABLE = "coverSearchBatch"
GAPS_CHECK_BATCH_VARIABLE = "findGapsBatch"
SUBTITLE_OCR_BATCH_VARIABLE = "subtitleOcrBatch"
PDF_OCR_BATCH_VARIABLE = "pdfOcrBatch"
PDF_STRUCTURE_BATCH_VARIABLE = "pdfStructureBatch"
DOCUMENT_ADS_BATCH_VARIABLE = "documentAdsBatch"
LETTERBOXD_MATCH_BATCH_VARIABLE = "letterboxdMatchBatch"
BOOK_IMAGE_CHECK_BATCH_VARIABLE = "bookJunkImagesBatch"
COMIC_PAGE_CHECK_BATCH_VARIABLE = "comicEmptyPageBatch"
COMIC_ADS_BATCH_VARIABLE = "comicAdsBatch"
COMIC_CHAPTERS_BATCH_VARIABLE = "comicChapterBatch"
COMMENTARY_NAMES_BATCH_VARIABLE = "commentaryNamesBatch"
BONUS_CATEGORY_BATCH_VARIABLE = "bonusCategoryBatch"
SUBTITLE_ADS_BATCH_VARIABLE = "subtitleAdsBatch"
PAPER_COLLECTION_BATCH_VARIABLE = "paperCollectionBatch"

# What one picture takes of a vision model's window, roughly: a page or an
# e-book image scaled for looking.
_PICTURE_TOKENS = 1000

# The context window a task needs unless it says less (Task.window): a few
# pages of prompt and the answer to them.
_TYPICAL_WINDOW = 16000

# A web search reads pages into the window, so the tasks that search keep
# room for them.
_SEARCH_TOKENS = 12000


class RosterError(llmclient.LlmError):
    """The roster cannot be read, or holds what is not a model."""


@dataclass(frozen=True)
class Task:
    """One use of a model: its name (as the roster file's ``[tasks.*]``
    calls it), what it is, the traits it cannot do without and those it
    would rather have, and its lean (:data:`LEANS`); the reasoning effort
    it is asked at, which overrides the model's own options ("" leaves it to
    them): none for reading or classifying straight off, low for a judgement
    that goes wrong without a moment's thought, medium for a web search or a
    pick that must be right; and
    the least context window it fits in - and, for a task that asks about
    many items in one request, how it batches them, and, where those can be
    looked up apart, the most subagents it could share them out among and
    what they are called ("the episodes").

    ``instructed`` is what the user's own instructions (-P) may steer in it, as
    a phrase for the prompt and the docs; "" for a task that is never given
    them."""

    name: str
    about: str
    requires: tuple[str, ...] = ()
    prefers: tuple[str, ...] = ()
    lean: str = "balanced"
    batching: llmbatch.Batching | None = None
    effort: str = ""
    window: int = 0
    subagents: int = 0
    parts: str = ""
    instructed: str = ""

    @property
    def least_window(self) -> int:
        return self.window or _TYPICAL_WINDOW


_RECORDING_CHAPTERS = "the division of a recording into chapters, and their titles"
CHAPTERS = Task("chapters", "chapter a recording from its transcript",
                prefers=("reasoning",), effort="none",
                instructed=_RECORDING_CHAPTERS)
CHAPTERS_INSTRUCTED = Task(
    "chapters-instructed", "chapter a recording following the user's own "
    "instructions, which may ask for something to be looked up",
    prefers=("web", "reasoning"), lean="precise", effort="medium",
    instructed=_RECORDING_CHAPTERS)
CHAPTERDB_CHOOSE = Task(
    "chapterdb-choose",
    "pick or translate a ChapterDB chapter set for the library's language",
    prefers=("reasoning",), effort="low",
    instructed="which ChapterDB chapter set a film or episode gets, and how "
    "its titles are translated")
_COVERS = "which edition or style of a recording's cover is preferred"
COVER_SEARCH = Task("cover-search", "search the web for a recording's cover",
                    requires=("web",), prefers=("reasoning",),
                    # a series' episodes: each a line of tags, three images back
                    batching=llmbatch.Batching(COVER_SEARCH_BATCH_VARIABLE,
                                               item_tokens=150, answer_tokens=250,
                                               base_tokens=_SEARCH_TOKENS), effort="medium",
                    # each episode's own page is its own search, once the
                    # show's listings are found
                    subagents=8, parts="the episodes",
                    instructed=_COVERS)
COVER_LOOK = Task("cover-look", "look at the covers found and pick the "
                  "recording's own", requires=("vision",), lean="light", effort="none",
                  instructed=_COVERS)
CONTENTS_SEARCH = Task("contents-search", "search the web for a book's table "
                       "of contents, to name the chapters its files only number",
                       requires=("web",), prefers=("reasoning",), effort="medium",
                       instructed="the titles of an audiobook's numbered chapters")
CHAPTER_TITLES = Task("chapter-titles", "put right the misread titles of a chapter "
                      "list, and cut off what all of them announce, such as "
                      "\"Chapter Three:\"", lean="light", effort="none",
                      instructed="the titles of the chapters a work has already")
SUBTITLE_OCR = Task("subtitle-ocr", "read a film's picture subtitles into text",
                    requires=("vision",), prefers=("local", "cheap"), lean="light",
                    # read straight off, no thinking, and with a line or more
                    # to a request it fits a small window
                    effort="none", window=4096,
                    # a line's picture and its text back: 16 fill a 4,096-token
                    # window (subtitleocr's measurement)
                    batching=llmbatch.Batching(SUBTITLE_OCR_BATCH_VARIABLE,
                                               item_tokens=192, answer_tokens=64,
                                               base_tokens=0))
PDF_OCR = Task("pdf-ocr", "read the lines of a PDF's scanned pages into text",
               requires=("vision",), prefers=("local", "cheap"), lean="light",
               effort="none", window=4096,
               # a line as wide as the page and its text back
               batching=llmbatch.Batching(PDF_OCR_BATCH_VARIABLE,
                                          item_tokens=170, answer_tokens=60,
                                          base_tokens=250))
PDF_STRUCTURE = Task(
    "pdf-structure", "tell a scanned PDF's headings from its text, and "
    "describe its figures for those who cannot see them",
    # the same model as pdf-ocr's, so that none has to be loaded in between
    requires=("vision",), prefers=("local", "cheap"), lean="light",
    effort="none", window=4096,
    batching=llmbatch.Batching(PDF_STRUCTURE_BATCH_VARIABLE, item_tokens=40,
                               answer_tokens=8, base_tokens=400),
    instructed="which headings of a scanned PDF become bookmarks, and on "
    "which level")
DOCUMENT_LATEX = Task(
    "document-latex", "transcribe the pages of a scanned document into LaTeX",
    # one page to a request (ailatex's measurement): its picture, the
    # instructions and up to 6,000 tokens back
    requires=("vision",), lean="precise", effort="none", window=12000,
    instructed="how a document recreated in LaTeX is written")
DOCUMENT_TIKZ = Task(
    "document-tikz", "redraw a scanned document's drawings in TikZ, and tell "
    "whether they match", requires=("vision",), prefers=("reasoning",),
    lean="precise", effort="low", window=24000)
DOCUMENT_ADS = Task(
    "document-ads", "detect advertisement and promotional pages in a scanned "
    "document", requires=("vision",), lean="light",
    # a page; a verdict object back
    batching=llmbatch.Batching(DOCUMENT_ADS_BATCH_VARIABLE,
                               item_tokens=_PICTURE_TOKENS,
                               answer_tokens=50,
                               base_tokens=900), effort="none",
    instructed="which pages of a document are ads")
SCAN_SHEETS = Task(
    "scan-sheets", "tell two facing pages on one scanned sheet from a landscape "
    "page", requires=("vision",), lean="light", effort="none")
VIDEO_PROFILE = Task(
    "video-profile", "classify a video from sampled frames to choose its "
    "encoding profile", requires=("vision",), lean="light", effort="none")
MUSIC_SEARCH = Task("music-search",
                    "search the web for the MusicBrainz release of an album "
                    "beets could not match",
                    requires=("web",), prefers=("reasoning",), effort="medium")
PODCAST_ADS = Task("podcast-ads", "find sponsor reads, ads and self-promotion "
                   "in a podcast episode's transcript", prefers=("reasoning",),
                   lean="balanced", effort="low",
                   instructed="which parts of a podcast episode are ads")
FRAGMENT_CLASSIFY = Task(
    "fragment-classify",
    "classify recurring filename fragments and propose additions to data/fragments.txt",
    prefers=("reasoning", "web"),
    lean="balanced", effort="low",
    # each fragment is looked up on its own; there are up to 200 of them
    subagents=8, parts="the fragments")
GAPS_CHECK = Task("gaps-check", "check a tree's numbered and dated runs "
                  "against real episode lists and release schedules",
                  requires=("web",), prefers=("reasoning",), lean="balanced",
                  # a run: its folder, its numbers and a few sample names
                  batching=llmbatch.Batching(GAPS_CHECK_BATCH_VARIABLE,
                                             item_tokens=300, answer_tokens=200,
                                             base_tokens=_SEARCH_TOKENS), effort="medium",
                  subagents=8, parts="the runs")
LETTERBOXD_MATCH = Task(
    "letterboxd-match", "suggest matches for unmatched or ambiguous Letterboxd "
    "entries for the sync report", prefers=("reasoning", "web"), lean="balanced",
    # an entry and its few candidate films; a pick and a reason back
    batching=llmbatch.Batching(LETTERBOXD_MATCH_BATCH_VARIABLE,
                               item_tokens=400, answer_tokens=120,
                               base_tokens=_SEARCH_TOKENS), effort="low",
    subagents=8, parts="the entries")
BOOK_LANGUAGE = Task("book-language", "identify a book's language from a short "
                     "excerpt", requires=(), prefers=(), lean="light", effort="none")
BOOK_IMAGE_CHECK = Task("book-image-check", "tell whether an image inside an "
                        "e-book is part of the book or advertising",
                        requires=("vision",), lean="light",
                        # a picture; a word back
                        batching=llmbatch.Batching(BOOK_IMAGE_CHECK_BATCH_VARIABLE,
                                                   item_tokens=_PICTURE_TOKENS,
                                                   answer_tokens=40,
                                                   base_tokens=800), effort="none",
                        instructed="which pictures in an e-book are ads")
ERROR_TRIAGE = Task("error-triage", "suggest a likely cause and next step for "
                    "unexplained errors in the error log",
                    prefers=("reasoning", "local"), lean="balanced", effort="low")
COMIC_PAGE_CHECK = Task("comic-page-check", "check whether a small comic page "
                        "has real content worth keeping or should be dropped",
                        requires=("vision",), lean="light",
                        # a page; a word back
                        batching=llmbatch.Batching(COMIC_PAGE_CHECK_BATCH_VARIABLE,
                                                   item_tokens=_PICTURE_TOKENS,
                                                   answer_tokens=40,
                                                   base_tokens=800), effort="none")
COMIC_ADS = Task("comic-ads", "detect advertisement and promotional pages in "
                 "a comic book",
                 requires=("vision",), lean="light",
                 # a page; a verdict object back
                 batching=llmbatch.Batching(COMIC_ADS_BATCH_VARIABLE,
                                            item_tokens=_PICTURE_TOKENS,
                                            answer_tokens=50,
                                            base_tokens=1300), effort="none",
                 instructed="which pages of a comic are ads")
COMIC_PDF_JUDGE = Task("comic-pdf-judge", "judge whether a borderline PDF is "
                       "a comic book", requires=("vision",), lean="light", effort="none")
_COMIC_CHAPTERS = "which pages start a chapter of a comic, and the chapters' titles"
COMIC_CHAPTERS = Task("comic-chapters", "find the pages where the books or "
                      "chapters of a long comic start, and their titles",
                      requires=("vision",), lean="light",
                      # a page; a start and a title back
                      batching=llmbatch.Batching(COMIC_CHAPTERS_BATCH_VARIABLE,
                                                 item_tokens=_PICTURE_TOKENS,
                                                 answer_tokens=60,
                                                 base_tokens=900), effort="none",
                      instructed=_COMIC_CHAPTERS)
COMIC_CONTENTS = Task("comic-contents", "settle a long comic's chapters and their "
                      "titles from the starts its pages were read for, with "
                      "what the web says it collects",
                      prefers=("web", "reasoning"), effort="medium",
                      instructed=_COMIC_CHAPTERS)
BOOK_TAGS = Task("book-tags", "look up an audiobook's metadata tags on the web",
                 requires=("web",), prefers=("reasoning",), effort="medium",
                 instructed="the tags of a joined audiobook or album")
AUDIO_CONTENT = Task(
    "audio-content", "classify whether a recording is a podcast, an audio "
    "drama, an audiobook or other", lean="light", effort="none")
FILM_YEAR = Task("film-year", "look up the release year of an undated film, "
                 "concert, special or documentary",
                 requires=("web",), prefers=("reasoning",), effort="medium")
PAPER_READ = Task(
    "paper-read", "read a paper's title and authors off a picture of its "
    "first pages", requires=("vision",), lean="light", effort="none")
PAPER_IDENTIFY = Task(
    "paper-identify", "find out which paper a PDF is from its opening page, "
    "where no catalogue knew it", requires=("web",), prefers=("reasoning",),
    effort="medium")
PAPER_COLLECTION = Task(
    "paper-collection", "choose which Zotero collection(s) a new paper "
    "naturally fits into from the folder structure and what each holds",
    prefers=("reasoning",), lean="balanced",
    batching=llmbatch.Batching(PAPER_COLLECTION_BATCH_VARIABLE,
                               item_tokens=300, answer_tokens=80,
                               base_tokens=7000),
    effort="low",
    instructed="which existing Zotero collections a paper is filed in")
PAPER_DATE = Task(
    "paper-date", "search the web for a paper's missing or fuller publication "
    "date (year, month and day)",
    requires=("web",), prefers=("reasoning",), effort="medium")
FILM_IDENTIFY = Task(
    "film-identify", "pick which offered film matches an unmatched folder, "
    "or name the film where none was offered",
    prefers=("web", "reasoning"), lean="precise", effort="medium")
AMBIGUOUS_EDITIONS = Task(
    "ambiguous-editions", "classify stray movie files and identify film "
    "cuts and editions", requires=("web",), prefers=("reasoning",), effort="medium")
COMMENTARY_NAMES = Task(
    "commentary-names",
    "match commentary tracks to a disc listing, name generic commentaries "
    "from opening introductions, and tell apart fitting disc pages",
    prefers=("reasoning", "web"),
    # naming from introductions: a track's opening transcript; names back
    batching=llmbatch.Batching(COMMENTARY_NAMES_BATCH_VARIABLE,
                               item_tokens=3500, answer_tokens=150,
                               base_tokens=_SEARCH_TOKENS), effort="low",
    # each track's speakers are looked up apart, once the film's are known
    subagents=8, parts="the commentary tracks",
    instructed="what a numbered commentary track is called, from its "
    "speakers' introductions")
SPEAKER_NAMES = Task(
    "speaker-names",
    "name the voices of a transcript that tells its speakers apart, from "
    "their introductions and what is known about the recording",
    prefers=("web", "reasoning"), effort="medium",
    instructed="which people the voices of a transcript are, and how their "
    "names are written")
DISC_EXTRAS = Task("disc-extras", "name a disc image's extras and other cuts "
                   "from their running times, looking the release up on the "
                   "web", requires=("web",), prefers=("reasoning",),
                   effort="medium",
                   instructed="the names of extras whose file names say "
                   "nothing")
BONUS_CATEGORY = Task("bonus-category", "sort an unmatched extra into its "
                      "Plex bonus folder", lean="light",
                      # an extra's file name; its folder back. The disc's
                      # extras list is said once
                      batching=llmbatch.Batching(BONUS_CATEGORY_BATCH_VARIABLE,
                                                 item_tokens=60, answer_tokens=40,
                                                 base_tokens=4000), effort="none")
TRACK_ROLE = Task("track-role", "classify a subtitle or audio track's role "
                  "where tags and counts are borderline", lean="light", effort="none")
COMMENTARY_JUDGE = Task(
    "commentary-judge",
    "judge an ambiguous audio track from its sampled transcript",
    prefers=("reasoning",), effort="low")
SUBTITLE_ADS = Task("subtitle-ads", "spot advert cues in a subtitle",
                    lean="light",
                    # a subtitle's first and last cues; the advert cues back
                    batching=llmbatch.Batching(SUBTITLE_ADS_BATCH_VARIABLE,
                                               item_tokens=1500, answer_tokens=150,
                                               base_tokens=1500), effort="none")
EPISODE_NAMES = Task(
    "episode-names", "read which show, season and episode a video is where "
    "its name cannot be read by rule", prefers=("web", "reasoning"),
    effort="medium")
EPISODE_SEAM = Task("episode-seam", "confirm where one episode ends and the "
                    "next begins in a file holding several",
                    prefers=("reasoning",), effort="low")
CURATED_LISTS = Task("curated-lists", "propose additions to hand-kept word "
                     "and extension lists from logged ingest-movies reasons",
                     prefers=("reasoning", "local"), lean="balanced", effort="low")
CLEAN_NAMES = Task("clean-names", "review ambiguous file or folder renames "
                   "where deterministic cleaning may have stripped real title words",
                   lean="light", effort="none")
CUE_TITLES = Task("cue-titles", "tidy messy or truncated track titles from a "
                  "cue sheet before writing chapters",
                  lean="light", effort="none")
PAPER_DEDUP = Task("paper-dedup", "confirm whether two borderline paper "
                   "records are the same work or distinct editions",
                   prefers=("reasoning",), lean="balanced", effort="low")
CENSUS_CLASSIFY = Task("census-classify", "classify unknown or ambiguous file "
                       "types in a media library census",
                       lean="light", effort="none")

TASKS = {task.name: task for task in (CHAPTERS, CHAPTERS_INSTRUCTED,
                                      CHAPTERDB_CHOOSE, COVER_SEARCH,
                                      COVER_LOOK, CONTENTS_SEARCH,
                                      CHAPTER_TITLES,
                                      SUBTITLE_OCR, PDF_OCR, PDF_STRUCTURE,
                                      DOCUMENT_LATEX, DOCUMENT_TIKZ,
                                      DOCUMENT_ADS, SCAN_SHEETS,
                                      VIDEO_PROFILE,
                                      MUSIC_SEARCH,
                                      PODCAST_ADS, FRAGMENT_CLASSIFY, GAPS_CHECK,
                                      LETTERBOXD_MATCH, BOOK_LANGUAGE,
                                      BOOK_IMAGE_CHECK, ERROR_TRIAGE,
                                      COMIC_PAGE_CHECK, COMIC_ADS,
                                      COMIC_PDF_JUDGE, COMIC_CHAPTERS,
                                      COMIC_CONTENTS,
                                      BOOK_TAGS, AUDIO_CONTENT, FILM_YEAR,
                                      PAPER_READ, PAPER_IDENTIFY,
                                      PAPER_COLLECTION, PAPER_DATE,
                                      FILM_IDENTIFY, AMBIGUOUS_EDITIONS,
                                      COMMENTARY_NAMES, SPEAKER_NAMES,
                                      DISC_EXTRAS, BONUS_CATEGORY,
                                      TRACK_ROLE, COMMENTARY_JUDGE,
                                      SUBTITLE_ADS, CURATED_LISTS,
                                      EPISODE_SEAM, EPISODE_NAMES,
                                      CLEAN_NAMES, CUE_TITLES,
                                      PAPER_DEDUP, CENSUS_CLASSIFY)}


def chapters_task(instructions: str) -> Task:
    """The chapter task, with the user's instructions or without."""
    return CHAPTERS_INSTRUCTED if (instructions or "").strip() else CHAPTERS


def _lean_key(llm: llmclient.Llm, lean: str) -> tuple:
    traits = llm.traits
    size = llmtraits.SIZES.index(traits.size)
    if lean == "light":
        return (not traits.cheap, traits.speed != "fast", size)
    if lean == "precise":
        return (-size, not traits.reasoning)
    return ()


class Roster:
    """The models, in the roster's order; each one's tasks, where it is kept
    to some; and the tasks' own settings."""

    def __init__(self, models: list[llmclient.Llm],
                 kept_to: dict[str, tuple[str, ...]] | None = None,
                 tasks: dict[str, dict] | None = None, lean: str = "") -> None:
        self.models = models
        self.kept_to = kept_to or {}
        self.tasks = tasks or {}
        self.lean = lean

    def named(self, name: str) -> llmclient.Llm | None:
        return next((llm for llm in self.models if llm.name == name), None)

    def lean_of(self, task: Task) -> str:
        return self.tasks.get(task.name, {}).get("lean") or self.lean or task.lean

    def ladder(self, task: Task) -> list[llmclient.Llm]:
        """The models that can do ``task``, best first (see the module)."""
        given = self.tasks.get(task.name, {}).get("models")
        if given:
            models = [llm for llm in map(self.named, given) if llm is not None]
        else:
            models = [llm for llm in self.models
                      if task.name in self.kept_to.get(llm.name, (task.name,))]
        able = [llm for llm in models if all(llm.has(trait) for trait in task.requires)
                and _fits(llm, task)]
        if task.effort:
            able = [llm.at_effort(task.effort) for llm in able]
        if task.subagents:
            able = [llm.sharing(task.subagents, task.parts) for llm in able]
        if given:
            return able
        lean = self.lean_of(task)
        order = {llm.name: at for at, llm in enumerate(self.models)}
        return sorted(able, key=lambda llm: (
            -sum(llm.has(trait) for trait in task.prefers),
            _lean_key(llm, lean), order[llm.name]))

    def why_none(self, task: Task) -> str:
        """Why ``task`` has no model: none set up, or none with what it needs."""
        if not self.models:
            return ("no language model is set up: %s is not set - give the "
                    "address of an OpenAI-compatible server, e.g. "
                    "http://localhost:11434/v1 for Ollama, or %s=anthropic for "
                    "Claude - and there is no roster file (%s)"
                    % (llmclient.URL_VARIABLE, llmclient.API_VARIABLE,
                       MODELS_VARIABLE))
        needs = [_TRAIT_WORDS.get(trait, trait) for trait in task.requires]
        needs.append("a context window of %d tokens or more" % task.least_window)
        return "none of %s can %s - that takes %s" % (
            ", ".join(llm.name for llm in self.models), task.about,
            " and ".join(needs))


def _fits(llm: llmclient.Llm, task: Task) -> bool:
    """Whether ``llm``'s window holds ``task``: a window the user did not
    give is found out only once its server is asked, so it is not held
    against the model."""
    return not llm.context_given or llm.context_tokens >= task.least_window


_TRAIT_WORDS = {"web": "web search (Claude, or a model behind llmHarness)",
                "vision": "seeing pictures", "tools": "tool calling"}


def models_path(environ=None) -> str:
    if environ is None:
        environ = os.environ
    if MODELS_VARIABLE in environ:
        return environ[MODELS_VARIABLE]
    if "XDG_CONFIG_HOME" in environ:
        return os.path.join(environ["XDG_CONFIG_HOME"], "medialib", MODELS_NAME)
    return os.environ.get(MODELS_VARIABLE) or os.path.join(
        settings.config_home(), MODELS_NAME)


def _read_file(path: str) -> tuple[list, dict, dict]:
    try:
        with open(path, "rb") as handle:
            table = tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
        raise RosterError("%s is not TOML: %s" % (path, error)) from error
    except OSError as error:
        raise RosterError("%s cannot be read: %s" % (path, error)) from error
    unknown = sorted(set(table) - {"models", "tasks"})
    if unknown:
        raise RosterError("%s has %s; it takes [models.*] and [tasks.*]"
                          % (path, ", ".join(unknown)))
    entries = table.get("models", {})
    if any("key" in entry for entry in entries.values() if isinstance(entry, dict)) \
            and settings.readable_by_others(path):
        raise RosterError("%s holds a key and other accounts on this machine can "
                          "read it - make it private first (chmod 600), or name "
                          "the variable holding it with key_env" % path)
    models, kept_to = [], {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise RosterError("%s: models.%s is not a table" % (path, name))
        tasks = entry.get("tasks")
        if tasks is not None:
            _known_tasks(path, "models.%s's tasks" % name, tasks)
            kept_to[name] = tuple(tasks)
        try:
            models.append(llmclient.build(entry, name))
        except llmclient.LlmError as error:
            raise RosterError("%s: %s" % (path, error)) from error
    tasks = table.get("tasks", {})
    for name, entry in tasks.items():
        _known_tasks(path, "tasks", [name])
        if not isinstance(entry, dict) or set(entry) - {"models", "lean"}:
            raise RosterError("%s: tasks.%s takes models and lean" % (path, name))
        if entry.get("lean", "balanced") not in LEANS:
            raise RosterError("%s: tasks.%s's lean is %s, not %r" % (
                path, name, ", ".join(LEANS), entry["lean"]))
    return models, kept_to, tasks


def _known_tasks(path: str, where: str, names) -> None:
    unknown = [name for name in names if name not in TASKS]
    if unknown:
        raise RosterError("%s: %s names %s; the tasks are %s" % (
            path, where, ", ".join(map(str, unknown)), ", ".join(TASKS)))


_loaded: dict[tuple, Roster] = {}
_loaded_lock = threading.Lock()


def load(environ=None) -> Roster:
    """The roster: the file's models, then the single-model settings' one.
    RosterError (an LlmError) for a file or a setting that cannot be used.
    Read once per file and settings."""
    environ = os.environ if environ is None else environ
    path = models_path(environ)
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        stamp = None
    single = tuple((name, environ.get(name) or "")
                   for name in llmclient.SETTING_FIELDS.values())
    lean = (environ.get(LEAN_VARIABLE) or "").strip().lower()
    index = (path, stamp, single, lean)
    with _loaded_lock:
        if index in _loaded:
            return _loaded[index]
    if lean and lean not in LEANS:
        raise RosterError("%s is %r; it takes %s" % (LEAN_VARIABLE, lean,
                                                     ", ".join(LEANS)))
    models, kept_to, tasks = _read_file(path) if stamp is not None else ([], {}, {})
    if any(value.strip() for name, value in single
           if name in (llmclient.API_VARIABLE, llmclient.URL_VARIABLE,
                       llmclient.HARNESS_VARIABLE)):
        if any(llm.name == "llm" for llm in models):
            raise RosterError("%s names a model llm, which is the single-model "
                              "settings' name - call it something else" % path)
        models.append(llmclient.from_environment(environ))
    for name, entry in tasks.items():
        missing = [each for each in entry.get("models", ())
                   if each not in {llm.name for llm in models}]
        if missing:
            raise RosterError("%s: tasks.%s names %s, which it does not hold"
                              % (path, name, ", ".join(map(str, missing))))
    roster = Roster(models, kept_to, tasks, lean)
    with _loaded_lock:
        _loaded[index] = roster
    return roster


# The setting for how long one item's model steps may take together.
ITEM_SECONDS_VARIABLE = "llmItemSeconds"


def item_seconds() -> float:
    """How long one item's model steps - a book's, a track's, a comic's - may
    take together (:data:`ITEM_SECONDS_VARIABLE`), for
    :func:`llmclient.time_limit`; 0 is no limit."""
    for text in (settings.value(ITEM_SECONDS_VARIABLE),
                 settings.shipped().get(ITEM_SECONDS_VARIABLE, "")):
        try:
            return max(0.0, float(text))
        except ValueError:
            continue
    return 0.0


def run_models(tasks) -> list[llmclient.Llm]:
    """The models a run may ask for ``tasks``, each once - for
    :func:`llmclient.held_for_run`. None without -A."""
    found: dict = {}
    for task in tasks:
        for llm in optional(task)[0]:
            found.setdefault(llm.name, llm)
    return list(found.values())


def batch_size(task: Task, llm: llmclient.Llm | None = None,
               extra_tokens: int = 0) -> int:
    """How many of ``task``'s items one request to ``llm`` asks about: its
    setting, lowered to what fits the model's window at its reasoning effort
    (:func:`llmbatch.size`), ``extra_tokens`` being what a request carries
    beyond the task's own. 1 for a task that does not batch."""
    if task.batching is None:
        return 1
    return llmbatch.size(task.batching, llm, extra_tokens)


def forget() -> None:
    """Forget every roster read. For a test."""
    with _loaded_lock:
        _loaded.clear()


def require(program: str, task: Task) -> llmclient.Llm | None:
    """The model ``task`` asks, for a command that cannot do without it - or
    None after saying why there is none, or what asking it goes through is
    not here. For every command, before it does any work."""
    try:
        roster = load()
    except llmclient.LlmError as error:
        _refuse(str(error))
        return None
    ladder = roster.ladder(task)
    if not ladder:
        _refuse(roster.why_none(task))
        return None
    llm = ladder[0]
    if len(roster.models) > 1:
        runlog.detail("%s: %s (%s)" % (task.name, llm.name, llm.traits.describe()))
    purpose = "instructions are asked" if "web" in task.prefers else ""
    return llm if llmclient.preflight(llm, program, purpose) else None


def _refuse(why: str) -> None:
    safety.refuse("no language model to ask: %s.\n"
                  "See the llm settings in docs/settings.md, and docs/models.md.\n"
                  "Nothing was changed." % why, kind="config")


def optional(task: Task, environ=None) -> tuple[list[llmclient.Llm], str]:
    """The models ``task`` may ask, best first, for a step that uses one only
    where there is one - and, where there is none, why. Says nothing: the
    step decides whether its not being there is worth a line.

    None at all unless the run was given -A: a language model is asked only
    when the user asked for one. An ``environ`` of its own stands in for the
    run's say; the process's is the run's, which a worker was handed."""
    allowed = (runcontext.get(runcontext.AI_VARIABLE)
               if environ is None or environ is os.environ
               else environ.get(runcontext.AI_VARIABLE))
    if not allowed:
        return [], "language models are asked only under -A"
    try:
        roster = load(environ)
    except llmclient.LlmError as error:
        return [], str(error)
    ladder = [llm for llm in roster.ladder(task) if llmclient.usable(llm)]
    return ladder, "" if ladder else roster.why_none(task)
