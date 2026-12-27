"""What one ingest run knows: its settings, what it has found out so far, and
where its phases leave what the recap says.

The run of ``ingest-movies`` (`ingest_movies_run.Run`) is one of these with the
work its jobs do. ``ingest-series`` and the single-phase commands use the same
one and fill in what they need: every field has the value a run without it
works with.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Mapping

from medialib.lib import redo, safety

if typing.TYPE_CHECKING:
    from medialib.cli import (
        ingest_discs,
        ingest_extras,
        ingest_movies_carry,
        ingest_movies_lanes,
        ingest_series_run,
    )
    from medialib.lib import llmclient, modelmeter, tmdblookup


@dataclasses.dataclass(eq=False)
class State:
    """One run's settings and findings."""

    script_dir: str = ""
    ram_root: str = ""
    skips: safety.RunSkipLog = dataclasses.field(
        default_factory=safety.RunSkipLog)
    fragments_file: str = ""

    # --- what the options ask for ---------------------------------------------
    keep_parts: frozenset = frozenset()
    keep_languages: tuple = ("en",)
    subtitle_languages: typing.Any = None
    omit_phases: frozenset = frozenset()
    convert_remuxes: bool = False
    ai: bool = False
    # -R: the chapters made again for what has them.
    again: redo.Redo = redo.NOTHING

    # --- what the machine offers ----------------------------------------------
    # The plan whisper runs on (whisper.LazyPlan), settled when the first
    # commentary asks for it: most films have none, and settling it takes the
    # GPU from whatever is on it.
    whisper: Mapping = dataclasses.field(default_factory=dict)
    ffsubsync_quality: str = ""
    # Where the disks' turns are shared with the workers (see diskturn), and
    # the RAM a remux leaves free for other writers into the scratch.
    disk_turns: str = ""
    scratch_headroom: int = 0

    # --- which files there are, and what they are -----------------------------
    # What lists the root's films or episodes; None for a film library's.
    items: Callable[..., list] | None = None
    languages_of: Callable | None = None
    shows: ingest_series_run.Shows | None = None
    long_names: tmdblookup.LongNames | None = None
    # Which film each folder of the root being ingested is, before the tagging
    # names them: what the remux reads a film's original language off.
    film_tags: ingest_movies_lanes.FilmTags | None = None
    # The local IMDb lists' database (imdbdata.prepare), or "": what both the
    # dry run behind film_tags and the tagging ask for a title TMDb's search
    # cannot reach, a misspelt one above all.
    imdb: str = ""
    # What each film takes from its copy in the Plex library, looked up while
    # the run does its first phases.
    carry: ingest_movies_carry.LibraryCarry | None = None
    # Every folder's id across all roots in a full ingest, for duplicate-film
    # detection.
    tagged: dict | None = None
    # The disc rips done and the extras' names asked for, each read from its
    # file the first time, and the site the discs' listings come from.
    disc_record: ingest_discs.DoneRecord | None = None
    extras_asked: ingest_extras.AskedRecord | None = None
    disc_listing_site: typing.Any = None

    # --- what the recap says --------------------------------------------------
    unfixed_movies: list = dataclasses.field(default_factory=list)
    # The commentary transcripts that name a track their film no longer
    # numbers a commentary for, gathered across every folder of the run.
    commentary_orphans: list | None = None
    # The audio tracks that might be a commentary the file does not call one,
    # but were not sure enough to be flagged: one line each.
    unsure_commentaries: list = dataclasses.field(default_factory=list)
    # Films whose pre-existing subtitles could not be tested in the subtitle
    # lane (keyed by (st_dev, st_ino) so tagging renames keep them), held out
    # of SUBTITLES_DONE.
    untested_subtitle_movies: set | None = None

    # --- what the models were asked -------------------------------------------
    extras_llm: llmclient.Llm | None = None
    # Counted by the threads of this process.
    ocr_usage: modelmeter.Usage | None = None
    commentary_judge_usage: modelmeter.Usage | None = None
    commentary_names_usage: modelmeter.Usage | None = None
    # Files the counts are kept in, for the workers too.
    bonus_meter: str = ""
    film_year_meter: str = ""
    disc_meter: str = ""
    split_meter: str = ""
