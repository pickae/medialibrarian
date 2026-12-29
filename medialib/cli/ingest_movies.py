"""ingest-movies: a folder of downloaded films, ingested into a Plex-shaped
library.

Loose movies go into one folder each, names are cleaned until they stop
changing, bonus material is sorted into the folders Plex recognises, each film is
looked up on TMDb for its IMDb id, subtitles are moved, renamed, downloaded and
aligned, the mkv tags and track flags are refreshed from the track layout,
lossless audio is transcoded to the run's lossless audio target - opus by
default - and commentary tracks are extracted and transcribed, and finally
every film's main movie is remuxed once into an improved copy with the original
kept beside it as "<name> - old.mkv".

A main movie that is not Matroska is written into Matroska by that same remux,
so it is copied once rather than twice, and the phases before it work on it as
it arrived; its original is kept under its own extension ("<name> - old.mp4").
Every other video is muxed into Matroska once the layout is done.

The improvement is the interesting half, and it is one mkvmerge call: each
lossless track that was converted swaps for its conversion in place, excessive audio
and image-subtitle tracks are dropped, at most one surround tier survives per
language, the downloaded subtitles the film has no plain text track of are
muxed in, the commentary audio moves below the other audio, the commentary
transcripts are appended as subtitle tracks, and a
dual-layer Dolby Vision profile 7 is normalised to single-layer 8.1 - or, when
the video turns out to carry no Dolby Vision behind the container's claim, that
claim is dropped.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple

from medialib import commands
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import (
    audiotracks,
    bitrates,
    channellayout,
    clioptions,
    commentarytranscription,
    diskturn,
    durationcheck,
    editionchapters,
    encoderesume,
    enums,
    filmrecord,
    languages,
    objectaudio,
    pendingedits,
    plexnames,
    redo,
    releaseyear,
    runlog,
    safety,
    speakersubtitles,
    standin,
    subtitleocr,
    subtitletracks,
    toolcapture,
    treewalk,
)
from medialib.lib.runlog import log

USAGE_HEAD = """Usage:
    {program} [options] <movieDir>...

    movieDir      directory holding the movies to ingest. Several may be given:
                  each is worked through in full, one after the other, in the
                  order they were typed. With tagging each gets lists of its own,
                  named after it.

    Options
    -------"""

# What -R does again: the chapters of the films or episodes and the extras,
# the names of the extras the model was asked about, and the subtitles recorded
# as done.
REDO_PARTS = (redo.CHAPTERS, redo.NAMES, redo.SUBTITLES)

OPT_SPEC = """
f | <file> | read the name fragments to remove from <file> (one per line,
                  '#' comments and blank lines ignored). Default:
                  data/fragments.txt in the medialib data directory when it is
                  there, else no fragment removal.
r |  | also convert the remuxes, last of all, with convert-video -k,
                  writing each converted copy beside its film as its AV1
                  edition. The film itself is left as it is. A full ingest
                  only.
k | [part] | keep <part>, taking nothing away: audio (lossless audio stays
                  lossless), tracks (no track is dropped) and dv (a dual-layer
                  Dolby Vision profile 7 keeps its enhancement layer),
                  comma-separated; a bare -k keeps all three. Cannot be
                  combined with -r.
o | [phase] | omit <phase> from a full ingest: junk, subtitles, ocr,
                  roles, commentary, chapters, plex and tagging,
                  comma-separated; a bare -o omits all eight.
O | <phases> | do only these phases, each on its own, over the whole tree
                  below each folder given, in the order typed and stopping at
                  the first that fails: layout, roles, ocr, tagging,
                  subtitles, commentary, names, chapters, extras-chapters,
                  plex, multicut and backups, comma-separated. Cannot be combined with
                  -r, -k or -o.
A |  | let language models help (docs/models.md): in a full ingest
                  also chapter the extras that have no chapters, and in any
                  run let the identification, track, commentary, subtitle
                  and extras steps ask a model. Without -A none is asked,
                  and -O extras-chapters is refused.
""" + redo.option(REDO_PARTS).replace(" " * 20, " " * 18) + """
P | <text> | with -A: your own instructions for the chapters and for
                  names. For the extras' chapters, where they start and how
                  they are titled, e.g. "a chapter per scene"; the model then
                  reasons at medium effort and may search the web where it
                  can. For chapters from ChapterDB, which set a film
                  gets and how its titles are translated. For names, those
                  of extras whose file names say nothing, of numbered
                  commentaries, and of the speakers in their transcripts.
                  They make no step ask a model that would not, and no other
                  step is given them. With -O, one of layout, commentary,
                  names, chapters and extras-chapters has to be named.
w |  | with -O layout, tagging, subtitles, names, multicut or backups:
                  carry out what their dry run only lists. On its own it is
                  refused.
i | <file> | a list a dry run left, read back: with -O tagging the
                  unmatched list, filled in with ids; with -O layout the
                  layout plan, as you edited it. A dry run unless -w is
                  given."""

OPT_VARS = ("f:fragmentsOverride "
            "r:convertRemuxes P:instructions "
            "w:writeTags i:idList k:keepParts o:omitPhases "
            "O:onlyPhases R:redo")
OPT_COLUMN = 18
OPT_LONG = ("f:fragments "
            "r:convert-remuxes P:prompt w:write "
            "i:ids k:keep o:omit O:only R:redo")

# The single-phase sweeps -O names, in the order the page lists them. The
# words are -o's where -o has the same phase.
ONLY_PHASES = ("layout", "roles", "ocr", "tagging", "subtitles", "commentary",
               "names", "chapters", "extras-chapters", "plex", "multicut",
               "backups")

# Of those, the ones whose dry run -w carries out.
ONLY_WRITES = ("layout", "tagging", "subtitles", "names", "multicut",
               "backups")

# Of those, the ones that ask a language model, and so need -A.
ONLY_NEEDS_AI = ("extras-chapters",)

# The phases a full ingest can be told to omit with -o, in the order the page
# lists them: the page and the parser's arm must name the same ones.
OMIT_PHASES = ("junk", "subtitles", "ocr", "roles", "commentary",
               "chapters", "plex", "tagging")

USAGE_TAIL = """

    Phases
    ------
    A full ingest runs all but backups (extras-chapters only with -A,
    multicut only where the multiCut setting says so), one level below each
    folder given, and remuxes each film once into an improved copy, keeping
    the original as "<name> - old.mkv". A film that is not Matroska is
    written into it by that same remux, and a DVD, Blu-ray or 4K Blu-ray
    disc - an .iso, or a VIDEO_TS or BDMV folder - is
    first ripped into the film and its extras (makemkvcon), and kept. -O
    runs them one at a time over the whole tree.
    junk             deletes release junk (movieJunkExtensions) and samples
    layout           rips discs, remuxes into Matroska, gives each film a
                     folder, sorts the extras, cleans the names and joins
                     a split film's parts into one file (joinFilmParts);
                     with -O a dry run that lists its moves, unless -w
    roles            puts the subtitles' forced and SDH flags right
    ocr              reads picture subtitles into text (seconv)
    tagging          writes the IMDb id and editions into the names (tmdbApiKey)
    subtitles        downloads, syncs and tests the subtitles spokenLanguages
                     names
    commentary       finds and transcribes the commentary tracks (whisper)
    names            names numbered commentaries after who speaks in them
    chapters         gives the films their disc's chapters from ChapterDB
    extras-chapters  chapters the extras by the language model (-A)
    plex             compares each film with the Plex library's copy, and
                     carries over what it lacks
    multicut         reports how the cuts of one film differ, and with -w
                     writes one file that plays them all, where the shorter
                     ones are the longest with scenes left out
    backups          drops the (old) originals whose copies pass the checks

    Dependencies
    ------------
    Required: ffmpeg, mkvtoolnix, mediainfo. The optional tools, and what a
    run does without each, are in docs/requirements.md.

    Everything else: docs/commands/ingest-movies.md"""

# The smallest a real movie file can be: an .mkv under this holds seconds of
# video, so the cleanup treats it as one of the sample clips that ship next to a
# release rather than as a movie.
MIN_MOVIE_BYTES = 1000 * 1024

# The folder qBittorrent puts the files a download was told to skip in, which
# the cleanup deletes whole wherever it sits. Only this exact name: a film
# folder can have the word "unwanted" in its title.
UNWANTED_FOLDER = ".unwanted"

# Subtitle syncing is governed by two different numbers, which ffsubsync keeps
# apart: the search window it looks for an offset IN, and the offset it is still
# willing to BELIEVE. An offset outside the window does not make ffsubsync give
# up - it returns the best scoring offset inside it, a wrong sync that looks
# clean - so the window stays wide and the quality threshold is what rejects an
# implausible result.
MAX_SYNC_OFFSET = "600"
# A downloaded subtitle is often cut for a different release, so tens of seconds
# can be legitimate; past a minute it is far likelier to be the wrong release.
MAX_SYNC_QUALITY_OFFSET = "60"
# A whisper transcript is made FROM the audio it is synced against, so its true
# offset is ~0: one tight number serves as both window and credibility limit.
MAX_WHISPER_SYNC_OFFSET = "5"

# Plex bonus-material categories and the keywords that identify them, in priority
# order - the first matching row wins. A keyword is found anywhere in the name, in
# any case, with or without its accents (:func:`languages.unaccented`), and is
# spelled as the disc of its language spells it; the English ones come first.
# https://support.plex.tv/articles/local-files-for-trailers-and-extras/
BONUS_CATEGORIES = (
    ("Behind The Scenes", (
        "behind the scene", "behind-the-scene", "making of", "making-of",
        "inside", "revealed", "filming", "backstage", "behind the camera",
        "on the set", "on location", "set visit", "set tour", "b-roll",
        "production diar", "video diar", "effects breakdown", "vfx breakdown",
        # German, Dutch, Swedish, Danish, Norwegian
        "hinter den kulissen", "dreharbeiten", "entstehung",
        "achter de schermen", "bakom kulisserna", "bag kulisserne",
        "bak kulissene",
        # French, Spanish, Portuguese, Italian
        "coulisses", "tournage", "detrás de las cámaras", "detrás de cámaras",
        "así se hizo", "cómo se hizo", "rodaje", "bastidores",
        "por trás das câmeras", "dietro le quinte",
        # Polish, Czech, Hungarian, Finnish, Turkish
        "za kulisami", "zákulisí", "z natáčení", "így készült",
        "kulissien takana", "kamera arkası",
        # Russian, Japanese, Korean, Chinese
        "за кадром", "как снимали", "о съёмках", "メイキング", "메이킹",
        "幕后", "幕後")),
    ("Deleted Scenes", (
        "deleted scene", "delete scene", "extended scene", "alternate",
        "deleted footage", "deleted sequence", "unused scene", "unused footage",
        "additional scene", "lost scene", "omitted scene", "alternative ending",
        "alternative opening", "alternative scene", "extended ending",
        # German, Dutch, Swedish, Danish and Norwegian
        "entfallene szene", "gelöschte szene", "geschnittene szene",
        "erweiterte szene", "alternatives ende", "verwijderde scène",
        "borttagna scener", "bortklippta scener", "slettede scener",
        # French, Spanish and Portuguese, Italian
        "scène coupée", "scènes coupées", "scène supprimée",
        "scènes supprimées", "fin alternative", "escena eliminada",
        "escenas eliminadas", "final alternativo", "cenas deletadas",
        "cenas cortadas", "cenas excluídas", "cenas eliminadas",
        "scena eliminata", "scene eliminate", "scene tagliate",
        "finale alternativo",
        # Polish, Czech, Hungarian, Finnish, Turkish
        "usunięte sceny", "sceny usunięte", "vymazané scény",
        "vystřižené scény", "kimaradt jelenet", "törölt jelenet",
        "poistetut kohtaukset", "silinmiş sahne", "silinen sahne",
        # Russian, Japanese, Korean, Chinese
        "удалённые сцены", "вырезанные сцены", "未公開シーン", "削除シーン",
        "삭제 장면", "삭제장면", "删减片段", "刪減片段")),
    ("Interviews", languages.SPOKEN_KEYWORDS + languages.SPOKEN_TITLE_KEYWORDS),
    ("Shorts", (
        "short", "kurzfilm", "korte film", "kortfilm", "court métrage",
        "court-métrage", "courts métrages", "courts-métrages", "cortometraje",
        "curta-metragem", "curta metragem", "cortometragg", "krótkometraż",
        "krátký film", "rövidfilm", "lyhytelokuva", "kısa film",
        "короткометраж", "短編", "단편", "短片")),
    ("Trailers", (
        "trailer", "teaser", "preview", "spot", "promo", "sneak peek",
        "tv commercial", "coming attraction", "vorschau", "bande-annonce",
        "bande annonce", "zwiastun", "upoutávka", "előzetes", "fragman",
        "трейлер", "тизер", "予告", "예고", "预告", "預告")),
    ("Scenes", (
        "test", "blooper", "outtake", "gag", "reel", "out-take", "goof",
        "flubs", "audition", "drehpannen", "versprecher", "probeaufnahmen",
        "bêtisier", "tomas falsas", "erros de gravação", "errori sul set",
        "papere", "кинопробы", "неудачные дубли", "ng集", "ngシーン")),
    ("Other", (
        "review", "trivia", "rezension", "filmkritik", "recensie", "recension",
        "reseña", "recenzja", "recenze", "рецензия", "レビュー", "리뷰",
        "影评", "影評")),
)

# Longer words that contain a short bonus keyword as a false substring.
# Blanked out before checking that keyword so run-together names like "TVSpot"
# and "Screentest" still match while "Spotlight", "Contest" or "Chateau" do not.
_BONUS_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "talk": ("stalk",),
    "chat": ("chateau",),
    "spot": ("spotlight", "hotspot", "despot", "spotting", "spotted",
             "spotless"),
    "promo": ("promotional", "promontor"),
    "test": ("contest", "protest", "detest", "attest", "latest", "greatest",
             "hottest", "fastest", "brightest", "darkest", "sweetest",
             "smartest", "shortest", "fittest", "slightest", "tightest",
             "lightest", "quietest", "softest", "swiftest", "cutest",
             "neatest", "politest", "testament", "testimon", "testif",
             "intestin"),
    "gag": ("gaga", "engag", "luggage", "baggage", "mortgage"),
    "reel": ("freelanc", "reelect"),
    "review": ("preview",),
}

# "short" is matched as a standalone word (singular or plural) so
# "Shortened Opening" does not land in Shorts while "A Short", "Animated
# Shorts" and "Short_Film" do.
_SHORT_WORD = re.compile(r"(?<![a-z])shorts?(?![a-z])")

_TRAILING_YEAR = re.compile(r"\s*\(?([12][0-9]{3})\)?\s*$")

# The folder names that hold bonus material rather than a film: every category
# above, plus Featurettes - the folder extras land in before they are sorted.
# DERIVED, because a category added above but missing here would have its folder
# treated as a film folder and each featurette in it remuxed as a feature.
#
# The same list lives in :data:`plexnames.BONUS_FOLDERS`, which is where the
# rest of the library asks what may sit inside a film's folder; only a category
# added here that Plex's own list has not caught up with is this script's alone.
BONUS_FOLDER_NAMES = ("Featurettes",) + tuple(
    name for name, _keywords in BONUS_CATEGORIES)

# The first four bytes of an EBML document, which is what a Matroska file
# starts with. Releases do ship an MP4 under a ".mkv" name, and mkvpropedit
# answers for one with "not a Matroska file or it could not be found" - which
# reads as the film being missing when it is right there.
MATROSKA_MAGIC = b"\x1a\x45\xdf\xa3"

# Canonical definitions live in :mod:`medialib.lib.enums` so library modules
# (such as :mod:`medialib.lib.ailistproposals`) never import from ``cli``.
JUNK_EXTENSIONS = enums.JUNK_EXTENSIONS
SAMPLE_NAMES = enums.SAMPLE_NAMES

# The field separator the track reads join on, which cannot appear in a track
# name.
UNIT = "\x1f"

_TWO_LETTER = re.compile(r"^[a-z][a-z]$")

# What an append puts on the end of a title when one commentary has transcripts
# in more than one language, so the two are told apart in the player.
_LANGUAGE_MARKER = re.compile(r"\s*\([A-Za-z]{2,3}\)$")


def spec(program: str) -> "clioptions.Spec":
    # The -o value: a comma list of the phases, a bare -o claiming nothing.
    # Built from OMIT_PHASES so the arm and the page name the same ones.
    omit_arm = ("^(" + "|".join(OMIT_PHASES) + ")(,("
                + "|".join(OMIT_PHASES) + "))*$")
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        flags=("optionalArg:k:^(audio|tracks|dv)(,(audio|tracks|dv))*$"
               " optionalArg:o:" + omit_arm),
        column=OPT_COLUMN,
        tail=USAGE_TAIL,
        no_args_with_credits=False,
        no_args_stream="stderr",
    ))


# --- the pure questions -------------------------------------------------------

def is_bonus_folder(path: str) -> bool:
    """``isBonusFolder``: does this folder hold bonus material rather than a
    film? The guard every per-movie phase opens with.

    Asked of the folder's own last component, and answered by
    :func:`plexnames.is_bonus_folder_name` - one answer for the whole library,
    because the phase that decides what to remux and the phase that decides
    what is a film folder have to agree about what a "Featurettes" is. The
    categories above are asked after it, so one added here before Plex's list
    knows it is still not mistaken for a film.
    """
    name = os.path.basename(path.rstrip("/"))
    if plexnames.is_bonus_folder_name(name):
        return True
    return any(name.endswith(candidate) for candidate in BONUS_FOLDER_NAMES)


def _keyword_matches(keyword: str, folded: str) -> bool:
    """Whether ``keyword`` matches ``folded``, after blanking false-positive
    superstrings for short keywords and anchoring ``short`` as a whole word."""
    if keyword == "short":
        return _SHORT_WORD.search(folded) is not None
    exclusions = _BONUS_EXCLUSIONS.get(keyword)
    if exclusions:
        cleaned = folded
        for word in exclusions:
            if word in cleaned:
                cleaned = cleaned.replace(word, " ")
        return keyword in cleaned
    return keyword in folded


def bonus_category_for(name: str) -> str:
    """Which Plex bonus folder an extra belongs in, or "" for one that stays put.

    The table's order is the priority: the first matching category wins.
    """
    folded = languages.unaccented(name)
    for subfolder, keywords in BONUS_CATEGORIES:
        if any(_keyword_matches(languages.unaccented(keyword), folded)
               for keyword in keywords):
            return subfolder
    return ""


def _film_title_year(folder: str) -> tuple[str, str]:
    """The film's title and 4-digit year read from its folder name, even before
    ``rename_folders`` has cleaned dots and brackets."""
    base, _tag = plexnames.untagged_base(os.path.basename(folder))
    year = plexnames.year_of(base)
    if year:
        return plexnames.untitled_base(base, year).strip(), year
    cleaned = " ".join(base.replace(".", " ").replace("_", " ").split())
    match = _TRAILING_YEAR.search(cleaned)
    if match:
        return releaseyear.as_read(cleaned[:match.start()].strip(),
                                   match.group(1))
    return cleaned, ""


# --- reading a file's tracks --------------------------------------------------


def _identify(movie: str) -> list:
    """``mkvmerge -J``, read into tracks.

    mkvmerge exits 1 on non-fatal WARNINGS while still printing valid JSON, so
    the exit is not checked: an unguarded non-zero there would abort the whole
    ingest mid-phase. A genuine parse failure yields no tracks, which every
    caller already treats as nothing to do.

    A film that is not Matroska yet is read as the copy the improve remux
    writes of it will read: the codec id mkvmerge gives each codec, every
    track default and none forced, as mkvmerge writes them, and the edits
    held for it (:mod:`pendingedits`) as though they had been written.
    """
    import json
    try:
        done = filmrecord.output(["mkvmerge", "-J", movie], movie)
        document = json.loads(done.stdout.decode("utf-8", "surrogateescape"))
    except (OSError, ValueError):
        return []
    if not isinstance(document, dict):
        return []

    container = document.get("container")
    matroska = not isinstance(container, dict) or \
        container.get("type") in (None, "Matroska")
    tracks = []
    for entry in document.get("tracks") or []:
        if not isinstance(entry, dict):
            continue
        properties = entry.get("properties") or {}
        if not matroska:
            properties = dict(properties)
            properties.setdefault("codec_id", trackmodel.codec_id_for(
                _as_text(entry.get("codec"))))
            properties.setdefault("default_track", True)
            properties.setdefault("forced_track", False)
        tracks.append(trackmodel.Track(
            id=_as_text(entry.get("id")),
            type=_as_text(entry.get("type")),
            codec=_as_text(properties.get("codec_id")),
            channels=_as_text(properties.get("audio_channels")),
            language=_as_text(properties.get("language")),
            language_ietf=_as_text(properties.get("language_ietf")),
            name=_as_text(properties.get("track_name")),
            commentary=_as_text(properties.get("flag_commentary")),
            default=_as_text(properties.get("default_track")),
            forced=_as_text(properties.get("forced_track")),
            dimensions=_as_text(properties.get("pixel_dimensions")),
            visual_impaired=_as_text(
                properties.get("flag_visual_impaired")),
            original=_as_text(properties.get("flag_original")),
            hearing_impaired=_as_text(
                properties.get("flag_hearing_impaired")),
            frames=_as_text(properties.get("tag_number_of_frames") or "")))
    if not matroska:
        for position, fields in pendingedits.track_edits(movie).items():
            if 0 < position <= len(tracks):
                for field, value in fields.items():
                    setattr(tracks[position - 1], field, value)
    return tracks


def propedit_tracks(movie: str, arguments: list) -> str:
    """mkvpropedit's track ``arguments`` made on ``movie``: "" when they
    were, its complaint when not. A film not Matroska yet has them held for
    the improve remux to write into its copy (:mod:`pendingedits`)."""
    if pendingedits.is_not_matroska(movie) \
            and pendingedits.hold_track_edits(movie, arguments):
        return ""
    return _run_capture(["mkvpropedit", movie] + arguments)


def needs_matroska_copy(movie: str) -> bool:
    """Whether the improve remux's copy of ``movie`` is its first Matroska
    ``.mkv``: a film that is not Matroska, or one that is under another
    name (a WebM)."""
    return _is_matroska(movie) is False \
        or not movie.lower().endswith(".mkv")


def _as_text(value) -> str:
    """The value as text, a null-valued property rendered as the literal "null"
    - what every comparison here is written against."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


def read_track_info(movie: str) -> tuple:
    """``readTrackInfo``: the six per-track arrays, in mkvmerge's order.

    The shape the commentary library expects from its caller.
    """
    tracks = _identify(movie)
    return ([t.name for t in tracks], [t.codec for t in tracks],
            [t.channels for t in tracks], [t.commentary for t in tracks],
            [t.type for t in tracks], [t.language for t in tracks])


def _object_flags(movie: str, tracks: list) -> None:
    """Which audio tracks carry object-based metadata (Dolby Atmos / DTS:X), and
    which carry a matrixed Dolby Surround EX channel.

    One mediainfo pass gives each track's commercial name, object count and
    settings mode in the same file order as the mkvmerge list, so the a-th audio
    track here is the a-th one mediainfo reports. A mediainfo that cannot read
    the file leaves every flag empty and the ladder deduplicates on codec and
    channels alone.
    """
    import json
    rows = []
    try:
        done = filmrecord.output(["mediainfo", "--Output=JSON", movie],
                                 movie)
        document = json.loads(done.stdout.decode("utf-8", "surrogateescape"))
        for entry in (document.get("media") or {}).get("track") or []:
            if not isinstance(entry, dict):
                continue
            if enums.shell_lower(_as_text(entry.get("@type"))) != "audio":
                continue
            extra = entry.get("extra") or {}
            rows.append((entry.get("Format_Commercial_IfAny") or "-",
                         _as_text(extra.get("NumberOfDynamicObjects") or "-"),
                         entry.get("Format_Settings_Mode") or "-"))
    except (OSError, ValueError, AttributeError):
        rows = []

    audio_index = 0
    for track in tracks:
        if not track.is_audio:
            continue
        commercial, objects, mode = rows[audio_index] \
            if audio_index < len(rows) else ("", "", "")
        track.objects = objectaudio.audio_object_flag(commercial, objects,
                                                      track.name)
        track.ex = objectaudio.audio_ex_flag(mode, track.name)
        audio_index += 1


# --- the phases ---------------------------------------------------------------


def _is_matroska(path: str) -> bool | None:
    """Whether the file starts with EBML's magic, or None when it could not be
    read at all.

    None rather than False: a file nothing can open is not a file that needs
    remuxing, and reading it as one is how an unreadable film gets rewritten
    rather than reported.
    """
    try:
        with open(path, "rb") as handle:
            return handle.read(len(MATROSKA_MAGIC)) == MATROSKA_MAGIC
    except OSError:
        return None


# What a converted or cut track in the RAM scratch is written as.
CONVERTED = (".opus", ".flac", ".mka")


def lossless_path(ram_root: str, movie: str, track_id) -> str:
    """Where a track's converted lossless audio waits for the improved copy:
    in the run's RAM scratch, under a mirror of the film's own path, so the
    transcode and the remux - in different processes - name it alike and
    nothing of it is ever written beside the film. The extension is the run's
    lossless audio target: .opus or .flac."""
    base = os.path.splitext(os.path.realpath(movie))[0]
    return "%s/lossless%s_%s.%s" % (ram_root, base, track_id,
                                    trackmodel.lossless_audio_target())


def forget_lossless(ram_root: str, movie: str) -> None:
    """The film's converted lossless tracks, gone from RAM once its remux is
    done with them, whatever came of it: the opus and the flac alike, so the
    target differing between the two cannot leave the other behind in RAM."""
    first = lossless_path(ram_root, movie, 0)
    directory = os.path.dirname(first)
    start = os.path.basename(first)[
        :-len("0." + trackmodel.lossless_audio_target())]
    for name in _names_in(directory):
        if name.startswith(start) and name.endswith(CONVERTED):
            safety.remove_quietly(os.path.join(directory, name))


def opus_encoding(movie: str, index: int, channels: str,
                  bitrate: str, column: str = "normal") -> tuple | str:
    """How audio stream ``index`` of ``movie`` is encoded to opus: (the
    ffmpeg options that keep its layout, the channels and the bitrate it is
    encoded at) - or why it cannot be, "" where that is not worth a word.
    ``column`` is the one of :mod:`medialib.lib.bitrates` that ``bitrate`` is
    from.

    The layout is :func:`channellayout.opus`'s to settle; one it has no
    answer for is kept lossless."""
    source_layout = ""
    if channels not in ("1", "2"):
        source_layout = _probe([
            "ffprobe", "-v", "quiet", "-select_streams", "a:%d" % index,
            "-show_entries", "stream=channel_layout",
            "-of", "default=nk=1:nw=1", movie]).strip()
    held = channellayout.opus(int(channels), source_layout)
    if held is None:
        return ("its %s-channel layout %r has no opus equivalent"
                % (channels, source_layout or "unknown"))
    if held.channels != int(channels):
        channels = str(held.channels)
        padded = bitrates.audio_bitrate(channels, column)
        if not padded:
            return ""
        bitrate = padded
    return list(held.args), channels, bitrate


def flac_encoding(channels: str) -> tuple | str:
    """How a lossless track is encoded to flac: () - flac takes the channels
    as they are, so there is nothing to keep - or why it cannot be, "" where
    that is not worth a word.

    Up to flac's eight of them. Past that, or a count the probe cannot give,
    the lossless stays."""
    if channels.isdigit() and int(channels) <= 8:
        return ()
    return "its %s-channel audio is past flac's eight channels" % channels


def check_audio_tracks(movie: str, root: str, ram_root: str) -> None:
    """``checkAudioTracks``: every lossless track transcoded to the run's
    lossless audio target (see :func:`trackmodel.lossless_audio_target`),
    into the RAM scratch (see :func:`lossless_path`): opus, the default, at the per-channel
    target bitrate, or flac, which takes the channels as they are, up to eight
    of them.

    A track the target cannot take - a 3/4-channel source whose layout the
    probe cannot read for opus, a bed above flac's eight channels - is kept
    lossless and said so, and a track the target is already in - flac, when
    the target is flac - is left alone without a word."""
    safety.trap_worker_abort()
    if is_bonus_folder(os.path.dirname(movie)):
        return

    target = trackmodel.lossless_audio_target()
    tracks = _identify(movie)
    types = [track.type for track in tracks]
    file_duration = None

    for position, track in enumerate(tracks, start=1):
        if not trackmodel.is_lossless_track_codec(track.codec):
            continue
        # mkvtools index the whole matroska while ffmpeg indexes each track type
        # separately and from zero.
        index = trackmodel.audio_stream_index(position, types)
        channels = track.channels
        if target == "flac":
            # Already the target, mono included: nothing to convert. The
            # mono-TV quirk that keeps an opus run from converting a FLAC 1.0
            # mono is the opus mono's, not the flac's.
            if "flac" in enums.shell_lower(track.codec):
                continue
            encoding = flac_encoding(channels)
            if isinstance(encoding, str):
                if encoding:
                    log("WARNING: audio track %d kept as it is, %s: %s"
                        % (position - 1, encoding,
                           "./" + os.path.relpath(movie, root)))
                continue
            convert_args = ["-c:a", "flac"]
            what = "to flac (%sch)" % channels
            failed = "flac transcode failed, the track stays lossless"
        else:
            if "flac" in enums.shell_lower(track.codec) and channels == "1":
                # FLAC 1.0: barely worth it, and some TVs choke on opus mono, so
                # the lossless stays.
                continue
            column = "comment" if track.is_commentary else "normal"
            bitrate = bitrates.audio_bitrate(channels, column)
            if not bitrate:
                continue
            encoding = opus_encoding(movie, index, channels, bitrate, column)
            if isinstance(encoding, str):
                if encoding:
                    log("WARNING: audio track %d kept as it is, %s: %s"
                        % (position - 1, encoding,
                           "./" + os.path.relpath(movie, root)))
                continue
            layout_args, channels, bitrate = encoding
            convert_args = (["-c:a", "libopus", "-b:a", bitrate + "k"]
                            + layout_args)
            what = "to opus (%sk, %sch)" % (bitrate, channels)
            failed = "opus transcode failed, the track stays lossless"

        converted = lossless_path(ram_root, movie, position - 1)
        os.makedirs(os.path.dirname(converted), exist_ok=True)
        # The source duration is the same for every track, so probe it once.
        if file_duration is None:
            file_duration = _duration_of(movie)

        # The whole film is read for the one track, as fast as the encode
        # takes it - on a spinning disk faster than it can give it for more
        # than one film at once, so on the disk's turn.
        with diskturn.turn(movie):
            log("Transcoding audio track %d %s: %s"
                % (position - 1, what,
                   "./" + os.path.relpath(movie, root)))
            status = _run(["ffmpeg", "-y", "-loglevel", "error", "-nostats",
                           "-i", movie, "-vn", "-map", "0:a:%d" % index,
                           # Without it the movie's title lands in the
                           # converted track as a TITLE comment, which
                           # mkvmerge would take as the track's name.
                           "-map_metadata", "-1"]
                          + convert_args + [converted])
        if status != 0:
            # Half a conversion - a full tmpfs, most likely - would otherwise
            # be muxed in as the track.
            safety.remove_quietly(converted)
            log("WARNING: %s (track %d): %s"
                % (failed, position - 1, movie))
        else:
            # The status said a file was written, not that the whole track went
            # into it. A short one would be muxed in as the track, so it is
            # removed, and the track stays lossless.
            durationcheck.verify(
                "%s (audio track %d)" % ("./" + os.path.relpath(movie, root),
                                         position - 1),
                movie, converted, file_duration)


# --- the improved copy --------------------------------------------------------

def gather_commentary_transcripts(base: str, tracks: list,
                                  say=None) -> list:
    """``gatherCommentaryTranscripts``: the transcripts to append as commentary
    subtitle tracks, as (srt, language, title) triples.

    A transcript that tells its speakers apart is two files, the ``.ass``
    with their names and the plain ``.srt`` (:mod:`speakersubtitles`): both
    are appended, under the same title, the ASS first. Which of the two a
    track in the file already is, its codec says.

    A transcript the movie already carries as a subtitle track is left out, or
    every run would pile another identical track on top of what the last one
    left - and only that one: the commentaries the file is missing are appended
    beside it. ``say`` is where that is said, the run's log when not given.
    """
    say = say or log
    found = []
    # What every commentary of this film is called, which is what says whether a
    # cropped title still points at one of them and at no other.
    siblings = [_source_title(other) for other in tracks
                if other.is_audio and other.is_commentary]
    # The commentary subtitles whose title does not say which commentary they
    # are of. Those cannot be told apart by name, so they are matched one for
    # one instead: one of them in the file stands for one such commentary, and
    # the rest are still missing.
    unplaced = [other for other in tracks if _is_transcript_subtitle(other)
                and not _identifies_one(other.name, siblings)]
    for track in tracks:
        if not (track.is_audio and track.is_commentary):
            continue
        # Looked for by the track rather than by the whole name the
        # transcription gave the file: that name ends in whatever was left of
        # the track's own name after the cut for length, and the cut moves with
        # every other part of the path. The film and the track number are the
        # part of it no cut may reach.
        directory, prefix = commentarytranscription.split_prefixes(
            commentarytranscription.commentary_prefixes(base, track.id))

        # Gathered before any is muxed, so a track with more than one can have
        # the language put into their titles - and one per language, because
        # two files cut at different places are two copies of one transcript
        # and appending both would put the same subtitle track in twice. The
        # longest name wins, that being the one that lost the least of the
        # track's own name to the cut.
        best: dict = {}
        for candidate in sorted(_names_in(directory)):
            if not (candidate.startswith(prefix)
                    and speakersubtitles.is_transcript_name(candidate)):
                continue
            form = speakersubtitles.form_of_path(candidate)
            suffix = os.path.splitext(candidate)[0].rpartition(".")[2]
            # One written by an older version carries no language suffix at
            # all; those were always English.
            language = suffix if _TWO_LETTER.match(suffix) else "eng"
            if len(candidate) >= len(best.get((language, form), "")):
                best[(language, form)] = candidate
        # By language, and within one the ASS first: "ass" sorts before "srt".
        transcripts = [(os.path.join(directory, name), language)
                       for (language, _form), name in sorted(best.items())]
        spoken_in = {language for _path, language in transcripts}

        for srt, language in transcripts:
            title = _source_title(track)
            if len(spoken_in) > 1:
                title = "%s (%s)" % (title, language.upper())
            form = speakersubtitles.form_of_path(srt)
            already = _already_a_subtitle(tracks, title, language, siblings,
                                          form)
            if already is None:
                # Nothing to match this one on but the count.
                already = _take_unplaced(unplaced, language, form)
            if already:
                say("  Commentary transcript already a subtitle track in the "
                    "file, not appending it again: " + title)
                continue
            # Appended under the track's own name whole, never the cut one: a
            # title that had to be cut is what left the doubt in the first
            # place.
            say("  Appending the commentary transcript: %s, %s"
                % (title, os.path.basename(srt)))
            found.append((srt, language, title))
    return found


def _source_title(track) -> str:
    """The title a commentary track's transcript is appended under: the track's
    own name, or the word itself for a track that has none."""
    return track.name if track.name and track.name != "null" \
        else commentarytranscription.COMMENTARY_NO_NAME


def _identifies_one(title: str, siblings: list) -> bool:
    """Whether a title says WHICH of a film's commentaries it is: exactly one of
    them is named that, or named something this is the front of.

    The film's own commentary tracks are what decides, and nothing else. A
    number says which as surely as a list of names does, so "Commentary 2" is an
    answer in a film whose tracks are numbered - until a cut for length takes
    the number off and leaves "Commentary", which every one of them fits. By
    that same measure the bare word IS an answer in a film that has one
    commentary, there being nothing else it could be of.

    A language marker an append put on the end is not part of the name.
    """
    title = _LANGUAGE_MARKER.sub("", title or "").strip()
    if not title:
        return False
    return sum(1 for name in siblings if name.startswith(title)) == 1


def _is_transcript_subtitle(track) -> bool:
    """Whether a track is the kind of thing an appended transcript is: a TEXT
    subtitle flagged as a commentary. The image subtitles a disc ships are
    neither, however they are named."""
    return (track.is_subtitle and track.is_commentary
            and track.subtitle_form == "text")


def _take_unplaced(unplaced: list, language: str, form: str = "srt") -> bool:
    """Whether one of the file's commentary subtitles that says of which
    commentary it is nothing stands for this transcript - and, where it does,
    spends it, so the next such commentary of the film is matched against what
    is left rather than against the same track again. ``form`` is the
    transcript's :func:`speakersubtitles.form_of_path`, which the track's
    codec has to match."""
    for track in unplaced:
        if (languages.same_language_tag(track.language, language)
                and speakersubtitles.form_of_codec(track.codec) == form):
            unplaced.remove(track)
            return True
    return False


def _already_a_subtitle(tracks: list, title: str, language: str,
                        siblings: list, form: str = "srt"):
    """Whether this transcript is already a subtitle track of the film, or None
    for a title that cannot answer the question.

    The track has to be a commentary subtitle of the same language and the
    same ``form`` - an ASS with speakers or a plain srt, by its codec - and to
    name the same commentary - see :func:`_same_commentary`. A title that does
    not say which of the film's commentaries it is of answers nothing at all,
    and says so.
    """
    if not _identifies_one(title, siblings):
        return None
    for track in tracks:
        if not _is_transcript_subtitle(track):
            continue
        if not languages.same_language_tag(track.language, language):
            continue
        if speakersubtitles.form_of_codec(track.codec) != form:
            continue
        if _same_commentary(track.name, title, siblings):
            return True
    return False


def _same_commentary(have: str, want: str, siblings: list) -> bool:
    """Whether a commentary subtitle already in the file is of the commentary
    this transcript is of.

    The same name is the same commentary. So is a name that is the other one cut
    short from the left - the filesystem cut the file one of them was named
    after - but only while what is left of it still says which commentary that
    is: a stub the film's other commentaries fit as well is no answer, and a
    transcript is appended under its whole name rather than passed over on a
    maybe.
    """
    have, want = (have or "").strip(), (want or "").strip()
    if not have or not want:
        return False
    if have == want:
        return True
    short, long = (have, want) if len(have) < len(want) else (want, have)
    if not long.startswith(short):
        return False
    return _identifies_one(short, siblings)


def subtitle_roles(tracks: list) -> dict:
    """Each subtitle track's role, {track id: role}: what its flags and name
    say, corrected by how long it is beside the longest OTHER subtitle the
    film carries (:func:`subtitletracks.refine_role`)."""
    subtitles = [track for track in tracks if track.is_subtitle]
    roles = {}
    for track in subtitles:
        reference = max((other.cues for other in subtitles
                         if other is not track
                         and other.subtitle_role != "commentary"), default=0)
        flagged = (track.forced == "true"
                   or track.hearing_impaired == "true"
                   or track.commentary == "true")
        roles[track.id] = subtitletracks.refine_role(
            track.subtitle_role, track.cues, reference,
            name="" if track.name == "null" else track.name,
            language=track.language, flagged=flagged)
    return roles


def needs_reading(track) -> bool:
    """Whether a subtitle's text is worth reading for its role: a text track
    that says, by flag and name, it is the plain subtitle - the one an SDH
    track nobody marked passes for."""
    return (track.is_subtitle and track.subtitle_form == "text"
            and track.subtitle_role == "full")


def subtitle_role_edits(tracks: list, texts=None) -> dict:
    """The subtitle tracks whose role the file says wrong, as {track id:
    (role it says, role it is)}: the role :func:`subtitle_roles` measures,
    and for a text track the ``texts`` map holds - {track id: its cues' text}
    - the SDH (or borderline role) its text reads as. A commentary is never
    changed, nor changed into."""
    texts = texts or {}
    subtitles = [track for track in tracks if track.is_subtitle]
    edits = {}
    for track in subtitles:
        reference = max((other.cues for other in subtitles
                         if other is not track
                         and other.subtitle_role != "commentary"), default=0)
        flagged = (track.forced == "true"
                   or track.hearing_impaired == "true"
                   or track.commentary == "true")
        said = track.subtitle_role
        measured = subtitletracks.refine_role(
            said, track.cues, reference,
            texts=texts.get(track.id),
            name="" if track.name == "null" else track.name,
            language=track.language, flagged=flagged)
        if said != measured and "commentary" not in (said, measured):
            edits[track.id] = (said, measured)
    return edits


def audio_role_edits(tracks: list) -> dict:
    """The audio tracks whose role their flags and name say wrong, as {track
    id: (role they say, role it is)}: a track neither flag nor known name
    settles, whose title still says something beyond its language and
    channels, as a light model reads it (:func:`audiotracks.refine_audio_role`).
    A flagged track is never asked about."""
    edits = {}
    for track in tracks:
        if not track.is_audio:
            continue
        said = track.audio_role
        measured = audiotracks.refine_audio_role(
            said, name="" if track.name == "null" else track.name,
            language=track.language,
            flagged=(track.commentary == "true"
                     or track.visual_impaired == "true"))
        if said != measured:
            edits[track.id] = (said, measured)
    return edits


def role_edit_arguments(track, said: str, measured: str) -> list:
    """The mkvpropedit ``--set`` arguments that make a track's flags say
    ``measured`` where they said ``said``. A forced track that is the whole
    dialogue loses the word "forced" from its name as well, or the next run's
    tag refresh would flag it forced again from its name. An audio track is
    flagged a commentary or an audio description; a score or effects has no
    flag of its own (:func:`audio_role_edit_arguments`)."""
    if track.is_audio:
        return audio_role_edit_arguments(measured)
    sets = []
    if measured == "forced":
        sets.append("flag-forced=1")
    elif said == "forced":
        sets.append("flag-forced=0")
        name = "" if track.name == "null" else track.name
        if languages.is_forced_name(name):
            sets.append("name=" + languages.without_forced_word(name))
    if measured == "sdh":
        sets.append("flag-hearing-impaired=1")
    arguments = []
    for one in sets:
        arguments += ["--set", one]
    return arguments


def audio_role_edit_arguments(measured: str) -> list:
    """The mkvpropedit ``--set`` arguments for an audio track found to be
    ``measured``: the commentary or visually-impaired flag, and no language
    for music with no words in it. Matroska has no flag for an interview, which
    is transcribed and kept as a commentary is, and so is flagged as one."""
    if measured in ("commentary", "interview"):
        return ["--set", "flag-commentary=1"]
    if measured == "description":
        return ["--set", "flag-visual-impaired=1"]
    if measured in ("score", "effects"):
        return ["--set", "language=zxx"]
    return []


def _measured_role_edits(movie: str, tracks: list) -> dict:
    """:func:`subtitle_role_edits` for a film, its subtitles measured: the
    lines of each (``Track.frames``, counted where the file has no statistics
    tags for it) and the text of each that says it is the plain one, read
    for the SDH it may be; and :func:`audio_role_edits`. Each correction is
    said in one line."""
    texts = _subtitle_texts(movie, [track for track in tracks
                                    if needs_reading(track)])
    for track in tracks:
        if track.id in texts and not track.cues:
            track.frames = str(len(texts[track.id]))
    measurable = [track for track in tracks if track.is_subtitle
                  and track.subtitle_role != "commentary"]
    if len(measurable) > 1 and any(not track.cues for track in measurable):
        _count_subtitle_packets(movie, measurable)
    edits = subtitle_role_edits(tracks, texts)
    for track in tracks:
        if track.id in edits:
            said, measured = edits[track.id]
            log('  subtitle track %s "%s" (%s, %s lines): the file says %s, '
                "measured %s" % (track.id,
                                 "" if track.name == "null" else track.name,
                                 track.language, track.cues or "?", said,
                                 measured))
    audio = audio_role_edits(tracks)
    for track in tracks:
        if track.id in audio:
            said, measured = audio[track.id]
            log('  audio track %s "%s" (%s): the file says %s, the model reads '
                "%s" % (track.id, "" if track.name == "null" else track.name,
                        track.language, said, measured))
    edits.update(audio)
    return edits


def _count_subtitle_packets(movie: str, tracks: list) -> None:
    """``Track.frames`` filled in by ffprobe's packet count for each of
    ``tracks`` the file has no statistics tags for - a read through the whole
    film, on the disk's turn. A track ffprobe does not count stays unknown."""
    import json
    unknown = {track.id: track for track in tracks if not track.cues}
    with diskturn.turn(movie):
        text = _probe(["ffprobe", "-v", "error", "-select_streams", "s",
                       "-count_packets", "-show_entries",
                       "stream=index,nb_read_packets", "-of", "json", movie])
    try:
        streams = json.loads(text or "{}").get("streams") or []
    except (ValueError, AttributeError):
        return
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        track = unknown.get(str(stream.get("index")))
        packets = str(stream.get("nb_read_packets") or "")
        if track is not None and packets.isdigit():
            track.frames = packets


def _subtitle_texts(movie: str, tracks: list) -> dict:
    """The cues' text of each of the film's SubRip subtitles in ``tracks``,
    {track id: [text]}, taken out in one mkvextract pass on the disk's turn;
    a track that did not come out, or a film that could not be read, has
    none."""
    readable = [track.id for track in tracks
                if enums.shell_lower(track.codec) == "s_text/utf8"]
    if not readable:
        return {}
    scratch = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    try:
        paths = {number: os.path.join(scratch, "track%s.srt" % number)
                 for number in readable}
        with diskturn.turn(movie):
            toolcapture.watched(
                ["mkvextract", os.path.abspath(movie), "tracks",
                 *["%s:%s" % pair for pair in paths.items()]],
                announce=False, skipped="its subtitles were not read for SDH",
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                on_missing=127)
        return {number: subtitletracks.cue_texts(path)
                for number, path in paths.items() if os.path.isfile(path)}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


class OcrJob(NamedTuple):
    """A picture subtitle to read into text, and the sidecar it is written
    to: its language is ``row``, one of :func:`languages.recognised`."""

    track: trackmodel.Track
    row: languages.Language
    srt: str


# The roles a picture subtitle is read into a sidecar for, the plain one first.
# A commentary's picture subtitle is left a picture.
OCR_ROLES = ("full", "sdh", "forced")


def image_subtitles_to_read(base: str, tracks: list, wanted) -> list:
    """The film's picture subtitles worth reading into text, as
    :class:`OcrJob`: per wanted language, one for each role of
    :data:`OCR_ROLES` the film has no text subtitle of and no sidecar for -
    the longest picture subtitle of that role. The plain sidecar falls back to
    the SDH one where there is no plain picture subtitle and no SDH text, and
    that track is then not read a second time for the SDH sidecar."""
    roles = subtitle_roles(tracks)
    jobs = []
    for row in wanted:
        mine = [track for track in tracks if track.is_subtitle
                and languages.same_language_tag(track.language, row.code2)]
        have = {roles[track.id] for track in mine
                if track.subtitle_form == "text" and track.action != "drop"}
        have.update(role for role in OCR_ROLES if _size_of(
            subtitletracks.sidecar_name(base, row.code2, role)))
        pictures = sorted(
            (track for track in mine if track.subtitle_form == "image"
             and subtitleocr.readable(track.codec)),
            key=lambda track: -track.cues)

        def longest(role, _pictures=pictures):
            return next((track for track in _pictures
                         if roles[track.id] == role), None)

        read: set = set()
        for role in OCR_ROLES:
            if role in have:
                continue
            source = longest(role)
            if source is None and role == "full" and "sdh" not in have:
                source = longest("sdh")
            if source is None or source.id in read:
                continue
            read.add(source.id)
            jobs.append(OcrJob(source, row, subtitletracks.sidecar_name(
                base, row.code2, role)))
    return jobs


def gather_downloaded_subtitles(base: str, tracks: list, say=None) -> list:
    """The ``<movie>.<xx>.srt`` sidecars to mux into the improved copy, and
    the ``.forced.srt`` and ``.sdh.srt`` ones beside them, as (srt, language,
    role) in the table's order.

    What is still beside the film has passed the alignment test - one out of
    step is thrown out rather than kept - or was read off the film's own
    picture subtitle, so every sidecar there is one worth carrying. A plain
    one's role is "full", or "sdh" where its text reads as SDH
    (:func:`subtitletracks.is_sdh_text`): the remux flags it so, and the name
    stays ``<xx>.srt``, which is what tells the download the language is
    there. One whose language and role the film already carries as a text
    subtitle is left out, the two would only be the same subtitle twice; a
    picture subtitle, or a text one of another role, is a different thing,
    and the sidecar goes in beside it. The sidecar itself stays where it is.

    A subtitle downloaded as ASS is two sidecars, the ``.ass`` and the plain
    ``.srt`` made from it (:func:`speakersubtitles.ass_path`): both are
    muxed, the ASS first, the way a transcript with its speakers is.
    """
    say = say or log
    found = []
    for row in languages.recognised():
        for named in OCR_ROLES:
            srt = subtitletracks.sidecar_name(base, row.code2, named)
            if os.path.islink(srt) or not os.path.isfile(srt) \
                    or not _size_of(srt):
                continue
            role = named if named != "full" else subtitletracks.refine_role(
                "full", texts=subtitletracks.cue_texts(srt),
                language=row.code2)
            if role not in OCR_ROLES:
                role = "full"
            if any(_is_text_subtitle_of(track, row.code2, role)
                   for track in tracks):
                say("  %s%s subtitle already a text track in the file, not "
                    "muxing the sidecar: %s"
                    % (row.sub_word, "" if role == "full" else " " + role,
                       os.path.basename(srt)))
                continue
            if named == "full" and role == "sdh":
                say("  %s sidecar reads as SDH, muxed flagged as such: %s"
                    % (row.sub_word, os.path.basename(srt)))
            else:
                say("  Muxing the %s%s subtitle sidecar: %s"
                    % (row.sub_word, "" if role == "full" else " " + role,
                       os.path.basename(srt)))
            ass = speakersubtitles.ass_path(srt)
            if not os.path.islink(ass) and os.path.isfile(ass) \
                    and _size_of(ass):
                say("  Muxing its ASS copy beside it: %s"
                    % os.path.basename(ass))
                found.append((ass, row.code2, role))
            found.append((srt, row.code2, role))
    return found


def _is_text_subtitle_of(track, language: str, role: str) -> bool:
    """Whether a track is a text subtitle of this language and role, which a
    sidecar of the same would duplicate. A subtitle the improvement drops does
    not count."""
    return (track.is_subtitle and track.action != "drop"
            and track.subtitle_form == "text"
            and languages.same_language_tag(track.language, language)
            and track.subtitle_role == role)


def apply_surround_ladder(tracks: list) -> list:
    """The surround ladder, per language: one winner - the best available tier -
    and every other ladder track of that language dropped.

    Candidates are the lossy compatibility tracks that survived the decisions
    before this. Opus tracks are not on the ladder, and neither are commentary
    tracks: a commentary is bonus material rather than a second soundtrack. Ties
    keep the first track, except that a default track beats a non-default one.
    """
    best: dict[str, int] = {}
    winner: dict[str, int] = {}
    winner_default: dict[str, bool] = {}
    scores: dict[int, int] = {}
    for position, track in enumerate(tracks):
        if not (track.is_audio and track.action == "keep"):
            continue
        if not track.codec.upper().startswith(("A_EAC3", "A_AC3")):
            continue
        if track.is_commentary:
            continue
        score = objectaudio.audio_ladder_score(track.codec, track.channels,
                                               track.objects, track.ex)
        if not score:
            continue
        scores[position] = int(score)
        language = enums.shell_lower(track.language) or "und"
        is_default = track.default == "true"
        if (language not in best or int(score) > best[language]
                or (int(score) == best[language] and is_default
                    and not winner_default[language])):
            best[language] = int(score)
            winner[language] = position
            winner_default[language] = is_default

    dropped = []
    for position, points in scores.items():
        track = tracks[position]
        language = enums.shell_lower(track.language) or "und"
        if points < best[language] or winner[language] != position:
            track.action = "drop"
            dropped.append((position, winner[language]))
    return dropped


def drop_audio_descriptions(tracks: list) -> list:
    """Each audio description still kept dropped where its language has a
    soundtrack kept beside it; the positions of those dropped.

    One that is all the file has in a language it keeps stays: it still
    carries the film's mix, under the narration. One whose tags name no
    language goes beside any soundtrack, and a soundtrack whose tags name none
    stands for every language.
    """
    def language(track) -> str:
        return languages.track_language(track.language, track.language_ietf)

    def kept(track) -> bool:
        return track.is_audio and track.action != "drop"

    spoken = {language(track) for track in tracks
              if kept(track) and not track.is_commentary
              and not track.is_audio_description}
    dropped = []
    for position, track in enumerate(tracks):
        if not (kept(track) and track.is_audio_description):
            continue
        if spoken and ("" in spoken or not language(track)
                       or language(track) in spoken):
            track.action = "drop"
            dropped.append(position)
    return dropped


def decide_actions(tracks: list, movie: str, ram_root: str,
                   original: str = "", spoken: tuple = (),
                   keep_parts: frozenset = frozenset(),
                   kept: tuple = ("en",)) -> bool:
    """keep, drop or swap, per track; True when anything changed.

    The ``-k`` parts the run was told to keep, of which this decides two:
    with ``audio`` a lossless track is not swapped for its conversion, and
    with ``tracks`` no audio or subtitle track is dropped. With both - the
    bare -k - every track is kept as it is: nothing is dropped and no
    converted lossless audio is swapped in.

    The languages kept are ``kept`` - the ``keepLanguages`` setting, read
    once at the run's start - and the film's own, as
    :func:`trackmodel.choose_languages` settles it from ``original`` and
    ``spoken``, the ISO 639-1 codes TMDb gives for the language the film was made in and
    the ones spoken in it.

    A track "was converted to the target" is decided by the presence of its
    converted file in the RAM scratch (:func:`lossless_path`) rather than by
    re-deriving losslessness, which is what makes every exception fall out
    for free: a 3/4-channel source whose layout the probe cannot read for
    opus, a bed above flac's eight channels, a FLAC mono on the opus target
    and a track the target is already in all simply have no converted file,
    so they stay as they are.
    """
    keep_audio = "audio" in keep_parts
    keep_tracks = "tracks" in keep_parts
    if keep_audio and keep_tracks:
        for track in tracks:
            track.action = "keep"
        return False

    primary = ""
    for track in tracks:
        if track.is_audio:
            primary = enums.shell_lower(track.language)
            break
    choice = trackmodel.choose_languages(tracks, original, spoken)

    changed = False
    for track in tracks:
        if track.is_audio:
            # Excessive language: neither the film's own nor a kept one.
            # Commentary tracks are exempt - a commentary is bonus material
            # rather than a second soundtrack, its language is often the only one
            # it comes in, and its transcript is being kept either way.
            if (not keep_tracks and not trackmodel._language_kept(
                    track, primary, choice, kept)
                    and not track.is_commentary):
                track.action = "drop"
            elif keep_audio:
                track.action = "keep"
            else:
                converted = lossless_path(ram_root, movie, track.id)
                if os.path.isfile(converted):
                    track.action = "swap"
                    track.lossless = converted
                else:
                    track.action = "keep"
        elif track.is_subtitle:
            if (not keep_tracks and trackmodel.is_image_sub_codec(track.codec)
                    and not trackmodel._language_kept(track, primary, choice,
                                                      kept)):
                track.action = "drop"
        if track.action != "keep":
            changed = True
    return changed


def _duration_of(path: str) -> int:
    path = standin.source_of(path)
    text = _probe(["ffprobe", "-v", "quiet", "-show_entries",
                   "format=duration", "-of", "default=nk=1:nw=1", path])
    from medialib.lib import formatting
    return int(round(formatting.awk_number(text.strip() or 0)))


def _running_time_of(path: str) -> int:
    """:func:`_duration_of` for a film held against a catalogue's runtime: the
    default cut's length, for a file that holds several."""
    path = standin.source_of(path)
    return int(round(editionchapters.running_time(path, _duration_of(path))))


# --- the small commands -------------------------------------------------------

def _run(argv: list) -> int:
    # The callers say a failure in a warning of their own; what the tool
    # said is kept in the error log beside it.
    done = toolcapture.watched(argv, announce=False, on_missing=127,
                               skipped="the film was left as it was",
                               stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL)
    return done.returncode


def _run_capture(argv: list) -> str:
    """The tool's own output, when it failed for real. mkvpropedit exits 1 on
    non-fatal warnings while still writing the tags, so only 2 and above is a
    failure worth a word."""
    try:
        done = toolcapture.watched(argv, announce=False,
                                   skipped="the film was left as it was",
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
    except OSError:
        return "mkvpropedit not found"
    if done.returncode >= 2:
        return done.stdout.decode("utf-8", "surrogateescape").strip()
    return ""


# The one place this module asks a probe, so a test can answer in its stead.
_probe = toolcapture.stdout_of


def _size_of(path: str) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _rename_quiet(source: str, target: str) -> None:
    """:func:`safety.replace_file`, a failure said and the run going on."""
    if not os.path.lexists(source):
        return
    failure = safety.replace_file(source, target)
    if failure:
        runlog.warn("%s could not be moved to %s: %s"
                    % (source, target, failure))


def _names_in(directory: str) -> list:
    try:
        return os.listdir(directory)
    except OSError:
        return []


def _prune_held_out(parent: str, dirs: list) -> None:
    """An os.walk's next folders, less the ones the run holds out (the shows
    ingest-series is for, see :func:`treewalk.holding_out`) and what is kept
    there of a half-encoded film."""
    dirs[:] = [name for name in dirs
               if not encoderesume.is_folder(name)
               and not treewalk.is_held_out(os.path.join(parent, name))]


def _folders_below(root: str, min_depth: int = 1) -> list:
    found = []
    for parent, dirs, _names in os.walk(root):
        _prune_held_out(parent, dirs)
        dirs.sort()
        for name in dirs:
            path = os.path.join(parent, name)
            depth = len(os.path.relpath(path, root).split(os.sep))
            if depth >= min_depth:
                found.append(path)
    return found


def _files_below(root: str, matches=None, min_depth: int = 1) -> list:
    found = []
    for parent, dirs, names in os.walk(root):
        _prune_held_out(parent, dirs)
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(parent, name)
            depth = len(os.path.relpath(path, root).split(os.sep))
            if depth < min_depth:
                continue
            if matches is None or matches(name):
                found.append(path)
    return found


def _movies_one_level_down(root: str) -> list:
    """The films in the folders directly below the library root: their
    videos, Matroska or not yet."""
    found = []
    for name in sorted(_names_in(root)):
        folder = os.path.join(root, name)
        if not os.path.isdir(folder) or treewalk.is_held_out(folder):
            continue
        for entry in sorted(_names_in(folder)):
            path = os.path.join(folder, entry)
            if plexnames.is_video_name(entry) and os.path.isfile(path):
                found.append(path)
    return found


if __name__ == "__main__":
    from medialib.cli import ingest_movies_run
    raise SystemExit(ingest_movies_run.main(
        sys.argv[1:],
        commands.program_name(ingest_movies_run.__name__),
        commands.script_dir()))
