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

import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple

from medialib import commands
from medialib.lib import (
    aibonuscategory,
    audiotracks,
    bitrates,
    cleannamesindividually,
    clioptions,
    commentarytranscription,
    diskturn,
    durationcheck,
    dvdcompare,
    enums,
    filmrecord,
    languages,
    llmroster,
    objectaudio,
    pendingedits,
    plexnames,
    ramscratch,
    runlog,
    safety,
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
                  plex and backups, comma-separated. Cannot be combined with
                  -r, -k or -o.
A |  | let language models help (docs/models.md): in a full ingest
                  also chapter the extras that have no chapters, and in any
                  run let the identification, track, commentary, subtitle
                  and extras steps ask a model. Without -A none is asked,
                  and -O extras-chapters is refused.
P | <text> | with -A or -O extras-chapters: more instructions for the
                  model, added to every request.
w |  | with -O tagging, subtitles, names or backups: carry out what
                  their dry run only prints. On its own it is refused.
i | <file> | with -O tagging: the unmatched list, filled in with ids, read
                  back. A dry run unless -w is given."""

OPT_VARS = ("f:fragmentsOverride "
            "r:convertRemuxes P:chapterInstructions "
            "w:writeTags i:idList k:keepParts o:omitPhases "
            "O:onlyPhases")
OPT_COLUMN = 18
OPT_LONG = ("f:fragments "
            "r:convert-remuxes P:prompt w:write "
            "i:ids k:keep o:omit O:only")

# The single-phase sweeps -O names, in the order the page lists them. The
# words are -o's where -o has the same phase.
ONLY_PHASES = ("layout", "roles", "ocr", "tagging", "subtitles", "commentary",
               "names", "chapters", "extras-chapters", "plex", "backups")

# Of those, the ones whose dry run -w carries out.
ONLY_WRITES = ("tagging", "subtitles", "names", "backups")

# The phases a full ingest can be told to omit with -o, in the order the page
# lists them: the page and the parser's arm must name the same ones.
OMIT_PHASES = ("junk", "subtitles", "ocr", "roles", "commentary",
               "chapters", "plex", "tagging")

USAGE_TAIL = """

    Phases
    ------
    A full ingest runs all but backups (and extras-chapters without -A), one
    level below each folder given, and remuxes each film once into an
    improved copy, keeping the original as "<name> - old.mkv". A film that
    is not Matroska is written into it by that same remux. -O runs them
    one at a time over the whole tree.
    junk             deletes release junk (movieJunkExtensions) and samples
    layout           remuxes into Matroska, gives each film a folder, sorts the
                     extras and cleans the names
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
# order - the first matching row wins.
# https://support.plex.tv/articles/local-files-for-trailers-and-extras/
BONUS_CATEGORIES = (
    ("Behind The Scenes", ("behind the scene", "behind-the-scene", "making of",
                           "making-of", "inside", "revealed", "filming",
                           "backstage")),
    ("Deleted Scenes", ("deleted scene", "delete scene", "extended scene",
                        "alternate")),
    ("Interviews", ("interview", "conversation", "talk", "chat", "discuss",
                    "q&a", "press conference", "panel")),
    ("Shorts", ("short",)),
    ("Trailers", ("trailer", "teaser", "preview", "spot", "promo")),
    ("Scenes", ("test", "blooper", "outtake", "gag", "reel")),
    ("Other", ("review",)),
)

# Longer words that contain a short bonus keyword as a false substring.
# Blanked out before checking that keyword so run-together names like "TVSpot"
# and "Screentest" still match while "Spotlight", "Contest" or "Chateau" do not.
_BONUS_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "talk": ("stalk",),
    "chat": ("chateau",),
    "spot": ("spotlight", "hotspot", "despot", "spotting", "spotted",
             "spotless"),
    "promo": ("promotional",),
    "test": ("contest", "protest", "detest", "attest", "latest", "greatest",
             "hottest", "fastest", "brightest", "darkest", "sweetest",
             "smartest", "shortest", "fittest", "slightest", "tightest",
             "neatest", "politest", "testament", "testimon", "testif",
             "intestin"),
    "gag": ("engag", "luggage", "baggage", "mortgage"),
    "reel": ("freelanc",),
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

# The junk a release ships with, deleted before anything else runs - the
# default the movieJunkExtensions setting takes. Matched case-insensitively:
# a release folder is as likely to ship Film.NFO as Film.nfo, and a film's
# .DOC is junk whatever case it wears.
JUNK_EXTENSIONS = ("txt", "nfo", "exe", "doc", "sfv")
SAMPLE_NAMES = ("sample.mkv", "Sample.mkv", "SAMPLE.mkv")

# The field separator the track reads join on, which cannot appear in a track
# name.
UNIT = "\x1f"

_YEAR = re.compile(r"[1-2][0-9][0-9][0-9]")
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


def rename(name: str, fragments_file: str = "") -> str:
    """``rename``: the naming rules, for folders, movies and commentary tracks.

    The generic first pass is the shared cleaner; everything after it is this
    script's own - dots and underscores to spaces, an empty bracket pair dropped,
    whitespace collapsed, and a trailing year put in parentheses.
    """
    # Separate any directory part so the cleaner only sees the actual name, then
    # recombine, so the movie-specific rules below act on a full path.
    directory, _slash, base = name.rpartition("/")
    directory = directory + "/" if _slash else ""
    # The Plex tags are held back from every rule below: they are a convention
    # rather than a release's noise, and cleaning one changes what it means.
    base, tags = plexnames.split_tags(base)

    prefix, cleaned = cleannamesindividually.clean_names_individually(
        base, fragments_file or None)
    name = directory + (prefix + " " + cleaned if prefix else cleaned)

    if name[:2] == "./":
        name = "./" + name[2:].replace(".", " ")
    else:
        name = name.replace(".", " ")
    name = name.replace("_", " ")

    # Drop an empty trailing bracket pair, in either spelling: a film whose year
    # was removed by an earlier pass is otherwise left with a bare "()" hanging
    # off it. Each spelling is compared against a slice of its OWN length, since
    # one shared four-character slice can never equal the shorter of the two.
    # The removal leaves the separating space for the trim below.
    if name[-4:] == " ( )":
        name = name[:-3]
    elif name[-3:] == " ()":
        name = name[:-2]

    # Collapse whitespace runs and trim, which is what word-splitting on the
    # default IFS does.
    name = " ".join(name.split())

    trailing = name[-4:]
    if _YEAR.search(trailing):
        name = name[:-4] + "(" + trailing + ")"
    return name + " " + tags if tags else name


def is_image_sub_codec(codec: str) -> bool:
    """``isImageSubCodec``: PGS (Blu-ray), VobSub (DVD) or DVBSub
    (broadcast)."""
    return subtitletracks.subtitle_form(codec) == "image"


def is_lossless_track_codec(codec: str) -> bool:
    """``isLosslessTrackCodec``: is this Matroska codec_id one of the lossless
    ones transcoded to the run's target?

    Matched as a SUBSTRING, because mkvmerge wraps the codec in a prefix and
    sometimes a suffix - "A_TRUEHD", "A_PCM/INT/LIT" - so the enum lists the
    codec itself and this decides how it is found in the id.
    """
    folded = enums.shell_lower(codec)
    return any(candidate in folded
               for candidate in enums.LOSSLESS_TRACK_CODECS)


def audio_stream_index(track: int, types: list) -> int:
    """``audioStreamIndex``: an mkvmerge track number as the 0-based audio-stream
    index ffmpeg's ``-map 0:a:N`` expects.

    mkvmerge uses a single index running across every track while ffmpeg numbers
    each type separately, so the audio index of a track is the number of audio
    tracks before it - however the types are interleaved.
    """
    return sum(1 for position in range(1, track)
               if "audio" in (types[position - 1] if position - 1 < len(types)
                              else ""))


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
    folded = enums.shell_lower(name)
    for subfolder, keywords in BONUS_CATEGORIES:
        if any(_keyword_matches(keyword, folded) for keyword in keywords):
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
        return cleaned[:match.start()].strip(), match.group(1)
    return cleaned, ""


def kept_languages() -> tuple:
    """The languages the improved copy keeps beside a film's own, read from the
    ``keepLanguages`` setting once, as :func:`language_allowed` takes them.

    A comma list of ISO 639-1 codes - one ISO does not know is refused, naming
    it, because a language this collection does not recognise would otherwise
    be dropped with no one to have been told.
    """
    return tuple(row.code2 for row in languages.setting_languages("keepLanguages"))


def lossless_audio_target() -> str:
    """The codec the improved copy converts the lossless audio to, read from
    the ``losslessAudioTarget`` setting.

    ``opus`` - the default, at the per-channel target bitrate - or ``flac``,
    which takes the channels as they are, up to eight of them. A value the
    run does not know is refused at the run's start, like a bad option.
    """
    target = enums.shell_lower(
        os.environ.get("losslessAudioTarget", "opus").strip())
    if target not in ("opus", "flac"):
        raise clioptions.UsageError(
            'The losslessAudioTarget setting names "%s". The lossless audio '
            "is converted to opus or flac." % target)
    return target


def language_allowed(language: str, primary: str,
                     kept: tuple = ("en",)) -> bool:
    """Is this track's language one the improved copy keeps?

    The first audio track's language and the languages in ``kept`` - the
    ``keepLanguages`` setting, English by default - plus the ones there is
    nothing to judge - empty, "null", undetermined - and no-linguistic-content
    (zxx), which is an isolated score or effects rather than a second
    soundtrack.

    A kept language is matched through ``languages.speaks``, so every spelling
    of it is kept: ``ger`` and ``deu`` as well as ``de``.
    """
    folded = enums.shell_lower(language)
    if folded in ("", "null", "und", "zxx"):
        return True
    if primary and folded == primary:
        return True
    return any(languages.speaks(folded, "", code) for code in kept)


def original_on_disc(tracks: list, original: str) -> bool:
    """Does the file carry the film in its original language - a soundtrack,
    not only a commentary, spoken in what the catalogue says it was made in?

    Only then is that the language to keep: a release that comes dubbed and
    nothing else still keeps the dub it has rather than the kept languages
    alone.
    """
    return bool(original) and any(
        track.is_audio and not track.is_commentary
        and languages.speaks(track.language, track.language_ietf, original)
        for track in tracks)


def is_original_version(track, original: str, language: str = "",
                        role: str = "") -> bool:
    """Is the track the film in its original language - the one Matroska's
    original flag marks?

    A soundtrack spoken in ``original``, or a full subtitle in it: never a
    commentary, an audio description, a score, or a forced or SDH subtitle,
    and never a dub, which is in another language by being one. Nothing is
    when ``original`` is "" - the film's own language unknown.

    ``language`` is the tag the track is about to be given, when that is not
    the one it carries, and ``role`` a subtitle's measured role, when that is
    not the one its flags and name say.
    """
    if not original:
        return False
    if language:
        if not languages.speaks(language, "", original):
            return False
    elif not languages.speaks(track.language, track.language_ietf, original):
        return False
    if track.is_audio:
        return track.audio_role == "main"
    if track.is_subtitle:
        return (role or track.subtitle_role) == "full"
    return False


class LanguageChoice(NamedTuple):
    """The film's own language the improved copy keeps beside the kept ones.

    ``original`` is the film's original language when the file has a
    soundtrack in it, and "" when the first audio track's language decides.
    ``first`` is that
    first audio track's language, and ``keep_first`` whether it is kept beside
    the original: when TMDb lists it as spoken in the film, or lists nothing.
    An original language TMDb has wrong - an English one for a film shot in
    Japanese - is then not the only one left, and a film made in several
    languages keeps the release mix of one of them.
    """

    original: str = ""
    first: str = ""
    keep_first: bool = True


def choose_languages(tracks: list, original: str = "",
                     spoken: tuple = ()) -> LanguageChoice:
    """The :class:`LanguageChoice` for a file's tracks, given what TMDb says
    the film is spoken in."""
    first_track = next((track for track in tracks if track.is_audio), None)
    if first_track is None:
        return LanguageChoice()
    first = languages.track_language(first_track.language,
                                     first_track.language_ietf)
    if not original_on_disc(tracks, original):
        return LanguageChoice("", first, True)
    keep_first = not spoken or any(
        languages.speaks(first_track.language, first_track.language_ietf, code)
        for code in spoken)
    return LanguageChoice(original, first, keep_first)


def _language_kept(track, primary: str, choice: LanguageChoice,
                   kept: tuple = ("en",)) -> bool:
    """:func:`language_allowed`, with the film's original language - and the
    first audio track's when in doubt - in place of the first audio track's
    alone when there is a catalogue to go by."""
    if not choice.original:
        return language_allowed(track.language, primary, kept)
    if language_allowed(track.language, "", kept):
        return True
    if languages.speaks(track.language, track.language_ietf, choice.original):
        return True
    return (choice.keep_first and bool(choice.first)
            and languages.track_language(track.language, track.language_ietf)
            == choice.first)


def language_drop_reason(primary: str, choice: LanguageChoice,
                         kept: tuple = ("en",)) -> str:
    """Why a track's language is not one the improved copy keeps, as the
    language rule states it - the film's own language when the catalogue
    gives one, the first audio track's when the rule keeps it, and the kept
    languages, which are always among the figures - for the line that says a
    drop was taken on them, or a commentary kept despite the rule.

    ``primary`` is the first audio track's language as stored, the figure the
    rule matches on when the catalogue gives no original of its own."""
    kept_said = "a kept one (%s)" % ", ".join(kept)
    if not choice.original:
        if not primary:
            return "its language is not " + kept_said
        return ("its language is not the first audio track's (%s) or %s"
                % (primary, kept_said))
    reason = "its language is not the film's own (%s, per TMDb)" \
        % choice.original
    if choice.keep_first and choice.first:
        reason += ", the first audio track's (%s)" % choice.first
    return reason + " or " + kept_said


def language_keep_reason(track, primary: str, choice: LanguageChoice,
                         kept: tuple = ("en",)) -> str:
    """Why the language rule keeps a track, the converse of
    :func:`language_drop_reason` on the same figures - for the line that says
    a keep was taken on them.

    The figure is the most specific the rule gives: the film's own language
    when the catalogue says it, the first audio track's when the rule keeps
    it, the kept language it matches, and no figure at all for a language
    there is nothing to judge - an isolated score or effects, or no language
    in the tags."""
    if choice.original and languages.speaks(
            track.language, track.language_ietf, choice.original):
        return "the film's own language (%s, per TMDb)" % choice.original
    if choice.original and choice.keep_first and choice.first \
            and languages.track_language(track.language,
                                         track.language_ietf) \
                == choice.first:
        return "the first audio track's language (%s)" % choice.first
    folded = enums.shell_lower(track.language)
    if not choice.original and primary and folded == primary:
        return "the first audio track's language (%s)" % primary
    code = next((code for code in kept
                 if languages.speaks(folded, "", code)), "")
    if code:
        return "a kept language (%s)" % code
    return "no language to judge"


# --- reading a file's tracks --------------------------------------------------

class Track:
    """One track of a Matroska file, as mkvmerge reports it."""

    FIELDS = ("id", "type", "codec", "channels", "language", "language_ietf",
              "name", "commentary", "default", "forced", "dimensions",
              "visual_impaired", "hearing_impaired", "frames")

    # FIELDS is what __init__ sets; these declare what it sets them TO. Every
    # one is text, and an absent field is the empty string rather than a
    # missing attribute.
    id: str
    type: str
    codec: str
    channels: str
    language: str
    # The BCP 47 tag beside it ("ja", "de-CH"), which names every language in
    # two letters where the legacy tag has three in two spellings.
    language_ietf: str
    name: str
    commentary: str
    default: str
    forced: str
    # A video track's "<width>x<height>", which is what says whether the file
    # came off a DVD, a Blu-ray or a 4K disc.
    dimensions: str
    # An audio description's flag, which says the track is not a commentary
    # however much more of it is speech than the film.
    visual_impaired: str
    # A subtitle's SDH flag: the captions for the deaf, which a plain subtitle
    # of the same language is something else than.
    hearing_impaired: str
    # How many packets the track holds, from mkvmerge's statistics tags: ""
    # where the file was written without them.
    frames: str

    def __init__(self, **fields) -> None:
        for field in self.FIELDS:
            setattr(self, field, fields.get(field, ""))
        self.objects = ""
        self.ex = ""
        self.action = "keep"
        self.lossless = ""

    @property
    def is_audio(self) -> bool:
        return "audio" in self.type

    @property
    def is_video(self) -> bool:
        return "video" in self.type

    @property
    def is_subtitle(self) -> bool:
        return "subtitle" in self.type

    @property
    def is_commentary(self) -> bool:
        return (self.commentary == "true"
                or languages.is_commentary_name(self.name))

    @property
    def subtitle_form(self) -> str:
        """A subtitle's form, "text" or "image": see
        :func:`subtitletracks.subtitle_form`."""
        return subtitletracks.subtitle_form(self.codec)

    @property
    def subtitle_role(self) -> str:
        """A subtitle's role, from its flags and its name: see
        :func:`subtitletracks.subtitle_role`."""
        return subtitletracks.subtitle_role(
            self.name if self.name != "null" else "",
            forced=self.forced == "true",
            hearing_impaired=self.hearing_impaired == "true",
            commentary=self.commentary == "true")

    @property
    def cues(self) -> int:
        """About how many lines a subtitle holds, 0 unknown: see
        :data:`enums.IMAGE_PACKETS_PER_CUE`. A text subtitle's packets are its
        lines."""
        try:
            packets = int(self.frames)
        except ValueError:
            return 0
        return packets // enums.IMAGE_PACKETS_PER_CUE.get(
            enums.shell_lower(self.codec), 1)

    @property
    def audio_role(self) -> str:
        """An audio track's role, from its flags and its name: see
        :func:`audiotracks.audio_role`."""
        return audiotracks.audio_role(
            self.name if self.name != "null" else "",
            commentary=self.commentary == "true",
            visual_impaired=self.visual_impaired == "true")

    @property
    def is_audio_description(self) -> bool:
        """A narration of the picture for the blind over the film's own mix:
        flagged for the visually impaired, or named as one."""
        return self.audio_role == "description"


# mkvmerge's name for a codec, as the Matroska codec id it writes it under:
# what a file that is not Matroska yet reports in place of the id. Matched on
# the start of the name, the longest first, so "E-AC-3" is not taken for
# "AC-3" and "TrueHD Atmos" is still TrueHD.
CODEC_IDS = {
    "AVC/H.264": "V_MPEG4/ISO/AVC",
    "HEVC/H.265": "V_MPEGH/ISO/HEVC",
    "AV1": "V_AV1",
    "VP8": "V_VP8",
    "VP9": "V_VP9",
    "MPEG-1/2": "V_MPEG2",
    "MPEG-4p2": "V_MPEG4/ISO/ASP",
    "AAC": "A_AAC",
    "AC-3": "A_AC3",
    "E-AC-3": "A_EAC3",
    "DTS": "A_DTS",
    "TrueHD": "A_TRUEHD",
    "MLP": "A_MLP",
    "FLAC": "A_FLAC",
    "ALAC": "A_ALAC",
    "PCM": "A_PCM/INT/LIT",
    "MP3": "A_MPEG/L3",
    "MP2": "A_MPEG/L2",
    "Opus": "A_OPUS",
    "Vorbis": "A_VORBIS",
    "SubRip/SRT": "S_TEXT/UTF8",
    "Timed Text": "S_TEXT/UTF8",
    "WebVTT": "S_TEXT/WEBVTT",
    "SubStationAlpha": "S_TEXT/ASS",
    "VobSub": "S_VOBSUB",
    "HDMV PGS": "S_HDMV/PGS",
}


def codec_id_for(name: str) -> str:
    """The Matroska codec id mkvmerge writes a codec it names ``name`` under,
    or ``name`` itself where it is none it is known to."""
    for known in sorted(CODEC_IDS, key=len, reverse=True):
        if name.startswith(known):
            return CODEC_IDS[known]
    return name or "null"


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
            properties.setdefault("codec_id",
                                  codec_id_for(_as_text(entry.get("codec"))))
            properties.setdefault("default_track", True)
            properties.setdefault("forced_track", False)
        tracks.append(Track(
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

def cleanup(root: str) -> None:
    """The junk a release ships with, and the folders left empty by removing
    it."""
    junk = tuple(enums.shell_lower(part) for part in os.environ.get(
        "movieJunkExtensions", " ".join(JUNK_EXTENSIONS)).split())
    for parent, dirs, names in os.walk(root):
        _prune_held_out(parent, dirs)
        for name in names:
            path = os.path.join(parent, name)
            extension = enums.lower_extension_of(name) if "." in name else ""
            if extension in junk or name in SAMPLE_NAMES:
                _remove(path)
                continue
            # The sample clips are not always NAMED sample: a video this small
            # holds seconds of it, so it is one of those rather than a movie,
            # whatever it is called.
            if plexnames.is_video_name(name) \
                    and _size_of(path) < MIN_MOVIE_BYTES:
                _remove(path)

    for parent, dirs, _names in os.walk(root):
        if UNWANTED_FOLDER in dirs:
            dirs.remove(UNWANTED_FOLDER)
            shutil.rmtree(os.path.join(parent, UNWANTED_FOLDER),
                          ignore_errors=True)

    _remove_empty_below(root)


def _remove_empty_below(root: str) -> None:
    """``find -mindepth 1 -type d -empty -delete``: never the folder we were
    pointed at, only empties inside it."""
    for parent, dirs, _names in os.walk(root, topdown=False):
        for name in dirs:
            path = os.path.join(parent, name)
            try:
                if not os.listdir(path):
                    os.rmdir(path)
            except OSError:
                continue


def movies_into_subfolders(root: str) -> None:
    """``moviesIntoSubfolders``: a movie that arrived as a loose file gets a
    folder of its own, which is the layout Plex wants.

    Named for the FILM and not for the file: a file says which cut it is and
    which of a split film's halves it is, and a folder holds every cut and both
    halves. So a "<film> (1999) Extended Edition.mkv" is given a "<film>
    (1999)" - it keeps its own words, where Plex reads the edition off - and
    the theatrical copy beside it is given that same folder rather than a
    second one naming the same film.

    Which is why the folder is only MADE when it is missing: two files of one
    film want one folder, and the second of them is joining a folder rather
    than failing to create it. A film already there under the name this one
    would take is left loose - that is a collision
    to look at, not one to resolve by overwriting.
    """
    for name in sorted(_names_in(root)):
        path = os.path.join(root, name)
        if not (os.path.isfile(path) and plexnames.is_video_name(name)):
            continue
        folder = os.path.join(root, plexnames.folder_for(
            plexnames.video_stem(name)))
        target = os.path.join(folder, name)
        if os.path.exists(target):
            continue
        try:
            os.makedirs(folder, exist_ok=True)
            os.rename(path, target)
        except OSError:
            continue


def rename_folders(root: str, fragments_file: str, skips) -> int:
    """``renameFolders``: each top-level folder renamed once, answering how many
    actually moved so the caller can repeat until the names stabilise."""
    renamed = 0
    for name in sorted(_names_in(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        new_name = rename(name, fragments_file)
        if new_name == name:
            continue
        target = os.path.join(root, new_name)
        if safety.would_hide(target):
            skips.record(path, target)
            continue
        if os.path.exists(target):
            skips.record(path, target)
            continue
        try:
            os.rename(path, target)
            renamed += 1
        except OSError:
            continue
    return renamed


def rename_movies(root: str, fragments_file: str, skips) -> int:
    """``renameMovies``: each movie renamed once, carrying its subtitles and
    its commentary transcripts along.

    A bare ".srt" belongs to the English track - the assumption the whole
    subtitle convention rests on.
    """
    renamed = 0
    for movie in _movies_one_level_down(root):
        directory = os.path.dirname(movie)
        base, extension = os.path.splitext(os.path.basename(movie))
        new_base = rename(base, fragments_file)
        new_movie = os.path.join(directory, new_base + extension)

        if new_movie != movie:
            if safety.would_hide(new_movie) or os.path.exists(new_movie):
                skips.record(movie, new_movie)
                new_movie = movie
            else:
                try:
                    os.rename(movie, new_movie)
                    renamed += 1
                except OSError:
                    new_movie = movie

        old_stem = os.path.join(directory, base)
        plain = old_stem + ".srt"
        if os.path.isfile(plain):
            english = old_stem + ".en.srt"
            if os.path.exists(english):
                skips.record(plain, english)
            else:
                _rename_quiet(plain, english)

        new_stem = os.path.splitext(new_movie)[0]
        for row in languages.recognised():
            source = "%s.%s.srt" % (old_stem, row.code2)
            target = "%s.%s.srt" % (new_stem, row.code2)
            if not os.path.isfile(source) or source == target:
                continue
            if os.path.exists(target):
                skips.record(source, target)
            else:
                _rename_quiet(source, target)
        # Everything else that goes by the film's stem goes with it - the
        # commentary transcripts above all ("<film> 2 <commentary>.en.srt"),
        # which the transcription would otherwise not know for this film's
        # and make again.
        if new_movie != movie:
            _follow_sidecars(directory, base, new_base, skips)
    return renamed


def conform_movie_names(root: str, skips) -> int:
    """``conformMovieNames``: a movie whose name never got the dot before its
    mkv is renamed to the spelling its folder spells it, so the name is a proper
    ``.mkv`` again and the transcription can read the film's stem off it.

    The folder is the anchor, and a file is only ever the folder's own film when
    it carries the folder's own id tag. It is conformed only when nothing is left
    of it once the folder's words, a year said a second time, and a stacking token
    are accounted for - which is to say only when the mangle can be undone without
    a guess. A name that says more than that (a word of its own, a year the folder
    does not carry) is left where it is, for the phase that reads the tracks to
    report as left untranscribed rather than renamed to a guess. A sidecar that
    goes by the film's old stem is moved along with the film.
    """
    conformed = 0
    for folder in _folders_below(root):
        if is_bonus_folder(folder):
            continue
        base, tag = plexnames.untagged_base(os.path.basename(folder))
        if not tag or not plexnames.year_of(base):
            continue
        for name in sorted(_names_in(folder)):
            if not (fnmatch.fnmatchcase(name, "*mkv")
                    or plexnames.is_video_name(name)):
                continue
            path = os.path.join(folder, name)
            if not os.path.isfile(path) or plexnames.is_kept_copy(name):
                continue
            if plexnames.is_video_name(name):
                stem, extension = os.path.splitext(name)
            else:
                stem, extension = name[:-3], ".mkv"
            target, _unfixable = plexnames.conform_to_folder(base, tag, stem)
            if not target or target + extension == name:
                continue
            if not safety.safe_rename(
                    path, os.path.join(folder, target + extension), skips):
                continue
            conformed += 1
            log("Conformed the movie's name to its folder's: ./"
                + os.path.relpath(os.path.join(folder, target + extension),
                                  root))
            _follow_sidecars(folder, stem, target, skips)
    return conformed


def _follow_sidecars(folder: str, old_stem: str, new_stem: str, skips) -> None:
    """A renamed film's sidecars, moved with it.

    A transcript and a subtitle are named by the film's stem, so every sibling
    that goes by the film's old stem is renamed to go by its new one, the tail
    unchanged. Movies are not sidecars and are left to the phases that rename
    them.
    """
    for entry in sorted(_names_in(folder)):
        if fnmatch.fnmatchcase(entry, "*mkv") or plexnames.is_video_name(entry):
            continue
        if not (entry.startswith(old_stem + " ")
                or entry.startswith(old_stem + ".")
                or entry.startswith(old_stem + "_")):
            continue
        path = os.path.join(folder, entry)
        if not os.path.isfile(path):
            continue
        safety.safe_rename(path,
                           os.path.join(folder, new_stem + entry[len(old_stem):]),
                           skips)


def extras_into_subfolders(root: str, skips, *, script_dir: str = "",
                           meter_file: str = "", models=None) -> None:
    """``extrasIntoSubfolders``: bonus material sorted into the folders Plex
    recognises.

    Only a sub-folder INSIDE a movie folder holds bonus material, and what tells
    one apart from a FILM called "Bonus" is its parent: an extras folder's parent
    is the movie folder and holds the film itself, while a movie folder's parent
    is a library or box-set folder and holds no film directly. That also keeps a
    box set working, which a fixed depth would not.

    Each file is classified first by :func:`bonus_category_for`. Only when no
    keyword matches is a light model asked, as an optional fallback, about a
    folder's unmatched extras together (:func:`aibonuscategory.classify_many`),
    using cached dvdcompare listings when already on disk under
    ``script_dir``.
    """
    root = root.rstrip("/")
    categories = tuple(name for name, _keywords in BONUS_CATEGORIES)
    dvd_dir = dvdcompare.directory(script_dir) if script_dir else ""
    resolved_models = models
    models_checked = models is not None
    for folder in _folders_below(root, min_depth=2):
        parent = os.path.dirname(folder)
        if not any(plexnames.is_video_name(name)
                   and os.path.isfile(os.path.join(parent, name))
                   for name in _names_in(parent)):
            continue

        folded = enums.shell_lower(folder)
        if folded.endswith(("extras", "specials", "bonus")):
            target = os.path.join(parent, "Featurettes")
            if folder != target:
                if os.path.exists(target):
                    skips.record(folder, target)
                    continue
                try:
                    os.rename(folder, target)
                except OSError:
                    continue
                folder = target

        if not folder.endswith("Featurettes"):
            continue

        # Nested folders are flattened into Featurettes first, so the
        # classification below sees one level of files.
        for nested in _files_below(folder, min_depth=2):
            destination = safety.unique_suffix_path(
                os.path.join(folder, os.path.basename(nested)))
            _rename_quiet(nested, destination)
        _remove_empty_below(folder)

        names = sorted(_names_in(folder))
        subfolders = {name: bonus_category_for(name) for name in names}
        unmatched = [name for name in names if not subfolders[name]]
        if unmatched and aibonuscategory.enabled():
            if not models_checked:
                resolved_models, why_none = llmroster.optional(
                    llmroster.BONUS_CATEGORY)
                models_checked = True
                if not resolved_models:
                    runlog.detail(
                        "  No model asked for unmatched extras: %s" % why_none)
            if resolved_models:
                # The film and its disc listing are the same for every
                # extra of the folder, so they are asked about together.
                film_title, film_year = _film_title_year(parent)
                disc_extras = (
                    dvdcompare.cached_extras(dvd_dir, film_title, film_year)
                    if dvd_dir and film_title and film_year else [])
                answered = aibonuscategory.classify_many(
                    unmatched,
                    film_title=film_title,
                    film_year=film_year,
                    disc_extras=disc_extras,
                    categories=categories,
                    models=resolved_models,
                    meter_file=meter_file,
                )
                subfolders.update(zip(unmatched, answered, strict=True))
        for name in names:
            subfolder = subfolders[name]
            if not subfolder:
                continue
            category_dir = os.path.join(parent, subfolder)
            os.makedirs(category_dir, exist_ok=True)
            destination = safety.unique_suffix_path(
                os.path.join(category_dir, name))
            _rename_quiet(os.path.join(folder, name), destination)


def mkv_mux(root: str, leave=()) -> None:
    """``mkvMux``: every non-Matroska video remuxed into one.

    What makes a video non-Matroska is its first bytes, not its extension, so a
    file already named ".mkv" is read too: an MP4 shipped under that name would
    otherwise skip this pass and fail every mkvtoolnix call after it.

    ``leave`` are the videos the improve remux is going to write into Matroska
    anyway, as part of the one copy it makes: muxing them here as well would
    write each of them out twice.
    """
    left = {os.path.normpath(path) for path in leave}
    for path in _files_below(root, matches=_could_need_mux):
        # A kept original is the film as it arrived, whatever it arrived as.
        if os.path.normpath(path) in left or plexnames.is_kept_copy(path):
            continue
        matroska = _is_matroska(path)
        if matroska:
            continue
        relative = os.path.relpath(path, root)
        if matroska is None:
            log("WARNING: could not be read at all, left as it is: ./"
                + relative)
            continue
        log("Muxing into Matroska: ./" + relative)

        # A remux writes the whole film out again, and a 4K release is tens of
        # gigabytes, which is more than a tmpfs can be asked for.
        size = _size_of(path)
        scratch, on_disk, status = ramscratch.ram_scratch_dir_for(
            str(size) if size else "", "mkvMux", os.path.dirname(path))
        if status != 0:
            log("WARNING: no scratch directory could be made, left as it is: "
                "./" + relative)
            continue
        ramscratch.add_exit_cleanup([scratch])
        if on_disk:
            log("  Too large for the RAM scratch, working on disk instead")

        try:
            target = os.path.join(scratch, "muxed.mkv")
            # The source keeps its own name until a Matroska actually exists,
            # so that a failed mux leaves no MP4 called ".mkv" behind, and is
            # removed only once the Matroska is in place under the new one.
            status = _run(["mkvmerge", "-q", "-o", target, path])
            if toolcapture.warnings_at_most(status) \
                    and _is_matroska(target) is True:
                as_mkv = os.path.splitext(path)[0] + ".mkv"
                if as_mkv != path and os.path.lexists(as_mkv):
                    log("WARNING: %s is already there, left as it is: ./%s"
                        % (os.path.basename(as_mkv), relative))
                    continue
                failure = safety.replace_file(target, as_mkv)
                filmrecord.forget(as_mkv)
                if failure:
                    log("WARNING: the remux could not be put in place (%s), "
                        "left as it is: ./%s" % (failure, relative))
                elif as_mkv != path:
                    _remove(path)
            else:
                log("WARNING: could not remux into Matroska, left as it is: "
                    "./" + relative)
        finally:
            ramscratch.release_exit_cleanup([scratch])


def _could_need_mux(name: str) -> bool:
    """The cheap half of the test, on the name alone, so that only the handful
    of files that could be video are opened."""
    extension = enums.lower_extension_of(name)
    return extension in enums.SOURCE_VIDEO_EXTENSIONS or extension == "mkv"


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


def update_tags(root: str, roles: bool = True, original_of=None,
                remux_ahead: bool = False) -> None:
    """``updateTags``: the mkv title and every track's flags, refreshed from the
    track layout in ONE mkvpropedit call per file.

    Each mkvpropedit call rewrites the file header, so batching turns dozens of
    rewrites into one. With ``roles`` the subtitles are measured as well, and
    the forced and SDH flags of each the file says wrong are put right in the
    same call (:func:`_measured_role_edits`). ``original_of`` answers a film's
    original language for its path, "" when unknown, and the original flags
    are put right from it too; without it they are left alone.

    ``remux_ahead`` is a run whose improve remux is still to come: a film that
    is not Matroska yet is then one it will write into Matroska, and tag
    there (:func:`refresh_tags`), rather than one to warn about.
    """
    for movie in _files_below(root, matches=lambda name:
                              name.endswith("mkv")):
        directory = os.path.dirname(movie)
        # A kept original is finished; retitling it would hand it the living
        # film's title, " (old)" and all.
        if is_bonus_folder(directory) or plexnames.is_kept_copy(movie):
            continue

        # Said plainly, because mkvpropedit's own answer for one of these is
        # "not a Matroska file or it could not be found".
        if not _is_matroska(movie):
            if remux_ahead:
                runlog.detail("Not Matroska yet, tagged once the improve "
                              "remux has written it: ./"
                              + os.path.relpath(movie, root))
            else:
                log("WARNING: not a Matroska file despite its name, tags "
                    "left alone: ./" + os.path.relpath(movie, root))
            continue

        log("Tagging tracks: ./" + os.path.relpath(movie, root))
        refresh_tags(movie, roles, original_of)


def refresh_tags(movie: str, roles: bool = True, original_of=None) -> None:
    """:func:`update_tags` for ONE Matroska film: its title, its video track's
    name and its tracks' flags, in place. A film that was not yet Matroska when
    the tags were refreshed is given this once the improve remux has written
    it into Matroska."""
    # Remembered so that adjusting the tags does not count as editing the
    # file.
    try:
        original = os.stat(movie).st_mtime
    except OSError:
        original = None

    title = os.path.splitext(os.path.basename(movie))[0]
    # Done before reading the track info, so the names read back reflect the
    # freshly written video-track name.
    if _run(["mkvpropedit", movie, "--edit", "info", "--set",
             "title=" + title, "--edit", "track:v1", "--set",
             "name=" + title]) >= 2:
        log("WARNING: mkvpropedit could not set title/video-track name: "
            + movie)
    filmrecord.forget(movie)

    tracks = _identify(movie)
    edits = _measured_role_edits(movie, tracks) if roles else {}
    arguments = _tag_arguments(
        tracks, edits, original_of(movie) if original_of else "")
    if arguments:
        failure = _run_capture(["mkvpropedit", movie] + arguments)
        if failure:
            log("WARNING: mkvpropedit could not apply all track flags: %s "
                ":: %s" % (movie, failure.replace("\n", " | ")))

    filmrecord.forget(movie)
    if original is not None:
        try:
            os.utime(movie, (original, original))
        except OSError:
            pass


def update_roles(root: str) -> int:
    """The subtitle roles of every film under ``root``, measured and the
    forced and SDH flags of each the file says wrong put right - and nothing
    else of what :func:`update_tags` does: no title, no track name, no other
    flag. One mkvpropedit call per film that needs one. Answers how many
    films were changed."""
    changed = 0
    for movie in _files_below(root, matches=lambda name:
                              name.endswith("mkv")):
        if is_bonus_folder(os.path.dirname(movie)) \
                or plexnames.is_kept_copy(movie):
            continue
        if not _is_matroska(movie):
            log("WARNING: not a Matroska file despite its name, roles left "
                "alone: ./" + os.path.relpath(movie, root))
            continue
        tracks = _identify(movie)
        if not any(track.is_subtitle for track in tracks):
            continue
        log("Measuring subtitle roles: ./" + os.path.relpath(movie, root))
        edits = _measured_role_edits(movie, tracks)
        arguments: list = []
        for position, track in enumerate(tracks, start=1):
            if track.id in edits:
                arguments += (["--edit", "track:%d" % position]
                              + role_edit_arguments(track, *edits[track.id]))
        if not arguments:
            continue
        try:
            original = os.stat(movie).st_mtime
        except OSError:
            original = None
        failure = _run_capture(["mkvpropedit", movie] + arguments)
        filmrecord.forget(movie)
        if failure:
            log("WARNING: mkvpropedit could not apply the subtitle flags: "
                "%s :: %s" % (movie, failure.replace("\n", " | ")))
            continue
        changed += 1
        if original is not None:
            try:
                os.utime(movie, (original, original))
            except OSError:
                pass
    return changed


def _tag_arguments(tracks: list, role_edits=None, original: str = "") -> list:
    """One ``--edit`` scope per track, bundling every ``--set`` for it together.

    ``role_edits`` is :func:`subtitle_role_edits`' answer: a subtitle in it is
    given the flags of the role it was measured to have, and one measured not
    to be forced is not flagged forced again for its name.

    ``original`` is the film's original language as TMDb says it, "" when
    unknown. When the file has a soundtrack in it, every audio and subtitle
    track has its original flag set or cleared by
    :func:`is_original_version`, as the remux sets it; otherwise the flag is
    left as the file has it.

    Always the same numeric selector: addressing a track as ``track:$i`` here and
    as ``track:v1`` there makes mkvpropedit warn that the two resolve to the same
    track and exit non-zero, so every movie logged a spurious failure even though
    the tags were written.
    """
    # The default audio track is the first soundtrack - the first audio track
    # that is not a commentary, an audio description, a score or other bonus
    # audio - falling back to the first audio track when there is none.
    first_video = first_audio = default_audio = None
    for position, track in enumerate(tracks, start=1):
        if first_video is None and track.is_video:
            first_video = position
        if first_audio is None and track.is_audio:
            first_audio = position
        if (default_audio is None and track.is_audio
                and track.audio_role == "main"):
            default_audio = position
    if default_audio is None:
        default_audio = first_audio
    if not original_on_disc(tracks, original):
        original = ""

    arguments = []
    for position, track in enumerate(tracks, start=1):
        sets = ["--set", "flag-default=%d"
                % (1 if position in (first_video, default_audio) else 0)]

        folded = enums.shell_lower(track.name)
        edit = (role_edits or {}).get(track.id)
        if languages.is_commentary_name(track.name):
            sets += ["--set", "flag-commentary=1"]
        if languages.is_forced_name(track.name) and not (
                edit and edit[0] == "forced"):
            sets += ["--set", "flag-forced=1"]
        if languages.is_sdh_name(track.name):
            sets += ["--set", "flag-hearing-impaired=1"]
        if edit:
            sets += role_edit_arguments(track, *edit)

        # One language tag, the highest-priority one the name names:
        # mkvpropedit would keep the last of several.
        spoken = next((row for row in languages.recognised()
                       if any(keyword in folded for keyword in row.keywords)),
                      None)
        if spoken is not None:
            sets += ["--set", "language=" + spoken.code3]

        # A commentary track whose name names no language is defaulted to
        # English, which most commentaries are - but ONLY when the file says
        # nothing itself. Overwriting a real tag here both mislabels the track
        # and destroys the only cheap hint the transcription has about which
        # language to work in.
        if (spoken is None and not languages.is_real_language_tag(track.language)
                and track.is_commentary):
            sets += ["--set", "language=eng"]

        # Music with no words in it has no language to be in.
        if track.is_audio and track.audio_role in ("score", "effects"):
            sets += ["--set", "language=zxx"]

        # Judged on the language tag just set and the role just measured, so
        # the flag says what the track is once this call is done.
        if original and (track.is_audio or track.is_subtitle):
            sets += ["--set", "flag-original=%d" % is_original_version(
                track, original,
                language=spoken.code3 if spoken is not None else "",
                role=edit[1] if edit else "")]

        arguments += ["--edit", "track:%d" % position] + sets
    return arguments


# ffmpeg's libopus wrapper takes one layout per channel count - mono, stereo,
# 3.0, quad, 5.0, 5.1, 6.1 and 7.1 - and anything else handed over with `-ac`
# is REMIXED onto that count's default, not relabelled: a 4.1 loses its LFE, a
# 7.0 has its two back speakers folded into one. So the source's layout decides.

# (channels, source layout) -> the options that encode it in its own layout.
# The side variants of 5.0 and 5.1 are the one remix that is harmless: ffmpeg
# moves the side pair onto the back pair at full level.
_OPUS_NATIVE = {
    ("3", "3.0"): ["-channel_layout", "3.0"],
    ("4", "quad"): ["-channel_layout", "quad"],
    ("5", "5.0"): ["-ac", "5"],
    ("5", "5.0(side)"): ["-ac", "5"],
    ("6", "5.1"): ["-ac", "6"],
    ("6", "5.1(side)"): ["-ac", "6"],
    ("7", "6.1"): ["-ac", "7"],
    ("8", "7.1"): ["-ac", "8"],
}

# (channels, source layout) -> (channels it is padded to, the pan filter). A
# layout with no opus equivalent is padded out to 5.1, or to 7.1 where 5.1 has
# too few speakers, with every source channel where that layout has it and
# silence in the rest - opus spends next to nothing on silence, so the padded
# layout's bitrate costs about what the source's own would. A back centre,
# which neither has, is shared equally by the back pair (-3 dB each), and a
# lone surround pair is 5.1's back pair or, beside a back centre, 7.1's sides.
_PADDED = {
    ("3", "2.1"): ("6", "pan=5.1|FL=FL|FR=FR|LFE=LFE"),
    ("3", "3.0(back)"): ("6", "pan=5.1|FL=FL|FR=FR"
                              "|BL=0.7071*BC|BR=0.7071*BC"),
    ("4", "3.1"): ("6", "pan=5.1|FL=FL|FR=FR|FC=FC|LFE=LFE"),
    ("4", "4.0"): ("6", "pan=5.1|FL=FL|FR=FR|FC=FC"
                        "|BL=0.7071*BC|BR=0.7071*BC"),
    ("4", "quad(side)"): ("6", "pan=5.1|FL=FL|FR=FR|BL=SL|BR=SR"),
    ("5", "4.1"): ("6", "pan=5.1|FL=FL|FR=FR|FC=FC|LFE=LFE"
                        "|BL=0.7071*BC|BR=0.7071*BC"),
    ("6", "6.0"): ("8", "pan=7.1|FL=FL|FR=FR|FC=FC"
                        "|BL=0.7071*BC|BR=0.7071*BC|SL=SL|SR=SR"),
    ("7", "6.1(back)"): ("8", "pan=7.1|FL=FL|FR=FR|FC=FC|LFE=LFE"
                              "|BL=0.7071*BC|BR=0.7071*BC|SL=BL|SR=BR"),
    ("7", "7.0"): ("8", "pan=7.1|FL=FL|FR=FR|FC=FC"
                        "|BL=BL|BR=BR|SL=SL|SR=SR"),
}


def lossless_path(ram_root: str, movie: str, track_id) -> str:
    """Where a track's converted lossless audio waits for the improved copy:
    in the run's RAM scratch, under a mirror of the film's own path, so the
    transcode and the remux - in different processes - name it alike and
    nothing of it is ever written beside the film. The extension is the run's
    lossless audio target: .opus or .flac."""
    base = os.path.splitext(os.path.realpath(movie))[0]
    return "%s/lossless%s_%s.%s" % (ram_root, base, track_id,
                                    lossless_audio_target())


def forget_lossless(ram_root: str, movie: str) -> None:
    """The film's converted lossless tracks, gone from RAM once its remux is
    done with them, whatever came of it: the opus and the flac alike, so the
    target differing between the two cannot leave the other behind in RAM."""
    first = lossless_path(ram_root, movie, 0)
    directory = os.path.dirname(first)
    start = os.path.basename(first)[:-len("0." + lossless_audio_target())]
    for name in _names_in(directory):
        if name.startswith(start) and name.endswith((".opus", ".flac")):
            _remove(os.path.join(directory, name))


def opus_encoding(movie: str, index: int, channels: str,
                  bitrate: str) -> tuple | str:
    """How audio stream ``index`` of ``movie`` is encoded to opus: (the
    ffmpeg options that keep its layout, the channels and the bitrate it is
    encoded at) - or why it cannot be, "" where that is not worth a word.

    Mono and stereo need nothing. Past that the source's layout is encoded as
    it is where opus has it, and padded out to 5.1 / 7.1 where it does not.
    One the probe cannot name is left to ffmpeg's default for its count from
    five channels up, which is opus's own; at three or four that default is a
    layout opus refuses, so it is kept lossless, as is an unusual layout
    neither table knows."""
    if channels in ("1", "2"):
        return ["-ac", channels], channels, bitrate
    source_layout = _probe([
        "ffprobe", "-v", "quiet", "-select_streams", "a:%d" % index,
        "-show_entries", "stream=channel_layout",
        "-of", "default=nk=1:nw=1", movie]).strip()
    unnamed = re.fullmatch(r"(\d+ channels)?", source_layout)
    if (channels, source_layout) in _OPUS_NATIVE:
        return _OPUS_NATIVE[(channels, source_layout)], channels, bitrate
    if (channels, source_layout) in _PADDED:
        padded_channels, pan = _PADDED[(channels, source_layout)]
        padded = bitrates.audio_bitrate(padded_channels, "normal")
        if not padded:
            return ""
        return ["-af", pan], padded_channels, padded
    if not (unnamed and int(channels) >= 5):
        return ("its %s-channel layout %r has no opus equivalent"
                % (channels, source_layout or "unknown"))
    return ["-ac", channels], channels, bitrate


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
    lossless audio target (see :func:`lossless_audio_target`), into the RAM
    scratch (see :func:`lossless_path`): opus, the default, at the per-channel
    target bitrate, or flac, which takes the channels as they are, up to eight
    of them.

    A track the target cannot take - a 3/4-channel source whose layout the
    probe cannot read for opus, a bed above flac's eight channels - is kept
    lossless and said so, and a track the target is already in - flac, when
    the target is flac - is left alone without a word."""
    safety.trap_worker_abort()
    if is_bonus_folder(os.path.dirname(movie)):
        return

    target = lossless_audio_target()
    tracks = _identify(movie)
    types = [track.type for track in tracks]
    file_duration = None

    for position, track in enumerate(tracks, start=1):
        if not is_lossless_track_codec(track.codec):
            continue
        # mkvtools index the whole matroska while ffmpeg indexes each track type
        # separately and from zero.
        index = audio_stream_index(position, types)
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
            bitrate = bitrates.audio_bitrate(channels, "normal")
            if not bitrate:
                continue
            encoding = opus_encoding(movie, index, channels, bitrate)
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
            _remove(converted)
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
                    and candidate.endswith(".srt")):
                continue
            suffix = candidate[:-len(".srt")].rpartition(".")[2]
            # One written by an older version carries no language suffix at
            # all; those were always English.
            language = suffix if _TWO_LETTER.match(suffix) else "eng"
            if len(candidate) >= len(best.get(language, "")):
                best[language] = candidate
        transcripts = [(os.path.join(directory, name), language)
                       for language, name in sorted(best.items())]

        for srt, language in transcripts:
            title = _source_title(track)
            if len(transcripts) > 1:
                title = "%s (%s)" % (title, language.upper())
            already = _already_a_subtitle(tracks, title, language, siblings)
            if already is None:
                # Nothing to match this one on but the count.
                already = _take_unplaced(unplaced, language)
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


def _take_unplaced(unplaced: list, language: str) -> bool:
    """Whether one of the file's commentary subtitles that says of which
    commentary it is nothing stands for this transcript - and, where it does,
    spends it, so the next such commentary of the film is matched against what
    is left rather than against the same track again."""
    for track in unplaced:
        if languages.same_language_tag(track.language, language):
            unplaced.remove(track)
            return True
    return False


def _already_a_subtitle(tracks: list, title: str, language: str,
                        siblings: list):
    """Whether this transcript is already a subtitle track of the film, or None
    for a title that cannot answer the question.

    The track has to be a commentary subtitle of the same language, and to name
    the same commentary - see :func:`_same_commentary`. A title that does not
    say which of the film's commentaries it is of answers nothing at all, and
    says so.
    """
    if not _identifies_one(title, siblings):
        return None
    for track in tracks:
        if not _is_transcript_subtitle(track):
            continue
        if not languages.same_language_tag(track.language, language):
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


def role_edit_arguments(track, said: str, measured: str) -> list:
    """The mkvpropedit ``--set`` arguments that make a track's flags say
    ``measured`` where they said ``said``. A forced track that is the whole
    dialogue loses the word "forced" from its name as well, or the next run's
    tag refresh would flag it forced again from its name."""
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


def _measured_role_edits(movie: str, tracks: list) -> dict:
    """:func:`subtitle_role_edits` for a film, its subtitles measured: the
    lines of each (``Track.frames``, counted where the file has no statistics
    tags for it) and the text of each that says it is the plain one, read
    for the SDH it may be. Each correction is said in one line."""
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

    track: Track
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
            found.append((srt, row.code2, role))
    return found


def _is_plain_text_subtitle(track, language: str) -> bool:
    """Whether a track is a text subtitle of this language that is none of
    forced, SDH or commentary - the one a downloaded sidecar would duplicate.
    A subtitle the improvement drops does not count."""
    return _is_text_subtitle_of(track, language, "full")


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
    :func:`choose_languages` settles it from ``original`` and ``spoken``,
    the ISO 639-1 codes TMDb gives for the language the film was made in and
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
    choice = choose_languages(tracks, original, spoken)

    changed = False
    for track in tracks:
        if track.is_audio:
            # Excessive language: neither the film's own nor a kept one.
            # Commentary tracks are exempt - a commentary is bonus material
            # rather than a second soundtrack, its language is often the only one
            # it comes in, and its transcript is being kept either way.
            if (not keep_tracks and not _language_kept(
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
            if (not keep_tracks and is_image_sub_codec(track.codec)
                    and not _language_kept(track, primary, choice, kept)):
                track.action = "drop"
        if track.action != "keep":
            changed = True
    return changed


def _duration_of(path: str) -> int:
    text = _probe(["ffprobe", "-v", "quiet", "-show_entries",
                   "format=duration", "-of", "default=nk=1:nw=1", path])
    from medialib.lib import formatting
    return int(round(formatting.awk_number(text.strip() or 0)))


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


def _probe(argv: list) -> str:
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    except OSError:
        return ""
    return done.stdout.decode("utf-8", "surrogateescape")


def _size_of(path: str) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _rename_quiet(source: str, target: str) -> None:
    """``mv``: a rename where that works, a copy where it cannot.

    The scratch is a tmpfs and the library is on disk, so the move that puts an
    improved copy in its original's place crosses a file system - which
    ``os.replace`` refuses and ``mv`` does not.
    """
    if safety.would_hide(target):
        return
    try:
        os.replace(source, target)
        return
    except OSError as error:
        import errno
        if error.errno != errno.EXDEV:
            return
    try:
        shutil.move(source, target)
    except (OSError, shutil.Error):
        pass


def _names_in(directory: str) -> list:
    try:
        return os.listdir(directory)
    except OSError:
        return []


def _prune_held_out(parent: str, dirs: list) -> None:
    """An os.walk's next folders, less the ones the run holds out (the shows
    ingest-series is for, see :func:`treewalk.holding_out`)."""
    dirs[:] = [name for name in dirs
               if not treewalk.is_held_out(os.path.join(parent, name))]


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
