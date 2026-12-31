"""The central media enums, and the pure helpers that read a file's extension.

Every list is one maintained source of truth. Adding a format means adding it
here, and nowhere else.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = [
    "LISTS",
    "extension_of",
    "lower_extension_of",
    "extension_list",
    "FILE_KINDS",
    "file_kind",
    "SUBTITLE_ROLES",
    "SUBTITLE_ROLE_SUFFIXES",
    "SDH_CUE_MARKERS",
    "SDH_CUE_SHARE",
    "FORCED_CUE_SHARE",
    "FULL_CUE_SHARE",
    "IMAGE_PACKETS_PER_CUE",
    "MIN_REFERENCE_CUES",
    "MAX_REFERENCE_CUES",
    "COMMENTARY_MIN_SPEECH",
    "COMMENTARY_MIN_SPEECH_GAIN",
    "COMMENTARY_MIN_NEW_WORDS",
    "AUDIO_ROLES",
    "CONFIDENCE_LEVELS",
    "AUDIO_CONTENT_KINDS",
    "AUDIO_ROLE_KEYWORDS",
    "SUBTITLE_ROLE_KEYWORDS",
    "MUSIC_BONUS_KEYWORDS",
    "MUSIC_EDITION_KEYWORDS",
    "BRACKET_OPEN",
    "BRACKET_CLOSE",
    "PART_WORDS",
    "JUNK_EXTENSIONS",
    "SAMPLE_NAMES",
    "DUPLICATE_MARKER_PATTERNS",
    "DATE_PREFIX_PATTERN",
]

# Every still-image suffix a command here can be pointed at. What each of these
# formats IS - its family, and whether it throws pixels away - is
# :mod:`medialib.lib.imagecodecs`, which groups the same suffixes by format. The
# two cannot be one list without a circular import, so they are one list and one
# test: ``tests/lib/test_imagecodecs.py`` fails if a suffix is in either and not
# the other.
IMAGE_EXTENSIONS = (
    "jpg", "jpeg", "jpe", "jfif", "jp2", "j2k", "jpf", "jpx", "webp", "heic",
    "heif", "hif", "avif", "jxl", "png", "tif", "tiff", "bmp", "dib", "tga",
    "pcx", "pnm", "ppm", "pgm", "pbm", "psd", "gif", "ico",
)
# What an image can be converted TO, as against the IMAGE_EXTENSIONS above,
# which is what one can be converted FROM. In order of preference, so the first
# is the one a command writes when it is not told otherwise.
#
# Each of these names its codec AND the extension that codec is written under -
# unlike the audio and video codec lists, where a codec goes into a container of
# a different name - so a reader of this list can use it as either.
IMAGE_CODECS = ("avif", "webp", "jxl",)
COVER_IMAGE_EXTENSIONS = ("jpeg", "jpg", "png", "svg", "tiff", "tif", "bmp",)
# Each comic book extension and the plain archive it is another name for, which
# is also the extension a comic nobody renamed still carries. The second half is
# no list of comics: a .zip may hold anything, so a command that takes one as a
# comic looks inside it first.
COMIC_ARCHIVE_EQUIVALENTS = {"cbr": "rar", "cbz": "zip", "cb7": "7z",
                             "cbt": "tar", "cba": "ace"}
COMIC_EXTENSIONS = tuple(COMIC_ARCHIVE_EQUIVALENTS)
COMIC_PDF_EXTENSIONS = ("pdf",)
DJVU_EXTENSIONS = ("djvu", "djv")
COMIC_DOCUMENT_EXTENSIONS = COMIC_PDF_EXTENSIONS + DJVU_EXTENSIONS
# aac is raw ADTS rather than a container, which is why it sits beside the two
# MP4 spellings of the same codec. It belongs on the list because concat-audio
# joins a folder of it, and this is what every command answers "is there any
# audio here at all?" from.
AUDIO_EXTENSIONS = ("m4a", "opus", "m4b", "aac", "mp3", "mka", "ogg", "ogx",
                    "flac", "wav", "mpga",)
# What audio can be converted TO, as against the AUDIO_EXTENSIONS above, which is
# what one can be converted FROM. In order of preference, so the first is the one
# a command writes when it is not told otherwise.
#
# These are CODEC names and nothing else. IMAGE_CODECS above doubles as its own
# extension list because an image codec is written under its own name; an audio
# codec is not - opus goes into .opus, aac and xhe-aac into .m4a - so the
# container each one is written in is the separate mapping below, and a reader
# wanting a file name has to go through it.
AUDIO_CODECS = ("opus", "aac", "xheaac",)
# The container each of AUDIO_CODECS is written in, which is also the output
# extension. Kept beside the list rather than in the command that writes it,
# because "opus" and ".opus" being the same word is a coincidence of that one
# codec and not a rule anything may derive: xhe-aac in a .xheaac file is not a
# file any player would open.
AUDIO_CODEC_EXTENSIONS = {
    "opus": "opus",
    "aac": "m4a",
    "xheaac": "m4a",
}
# The widest layout an audio downmix keeps, narrowest first, and the channels
# each holds. ffmpeg's own names.
AUDIO_DOWNMIXES = {"mono": 1, "stereo": 2, "5.1": 6, "7.1": 8}
DEFAULT_AUDIO_DOWNMIX = "stereo"
# Which half of an interlaced frame is shown first. ffmpeg's own names.
FIELD_ORDERS = {"tff": "top field first", "bff": "bottom field first"}
ALWAYS_TRANSCODE_EXTENSIONS = ("mka",)
VIDEO_EXTENSIONS = (
    "mp4", "mkv", "avi", "mov", "webm", "m4v", "flv", "mpg", "mpeg", "wmv", "ts",
)
SOURCE_VIDEO_EXTENSIONS = (
    "avi", "mp4", "flv", "flv2", "m4v", "m3u8", "mov", "webm", "mpg", "vob",
)
BOOK_INPUT_EXTENSIONS = ("pdf", "epub", "mobi", "chm", "azw3", "azw", "lit",
                         "txt", "fb2", "docx", "rtf", *DJVU_EXTENSIONS)
BOOK_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png", "svg",)
NARRATABLE_BOOK_EXTENSIONS = (
    "epub", "mobi", "azw3", "fb2", "pdf", "txt", "rtf", "odt", "doc", "docx", "html",
    "htmlz", "chm", "lit", "prc", "pdb", "lrf", "pml", "snb", "rb", "tcr",
    *DJVU_EXTENSIONS,
)
ARCHIVE_EXTENSIONS = (
    "zip", "rar", "7z", "tar", "tar.gz", "tgz", "tar.bz2", "tbz2", "tbz", "tar.xz", "txz",
    "tar.zst", "tzst",
)
LOSSLESS_AUDIO_EXTENSIONS = ("flac", "ape", "wav", "wv",)
# The AUDIO_EXTENSIONS convert-audio's planner probes as they are, with no
# seek copy first. Ogg bisects its pages, so a seek reads a few hundred kB and
# the open holds no index, and a lossy low-rate book is few enough bytes that
# thirty probes reading it from one HDD at once still come out ahead of copying
# it first. The rest do not. MP4 parses its whole per-sample index into RAM on
# every open, and mp3 and raw ADTS aac read the file from the start up to the
# seek point. A seek near the end of a ten-hour mp3 reads all of it. FLAC seeks
# cheaply, but it is so many bytes that the probes reading it at once make the
# disk thrash between them: a 3 GB book took twenty times longer than one
# sequential read. Matroska can hold FLAC too.
SEEK_CHEAP_EXTENSIONS = ("opus", "ogg", "ogx",)
# A subtitle is written one of two ways: as TEXT, which a player draws in its own
# font and a program can read, or as PICTURES, which a disc carries and only OCR
# reads. Every subtitle list below is split that way.
TEXT_SUBTITLE_EXTENSIONS = ("srt", "ass", "ssa", "vtt",)
# A Blu-ray's PGS is a .sup; a DVD's VobSub is an .idx index beside a .sub of
# pictures.
IMAGE_SUBTITLE_EXTENSIONS = ("sup", "idx", "sub",)
SUBTITLE_EXTENSIONS = TEXT_SUBTITLE_EXTENSIONS + IMAGE_SUBTITLE_EXTENSIONS
# The text subtitles as ffprobe names their codecs. mov_text is MP4's.
TEXT_SUBTITLE_CODECS = ("subrip", "ass", "ssa", "webvtt", "mov_text", "text",)
# The picture subtitles as ffprobe names their codecs: Blu-ray, DVD, broadcast.
IMAGE_SUBTITLE_CODECS = ("hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle",)
# The same three as mkvmerge's codec_id spells them, lower-cased here and
# matched case-insensitively, as LOSSLESS_TRACK_CODECS is.
IMAGE_SUBTITLE_TRACK_CODECS = ("s_hdmv/pgs", "s_vobsub", "s_dvbsub",)
# Every text subtitle's mkvmerge codec_id begins with this: S_TEXT/UTF8,
# S_TEXT/ASS, S_TEXT/WEBVTT.
TEXT_SUBTITLE_TRACK_PREFIX = "s_text/"
LOSSLESS_CODECS = ("flac", "ape", "alac", "pcm_s16le", "pcm_s16be", "wavpack",)
LOSSLESS_TRACK_CODECS = ("dts", "flac", "truehd", "wav", "ape", "pcm",)


# --- the kinds of file --------------------------------------------------------
# What a file IS, a level above its extension: the lists above answer "is this a
# format this command reads?", and this answers "what is this folder a folder
# of?" - a season of video, a book of audio, a stack of documents - so that a
# cover, a cue sheet and a subtitle among them are told apart from what the
# folder holds.
#
# Built from the lists above rather than spelled out again, in the order the
# kinds are asked: the first kind that holds an extension is its kind. That
# order is what settles the formats two lists share - a comic's .pdf is a
# document, as most pdfs are, and a book's cover .jpg is an image.
FILE_KINDS: dict[str, tuple[str, ...]] = {
    "video": tuple(dict.fromkeys(VIDEO_EXTENSIONS + SOURCE_VIDEO_EXTENSIONS)),
    "audio": tuple(dict.fromkeys(AUDIO_EXTENSIONS + LOSSLESS_AUDIO_EXTENSIONS)),
    "image": tuple(dict.fromkeys(IMAGE_EXTENSIONS + COVER_IMAGE_EXTENSIONS)),
    "comic": COMIC_EXTENSIONS,
    "document": tuple(dict.fromkeys(BOOK_INPUT_EXTENSIONS
                                    + NARRATABLE_BOOK_EXTENSIONS)),
    "subtitle": SUBTITLE_EXTENSIONS,
    "archive": ARCHIVE_EXTENSIONS,
}

# The same table read the other way, for the per-file question.
_KIND_OF: dict[str, str] = {}
for _kind, _members in FILE_KINDS.items():
    for _member in _members:
        _KIND_OF.setdefault(_member, _kind)


# --- the roles a subtitle plays -----------------------------------------------
# What a subtitle track is FOR, which is a different question from the language
# it is in or the form it is written in. A film can carry four subtitles of one
# language that are four different things:
#
#   commentary  what is said over the film in a commentary, not the film itself
#   forced      only the lines a viewer is meant to read whatever they chose -
#               the signs, and dialogue in a language the film does not explain
#   sdh         the film's dialogue for the deaf and hard of hearing: the
#               dialogue plus who is speaking and the [sounds]
#   full        the film's dialogue, and nothing else
#
# In the order they are asked: the first that fits a track is its role, so a
# commentary flagged forced is a commentary, and a forced track named SDH is
# forced - it is shown without being chosen, which is what matters to a player.
SUBTITLE_ROLES = ("commentary", "forced", "sdh", "full")

# The tag a sidecar of each role carries between its language and its
# extension - "Film.en.forced.srt" - in the spelling Plex and Jellyfin read. A
# full subtitle carries none. A commentary has none either: it names its
# commentary instead ("Film 2 Director's Commentary.en.srt").
SUBTITLE_ROLE_SUFFIXES = {"forced": "forced", "sdh": "sdh", "full": ""}

# What a subtitle's CONTENT says of its role, where neither its flags nor its
# name say anything - a disc's tracks are often neither.
#
# An SDH subtitle writes down what a hearing viewer hears without reading: the
# sounds in brackets, the music as notes, and who is speaking off screen. A
# cue is SDH-like when one of these matches it, and a subtitle is SDH when at
# least SDH_CUE_SHARE of its cues are: a plain subtitle has the odd bracketed
# sign or sung line, never one cue in ten.
SDH_CUE_MARKERS = (
    r"\[[^\]]{2,}\]",           # [door slams]
    r"^\(\s*[^)]{2,}\)\s*$",    # (gasps), a whole line in parentheses
    r"[♪♫#]",                   # ♪ music, or # where the font had no note
    r"^-?\s*[A-Z][A-Z0-9 .'-]{1,24}:",  # DOCTOR: a speaker, in capitals
)
SDH_CUE_SHARE = 0.10

# A forced subtitle is only the signs and the odd foreign line, so it is SHORT
# beside the film's whole dialogue. Counted against the longest subtitle the
# film carries of any language, the dialogue being about as many lines in each:
# under FORCED_CUE_SHARE of it is forced however the track is flagged or named
# not, and over FULL_CUE_SHARE of it is the whole dialogue however it is
# flagged - a film in a foreign language flags its one subtitle forced.
FORCED_CUE_SHARE = 0.25
FULL_CUE_SHARE = 0.60

# How many packets a picture subtitle spends on one line, by mkvmerge codec_id,
# which is what turns the packet count mkvmerge's statistics tags give into a
# count of lines: a Blu-ray's takes each line off the screen with an empty
# packet of its own, a DVD's says how long it stays in the one packet.
IMAGE_PACKETS_PER_CUE = {"s_hdmv/pgs": 2, "s_vobsub": 1, "s_dvbsub": 1}

# The fewest cues a subtitle needs to stand for a film's whole dialogue: one
# with fewer says too little to measure another track against. And the most:
# the longest dialogue of a long film is some 3500 lines, and a picture subtitle
# counted at several times that redraws its lines packet by packet, which says
# nothing of how many lines it has.
MIN_REFERENCE_CUES = 100
MAX_REFERENCE_CUES = 5000

# What makes an audio track a commentary when it is listened to beside its
# film: the two signals, and the floor under the first. Measured on real discs:
# a commentary was speech 0.87-0.97 of the time where its film was 0.17-0.81,
# the closest pair 0.94 against 0.81; every downmix, original mono and dub came
# within 0.01 of its film. Of a commentary's words 0.62-1.00 were missing from
# the film's transcript, of theirs 0.02-0.11.
COMMENTARY_MIN_SPEECH = 0.6
COMMENTARY_MIN_SPEECH_GAIN = 0.10
COMMENTARY_MIN_NEW_WORDS = 0.5

# --- the roles an audio track plays -------------------------------------------
# What an audio track is FOR, the way SUBTITLE_ROLES above says it of a
# subtitle. A film can carry five tracks of one language that are five things:
#
#   commentary   people talking over the film, not the film itself - an interview
#                or a discussion its name calls one too
#   description  the film's own mix with a narrator describing the picture, for
#                the blind and visually impaired
#   effects      the music and effects with the dialogue taken out (M&E)
#   score        the music alone: an isolated score
#   interview    an interview or other spoken extra the name does not give away,
#                as the model reads it: flagged and treated as a commentary
#   main         the film's soundtrack, in some language - what it is watched in
#
# In the order they are asked: the first that fits a track is its role, so a
# commentary flagged for the visually impaired is a commentary, and "Music &
# Effects" is effects before it is music.
AUDIO_ROLES = ("commentary", "description", "effects", "score", "interview",
               "main")

# Shared confidence levels for structured LLM verdicts (highest first).
CONFIDENCE_LEVELS = ("high", "medium", "low")

# Canonical audio content-kind classifications shared by aicontentkind and
# deterministic audio-folder pre-filters.
AUDIO_CONTENT_KINDS = ("podcast", "audio_drama", "audiobook", "other")

# Canonical multilingual role keywords for audio and subtitle tracks, keyed by
# AUDIO_ROLES / SUBTITLE_ROLES so deterministic classifiers and LLM prompts
# share one vocabulary.
AUDIO_ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "commentary": (
        "commentary", "kommentar", "commentaire", "comentario", "commento",
    ),
    "description": (
        "audio description", "audiodescription", "audiodeskription",
        "descriptive audio", "visually impaired", "blind", "AD",
    ),
    "effects": ("music & effects", "music and effects", "effects", "m&e", "m & e"),
    "score": ("isolated score", "score only", "music only", "score", "musik", "musique"),
}

SUBTITLE_ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "forced": ("forced", "signs", "songs", "foreign", "erzwungen", "forcé", "forzado"),
    "sdh": ("sdh", "cc", "closed caption", "hearing impaired", "hörgeschädigte",
            "sourd", "malentendant", "non udenti", "para sordos"),
}

# Shared music bonus-track and edition keywords (used by ingest-music,
# musiclayout, cuechapters, and beets fallback).
MUSIC_BONUS_KEYWORDS = (
    "bonus", "bonus track", "bonus disc", "hidden track", "outtake",
    "demo", "b-side", "b side", "unreleased", "alternate take", "live bonus",
    "radio edit", "acoustic version", "instrumental", "remix",
)

MUSIC_EDITION_KEYWORDS = (
    "deluxe", "super deluxe", "expanded", "anniversary", "remaster",
    "remastered", "collector", "special edition", "limited edition",
    "japanese edition", "japan edition", "box set", "mono", "stereo",
)

# --- the bracket set ----------------------------------------------------------
# The single source of truth for which characters count as brackets across the
# name-cleaning library. Matched pairs BY INDEX: the i-th opener closes with the
# i-th closer. Each consumer derives whatever shape it needs - a membership set, a
# direction-specific character class - and keeps that locally.
BRACKET_OPEN = "([{<"
BRACKET_CLOSE = ")]}>"

# --- the parts Plex stacks ---------------------------------------------------
# The keywords Plex's scanner reads as "this file is one piece of a film that was
# split": the keyword, an optional dot, and a number, as one trailing word.
# Matched case-insensitively wherever it is used, the way the scanner matches.
# https://support.plex.tv/articles/naming-and-organizing-your-movie-media-files/
PART_WORDS = ("cd", "dvd", "part", "pt", "disk", "disc")

# The ones of those that are also the name of a SOURCE. Written with no number
# after it, "DVD" is not a part that lost its number - it is what the release
# was made from, and it stands beside the "BluRay" and the "VHS" that were
# always read that way because they are not part keywords at all.
#
# Only "dvd". The rest of the list is pieces rather than formats: "part" and
# "pt" say nothing else, and a bare "disc" or "disk" is the piece word with its
# number gone. "cd" is the one that could be argued either way, and it is not
# in here on purpose - a film on a Compact Disc is a rarity, while "cd1"/"cd2"
# is how a generation of films was split in two, so a bare "cd" is far likelier
# to be a lost number than a source.
SOURCE_PART_WORDS = ("dvd",)

# The junk a movie release ships with, deleted before anything else runs - the
# default the movieJunkExtensions setting takes. Matched case-insensitively:
# a release folder is as likely to ship Film.NFO as Film.nfo, and a film's
# .DOC is junk whatever case it wears.
JUNK_EXTENSIONS = ("txt", "nfo", "exe", "doc", "sfv")
SAMPLE_NAMES = ("sample.mkv", "Sample.mkv", "SAMPLE.mkv")

# --- the markers a copy gets --------------------------------------------------
# What a file manager appends when a second file of one name lands in a folder.
# None of them says anything about the film: they are the two desktops' way of
# not overwriting, and a name carrying one is the same name as its sibling.
#
# Each is anchored at the END of a stem and matched case-insensitively. The
# bracketed number is the widest of them and the reason the list is a list: it
# is also how a person writes a second version, so only a folder where nothing
# else tells the copies apart may act on it.
DUPLICATE_MARKER_PATTERNS = (
    # Windows Explorer: "Film - Copy", "Film - Copy (2)".
    r"\s*-\s*copy(?:\s*\([0-9]+\))?",
    # GNOME Files and the other freedesktop managers.
    r"\s*\((?:another |[0-9]+(?:st|nd|rd|th) )?copy\)",
    # macOS Finder: "Film copy", "Film copy 2".
    r"\s+copy(?:\s+[0-9]+)?",
    # Every manager's last resort, and a person's first: a bare number in
    # brackets. Never a YEAR, though - a film folder ends in one by convention,
    # and a rule that read "Rivertown (1942)" as the 1942nd copy of Rivertown
    # would take the year off every name in the library.
    r"\s*\((?![12][0-9]{3}\))[0-9]+\)",
)

# --- the date prefix ----------------------------------------------------------
# What counts as a DATE at the front of a name: an eight-digit YYYYMMDD, or the
# same date with dashes, whose year starts with 1 or 2. Such a prefix is split
# off by the individual cleaner and is deliberately NOT cleared as a uniform
# prefix - a date timestamps the item and stays informative even when the whole
# group shares it, unlike a serial number.
#
# Anchored at both ends: it is matched against a candidate prefix on its own,
# never searched inside a longer string. A bare year is NOT a date: it is a
# number the collective pass is free to wipe, and the date SHAPE is what
# protects a prefix.
DATE_PREFIX_PATTERN = r"^[12][0-9]{3}([0-9]{4}|-[01][0-9]-[0-3][0-9])$"


def extension_of(path: str) -> str:
    """A file's extension as it is written, or "" when it has none.

    **A name that begins with a dot has no extension**, `.hidden.mp3` included.
    A dot-leading name is not content these commands work on - it is something a
    tool left behind - so calling it an mp3 would put it in front of the encoder,
    the census and the cover search, which is the one thing it must not be in
    front of. `.hidden` answers the same, for the plainer reason that its only
    dot begins the name.

    This is the single definition.
    """
    base = path.rpartition("/")[2]
    if base.startswith(".") or "." not in base:
        return ""
    return base.rpartition(".")[2]


def lower_extension_of(path: str) -> str:
    """:func:`extension_of`, lower-cased.

    The comparison everything else does is against a lowered extension, so lowering
    is part of reading it rather than a step every caller repeats.
    """
    return shell_lower(extension_of(path))


# The one codepoint in all of Unicode where this lower-casing disagrees with
# Python's. The C library, applied character by character, maps U+0130 (the
# dotted capital I) to a plain "i"; Python's full Unicode mapping is "i" plus a
# combining dot above. Compared across all 292,463 printable codepoints, that is
# the only difference between the two - so a single substitution is a complete
# fix here and not a patch over an unknown set.
_SHELL_LOWER_EXCEPTIONS = str.maketrans({"\u0130": "i"})


def file_kind(path: str) -> str:
    """Which of :data:`FILE_KINDS` a file is, from its extension.

    A format none of them knows is a kind of its own, named by its lowered
    extension, so a folder of them is still a folder of ONE kind; a file with no
    extension answers "".
    """
    extension = lower_extension_of(path)
    return _KIND_OF.get(extension, extension)


def shell_lower(text: str) -> str:
    """``text`` lower-cased with C-library semantics: U+0130 comes out a plain ``i``."""
    return text.translate(_SHELL_LOWER_EXCEPTIONS).lower()


def extension_list(extensions: Iterable[str]) -> str:
    """The extensions as a human-readable list - ".mp3 / .flac / .opus".

    What a script prints when it has to say which files it will act on, so it is
    generated from the same list the filter is built from and cannot drift from it.
    One that two joined lists share is named once.
    """
    return " / ".join(f".{extension}"
                      for extension in dict.fromkeys(extensions))


def _bash_name(python_name: str) -> str:
    """``LOSSLESS_TRACK_CODECS`` -> ``losslessTrackCodecs``."""
    head, *rest = python_name.lower().split("_")
    return head + "".join(word.capitalize() for word in rest)


# Every list above, keyed by its camelCase name. Built by inspection rather
# than written out, so a list added here appears here too and nobody has to
# remember to register it.
LISTS: dict[str, tuple[str, ...]] = {
    _bash_name(name): value
    for name, value in sorted(globals().items())
    if (name.endswith(("_EXTENSIONS", "_CODECS")) and isinstance(value, tuple))
}
