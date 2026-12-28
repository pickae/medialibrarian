"""ingest-movies's track model: a Matroska track as mkvmerge reports it, and
the language rule that decides which of a film's tracks the improved copy
keeps.

:class:`Track` is the one shape every phase reads a file's tracks in, and
:func:`codec_id_for` the Matroska codec id behind the name mkvmerge gives a
codec. The language rule holds each track against the keepLanguages setting
and the film's own language - what TMDb says it is spoken in, the first audio
track's when in doubt - and says why a track is kept or dropped in the words
the run prints. The two settings the improved copy is shaped by, the kept
languages and the lossless audio target, are read here too.

None of it runs a tool or touches a file, which is why it sits below
:mod:`medialib.cli.ingest_movies`: reading the tracks out of a file, and every
decision made from them, are that module's.
"""

import os
from typing import NamedTuple

from medialib.lib import audiotracks, clioptions, enums, languages, subtitletracks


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


def better_audio() -> str:
    """What is done about a soundtrack of the library's copy that is better than
    the film's own in its language, read from the ``carryBetterAudio`` setting:
    ``on``, ``add`` (never in place of the film's own) or ``off``."""
    value = enums.shell_lower(os.environ.get("carryBetterAudio", "").strip()) \
        or "on"
    if value not in ("on", "add", "off"):
        raise clioptions.UsageError(
            'The carryBetterAudio setting says "%s". It is on, add or off.'
            % value)
    return value


def across_cuts() -> str:
    """What is taken from another cut of the film, read from the ``carryAcrossCuts``
    setting: "" for ``off``, "cutonly" for the chapters and the tracks that only have
    to be cut, "padding" for those too that lack some of the film's scenes."""
    value = enums.shell_lower(os.environ.get("carryAcrossCuts", "").strip()) \
        or "off"
    if value not in ("off", "cutonly", "padding"):
        raise clioptions.UsageError(
            'The carryAcrossCuts setting says "%s". It is off, cutOnly '
            'or padding.' % value)
    return "" if value == "off" else value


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
    the one it carries, and ``role`` its measured role, when that is not the
    one its flags and name say.
    """
    if not original:
        return False
    if language:
        if not languages.speaks(language, "", original):
            return False
    elif not languages.speaks(track.language, track.language_ietf, original):
        return False
    if track.is_audio:
        return (role or track.audio_role) == "main"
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


class Track:
    """One track of a Matroska file, as mkvmerge reports it."""

    FIELDS = ("id", "type", "codec", "channels", "language", "language_ietf",
              "name", "commentary", "default", "forced", "dimensions",
              "visual_impaired", "hearing_impaired", "frames", "original")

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
    # Its original-language flag.
    original: str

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
