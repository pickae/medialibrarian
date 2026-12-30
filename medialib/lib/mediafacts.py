"""Shared media-file facts collector and prompt formatter.

One place to read container/stream/chapter/tag facts via ``ffprobe``
(:mod:`medialib.lib.mediaprobe`) and format them consistently for both
deterministic pre-filters and ``-A`` LLM judges (bonus categorization, disc
extras, editions, track roles, commentary detection, music recovery, census).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from medialib.lib import formatting, mediaprobe

__all__ = [
    "StreamFact",
    "MediaFacts",
    "AudioTagFacts",
    "probe",
    "format_for_prompt",
    "probe_audio_tags",
    "valid_mbid",
    "format_duration",
]

_MBID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# Container tags worth exposing to deterministic rules and LLM judges.
_USEFUL_TAGS = (
    "title", "album", "artist", "album_artist", "date", "year",
    "creation_time", "comment", "description", "synopsis", "genre",
    "disc", "track", "musicbrainz_albumid", "musicbrainz_releasegroupid",
    "musicbrainz_artistid", "barcode", "catalognumber", "label",
)

# Common tag-key aliases across ID3, Vorbis, MP4, and Matroska.
_TAG_ALIASES: dict[str, tuple[str, ...]] = {
    "title": ("title", "tit2", "\xa9nam"),
    "artist": ("artist", "tpe1", "\xa9art"),
    "album_artist": ("album_artist", "albumartist", "tpe2", "aart"),
    "album": ("album", "talb", "\xa9alb"),
    "date": ("date", "year", "tdrc", "tyer", "\xa9day", "originaldate"),
    "track": ("track", "tracknumber", "trck", "trkn"),
    "disc": ("disc", "discnumber", "tpos", "disk"),
    "genre": ("genre", "tcon", "\xa9gen"),
    "mb_release_id": (
        "musicbrainz_albumid", "musicbrainz album id",
        "txxx:musicbrainz album id",
    ),
    "mb_release_group_id": (
        "musicbrainz_releasegroupid", "musicbrainz release group id",
    ),
    "mb_artist_id": ("musicbrainz_artistid", "musicbrainz artist id"),
    "barcode": ("barcode", "upc", "ean"),
    "catalog_number": ("catalognumber", "catalog number", "labelno"),
}


@dataclass(frozen=True)
class StreamFact:
    """Summary of one audio or subtitle stream."""

    kind: str  # "audio" or "subtitle"
    codec: str = ""
    language: str = ""
    title: str = ""
    channels: int = 0
    channel_layout: str = ""
    default: bool = False
    forced: bool = False
    commentary: bool = False
    visual_impaired: bool = False
    hearing_impaired: bool = False


@dataclass(frozen=True)
class MediaFacts:
    """Compact container, stream, chapter, and tag summary for one media file."""

    duration_s: float = 0.0
    size_bytes: int = 0
    width: int = 0
    height: int = 0
    video_codec: str = ""
    hdr: str = ""
    fps: float = 0.0
    bitrate_kbps: int = 0
    audio_tracks: tuple[StreamFact, ...] = ()
    subtitle_tracks: tuple[StreamFact, ...] = ()
    chapter_titles: tuple[str, ...] = ()
    chapter_count: int = 0
    tags: tuple[tuple[str, str], ...] = ()

    @property
    def tag_dict(self) -> dict[str, str]:
        return dict(self.tags)


@dataclass(frozen=True)
class AudioTagFacts:
    """Normalized audio-file metadata tags and MusicBrainz identifiers."""

    duration_s: float = 0.0
    title: str = ""
    artist: str = ""
    album_artist: str = ""
    album: str = ""
    date: str = ""
    track: str = ""
    disc: str = ""
    genre: str = ""
    mb_release_id: str = ""
    mb_release_group_id: str = ""
    mb_artist_id: str = ""
    barcode: str = ""
    catalog_number: str = ""


def valid_mbid(value: str) -> str:
    """Return ``value`` lower-cased if it is a valid UUID MusicBrainz ID, else ``""``."""
    cleaned = (value or "").strip()
    return cleaned.lower() if _MBID_RE.match(cleaned) else ""


def format_duration(seconds: float) -> str:
    """Format ``seconds`` as ``H:MM:SS`` or ``M:SS``."""
    whole = max(0, int(round(seconds)))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return "%d:%02d:%02d" % (hours, minutes, secs)
    return "%d:%02d" % (minutes, secs)


def _lower_tags(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key, val in raw.items():
        if val is None:
            continue
        text = str(val).strip()
        if text:
            out[str(key).strip().lower()] = text
    return out


def _parse_fps(rate: str) -> float:
    if not rate or rate in ("0/0", "N/A"):
        return 0.0
    num_s, sep, den_s = rate.partition("/")
    try:
        num = float(num_s)
        den = float(den_s) if sep else 1.0
        return round(num / den, 3) if den else 0.0
    except ValueError:
        return 0.0


def _hdr_label(stream: dict) -> str:
    transfer = str(stream.get("color_transfer") or "").lower()
    side = stream.get("side_data_list") or []
    if isinstance(side, list):
        for entry in side:
            if isinstance(entry, dict) and "dovi" in str(
                    entry.get("side_data_type") or "").lower():
                return "Dolby Vision"
    if transfer == "smpte2084":
        return "HDR10"
    if transfer == "arib-std-b67":
        return "HLG"
    return ""


def probe(path: str) -> MediaFacts:
    """Read container, stream, chapter, and tag facts for ``path``.

    Returns an empty :class:`MediaFacts` when ``path`` is unreadable or
    ``ffprobe`` is unavailable.
    """
    if not path or not os.path.isfile(path):
        return MediaFacts()
    try:
        size_bytes = os.path.getsize(path)
    except OSError:
        size_bytes = 0
    doc = mediaprobe.document(path, "-show_format", "-show_streams", "-show_chapters")
    if not doc:
        return MediaFacts(size_bytes=size_bytes)

    raw_fmt = doc.get("format")
    fmt: dict = raw_fmt if isinstance(raw_fmt, dict) else {}
    duration_s = formatting.awk_number(str(fmt.get("duration") or ""))
    bit_rate = formatting.awk_number(str(fmt.get("bit_rate") or ""))
    bitrate_kbps = int(bit_rate // 1000) if bit_rate > 0 else 0

    raw_tags = _lower_tags(fmt.get("tags"))
    kept_tags = tuple(
        (key, raw_tags[key][:200])
        for key in _USEFUL_TAGS
        if key in raw_tags
    )

    width = height = 0
    video_codec = hdr = ""
    fps = 0.0
    audio_tracks: list[StreamFact] = []
    subtitle_tracks: list[StreamFact] = []

    for stream in doc.get("streams") or ():
        if not isinstance(stream, dict):
            continue
        codec_type = str(stream.get("codec_type") or "")
        stags = _lower_tags(stream.get("tags"))
        disp = stream.get("disposition")
        disp = disp if isinstance(disp, dict) else {}
        if codec_type == "video" and not video_codec and not disp.get("attached_pic"):
            video_codec = str(stream.get("codec_name") or "")
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            hdr = _hdr_label(stream)
            fps = _parse_fps(str(stream.get("avg_frame_rate")
                                 or stream.get("r_frame_rate") or ""))
        elif codec_type in ("audio", "subtitle"):
            fact = StreamFact(
                kind=codec_type,
                codec=str(stream.get("codec_name") or ""),
                language=stags.get("language", ""),
                title=stags.get("title", "")[:120],
                channels=int(stream.get("channels") or 0),
                channel_layout=str(stream.get("channel_layout") or ""),
                default=bool(disp.get("default")),
                forced=bool(disp.get("forced")),
                commentary=bool(disp.get("comment")),
                visual_impaired=bool(disp.get("visual_impaired")),
                hearing_impaired=bool(disp.get("hearing_impaired")),
            )
            if codec_type == "audio":
                audio_tracks.append(fact)
            else:
                subtitle_tracks.append(fact)

    chapters = doc.get("chapters") or ()
    chapter_titles: list[str] = []
    chapter_count = 0
    if isinstance(chapters, list):
        chapter_count = len(chapters)
        for ch in chapters[:20]:
            if not isinstance(ch, dict):
                continue
            ctags = _lower_tags(ch.get("tags"))
            title = ctags.get("title", "")
            if title:
                chapter_titles.append(title[:100])

    return MediaFacts(
        duration_s=duration_s,
        size_bytes=size_bytes,
        width=width,
        height=height,
        video_codec=video_codec,
        hdr=hdr,
        fps=fps,
        bitrate_kbps=bitrate_kbps,
        audio_tracks=tuple(audio_tracks),
        subtitle_tracks=tuple(subtitle_tracks),
        chapter_titles=tuple(chapter_titles),
        chapter_count=chapter_count,
        tags=kept_tags,
    )


def format_for_prompt(facts: MediaFacts, *, include_streams: bool = True,
                      include_tags: bool = True,
                      include_chapters: bool = True) -> str:
    """Format ``facts`` as a compact, single- or multi-line summary for an LLM."""
    parts: list[str] = []
    if facts.duration_s > 0:
        parts.append("duration %s" % format_duration(facts.duration_s))
    if facts.width and facts.height:
        video = "%dx%d" % (facts.width, facts.height)
        if facts.video_codec:
            video += " " + facts.video_codec
        if facts.hdr:
            video += " " + facts.hdr
        if facts.fps:
            video += " %gfps" % facts.fps
        parts.append(video)
    if facts.bitrate_kbps:
        parts.append("%d kbps" % facts.bitrate_kbps)
    if facts.chapter_count:
        parts.append("%d chapter(s)" % facts.chapter_count)

    lines: list[str] = []
    if parts:
        lines.append("Media facts: " + ", ".join(parts))

    if include_streams and facts.audio_tracks:
        rendered = []
        for tr in facts.audio_tracks[:8]:
            bits = [b for b in (tr.language or "und", tr.codec,
                                tr.channel_layout or (
                                    "%dch" % tr.channels if tr.channels else ""))
                    if b]
            label = " ".join(bits)
            if tr.title:
                label += " (%s)" % tr.title
            rendered.append(label)
        lines.append("Audio tracks: " + "; ".join(rendered))

    if include_streams and facts.subtitle_tracks:
        rendered = []
        for tr in facts.subtitle_tracks[:8]:
            bits = [b for b in (tr.language or "und", tr.codec) if b]
            if tr.forced:
                bits.append("forced")
            if tr.hearing_impaired:
                bits.append("sdh")
            label = " ".join(bits)
            if tr.title:
                label += " (%s)" % tr.title
            rendered.append(label)
        lines.append("Subtitle tracks: " + "; ".join(rendered))

    if include_chapters and facts.chapter_titles:
        lines.append("Chapter titles: " + " | ".join(facts.chapter_titles[:10]))

    if include_tags and facts.tags:
        tag_bits = ["%s=%s" % (k, v) for k, v in facts.tags[:8]]
        lines.append("Container tags: " + "; ".join(tag_bits))

    return "\n".join(lines)


def probe_audio_tags(path: str) -> AudioTagFacts:
    """Read normalized audio metadata tags and MusicBrainz IDs from ``path``."""
    if not path or not os.path.isfile(path):
        return AudioTagFacts()
    doc = mediaprobe.document(path, "-show_format", "-show_streams")
    if not doc:
        return AudioTagFacts()
    raw_fmt = doc.get("format")
    fmt: dict = raw_fmt if isinstance(raw_fmt, dict) else {}
    duration_s = formatting.awk_number(str(fmt.get("duration") or ""))
    merged = _lower_tags(fmt.get("tags"))
    for stream in doc.get("streams") or ():
        if isinstance(stream, dict) and stream.get("codec_type") == "audio":
            for k, v in _lower_tags(stream.get("tags")).items():
                merged.setdefault(k, v)
            break

    def pick(field: str) -> str:
        for alias in _TAG_ALIASES[field]:
            if alias in merged:
                return merged[alias]
        return ""

    return AudioTagFacts(
        duration_s=duration_s,
        title=pick("title"),
        artist=pick("artist"),
        album_artist=pick("album_artist"),
        album=pick("album"),
        date=pick("date"),
        track=pick("track"),
        disc=pick("disc"),
        genre=pick("genre"),
        mb_release_id=valid_mbid(pick("mb_release_id")),
        mb_release_group_id=valid_mbid(pick("mb_release_group_id")),
        mb_artist_id=valid_mbid(pick("mb_artist_id")),
        barcode=pick("barcode"),
        catalog_number=pick("catalog_number"),
    )
