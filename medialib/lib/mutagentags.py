"""The tags ffmpeg cannot write: cover art and chapters in a Vorbis comment.

ffmpeg has no way to write a FLAC picture block or a METADATA_BLOCK_PICTURE
comment, and neither FLAC nor Ogg/Opus has a Matroska-style chapter container, so
chapters go in as the de-facto OGM convention::

    CHAPTER01=00:00:00.000
    CHAPTER01NAME=Intro

Both containers carry Vorbis comments, so the handling is identical either way and
only the loader differs by extension.

MP4 is the third container, and it is only half here. Its cover art is a native
``covr`` atom, which mutagen writes as readily as the other two - but MP4 has no
Vorbis comments and no place to put a CHAPTERnn row, so chapters into an .m4a are
not a tag at all: they are a chapter TRACK, and ffmpeg writes those. That half
lives in :mod:`medialib.lib.chapters`, beside the m4b path that writes one the
same way.

**Every function here answers with a process-style status: 0 for done, non-zero
for failed**, because a corrupt file is one file failed and reported, where a
raise would take the whole run down.

``mutagen`` is imported inside the functions rather than at the top, so a host
without it can still import this package and run everything that does not write a
tag - which is also where the preflight (``tooldeps.require_python_module``) puts
its error message.
"""

from __future__ import annotations

import base64
import os
import sys
from collections.abc import Mapping, Sequence

__all__ = ["BOOK_TAG_FIELDS", "CLASSICAL_TAG_FIELDS", "COVER_SUFFIXES", "VORBIS_SUFFIXES",
           "MP4_SUFFIXES", "MUSIC_TAG_FIELDS", "add_tags", "embed_chapters", "embed_cover",
           "fill_book_tags", "has_tag", "read_book_tags", "remove_cover",
           "set_tag", "tag"]

# The containers whose metadata is MP4's rather than a Vorbis comment's: a cover
# is a `covr` atom, and chapters are a track this module cannot write at all.
# One definition, because both halves of that split have to agree about which
# files they are talking about - :mod:`medialib.lib.chapters` reads it for the
# other half.
MP4_SUFFIXES = (".m4a", ".m4b", ".mp4")

VORBIS_SUFFIXES = (".opus", ".flac", ".ogg", ".oga")
MP3_SUFFIXES = (".mp3", ".mpga")
# What :func:`embed_cover` can put a cover in.
COVER_SUFFIXES = (*MP4_SUFFIXES, *VORBIS_SUFFIXES, *MP3_SUFFIXES)

# The canonical audiobook tag fields :func:`read_book_tags` and
# :func:`fill_book_tags` know how to read and write across Vorbis, MP4 and MP3.
BOOK_TAG_FIELDS = ("title", "author", "narrator", "series", "series_index",
                   "year", "language", "abridged")

# Vorbis comment mapping: canonical field -> (write key, existing-check keys).
_VORBIS_BOOK_TAGS: dict[str, tuple[str, tuple[str, ...]]] = {
    "title": ("TITLE", ("TITLE",)),
    "author": ("ARTIST", ("ARTIST", "AUTHOR")),
    "narrator": ("NARRATOR", ("NARRATOR",)),
    "series": ("SERIES", ("SERIES", "MOVEMENTNAME")),
    "series_index": ("SERIES-PART", ("SERIES-PART", "SERIES_INDEX", "MOVEMENT")),
    "year": ("DATE", ("DATE", "YEAR")),
    "language": ("LANGUAGE", ("LANGUAGE",)),
    "abridged": ("ABRIDGED", ("ABRIDGED",)),
}

# MP4 atom mapping: canonical field -> (write key, is_freeform, existing-check keys).
_MP4_BOOK_TAGS: dict[str, tuple[str, bool, tuple[str, ...]]] = {
    "title": ("\xa9nam", False, ("\xa9nam",)),
    "author": ("\xa9ART", False, ("\xa9ART",)),
    "narrator": ("\xa9nrt", False, ("\xa9nrt", "----:com.apple.iTunes:NARRATOR")),
    "series": ("----:com.apple.iTunes:SERIES", True,
               ("----:com.apple.iTunes:SERIES", "\xa9mvn")),
    "series_index": ("----:com.apple.iTunes:SERIES-PART", True,
                     ("----:com.apple.iTunes:SERIES-PART",
                      "----:com.apple.iTunes:SERIES_INDEX")),
    "year": ("\xa9day", False, ("\xa9day",)),
    "language": ("----:com.apple.iTunes:LANGUAGE", True,
                 ("----:com.apple.iTunes:LANGUAGE",)),
    "abridged": ("----:com.apple.iTunes:ABRIDGED", True,
                 ("----:com.apple.iTunes:ABRIDGED",)),
}

# ID3 mapping: canonical field -> (frame_id_or_txxx_desc, is_txxx, frame_checks, txxx_descs).
_MP3_BOOK_TAGS: dict[str, tuple[str, bool, tuple[str, ...], tuple[str, ...]]] = {
    "title": ("TIT2", False, ("TIT2",), ()),
    "author": ("TPE1", False, ("TPE1",), ()),
    "narrator": ("NARRATOR", True, (), ("narrator",)),
    "series": ("SERIES", True, ("MVNM",), ("series",)),
    "series_index": ("SERIES-PART", True, ("MVIN",), ("series-part", "series_index")),
    "year": ("TDRC", False, ("TDRC", "TYER"), ()),
    "language": ("TLAN", False, ("TLAN",), ()),
    "abridged": ("ABRIDGED", True, (), ("abridged",)),
}

# The canonical music tag fields, for a joined album: a classical one keeps
# its composer, work, soloist, conductor and orchestra apart, the way the
# classical catalogues and players do.
MUSIC_TAG_FIELDS = ("title", "album", "artist", "album_artist", "year",
                    "genre", "label")
CLASSICAL_TAG_FIELDS = ("title", "album", "composer", "work", "artist",
                        "album_artist", "performer", "conductor", "ensemble",
                        "year", "genre", "label")

_VORBIS_BOOK_TAGS.update({
    "album": ("ALBUM", ("ALBUM",)),
    "artist": ("ARTIST", ("ARTIST",)),
    "album_artist": ("ALBUMARTIST", ("ALBUMARTIST", "ALBUM_ARTIST",
                                     "ALBUM ARTIST")),
    "composer": ("COMPOSER", ("COMPOSER",)),
    "work": ("WORK", ("WORK",)),
    "performer": ("PERFORMER", ("PERFORMER",)),
    "conductor": ("CONDUCTOR", ("CONDUCTOR",)),
    "ensemble": ("ENSEMBLE", ("ENSEMBLE", "ORCHESTRA")),
    "genre": ("GENRE", ("GENRE",)),
    "label": ("LABEL", ("LABEL", "ORGANIZATION", "PUBLISHER")),
})
_MP4_BOOK_TAGS.update({
    "album": ("\xa9alb", False, ("\xa9alb",)),
    "artist": ("\xa9ART", False, ("\xa9ART",)),
    "album_artist": ("aART", False, ("aART",)),
    "composer": ("\xa9wrt", False, ("\xa9wrt",)),
    "work": ("\xa9wrk", False, ("\xa9wrk",)),
    "performer": ("----:com.apple.iTunes:PERFORMER", True,
                  ("----:com.apple.iTunes:PERFORMER",)),
    "conductor": ("----:com.apple.iTunes:CONDUCTOR", True,
                  ("----:com.apple.iTunes:CONDUCTOR",)),
    "ensemble": ("----:com.apple.iTunes:ENSEMBLE", True,
                 ("----:com.apple.iTunes:ENSEMBLE",
                  "----:com.apple.iTunes:ORCHESTRA")),
    "genre": ("\xa9gen", False, ("\xa9gen",)),
    "label": ("----:com.apple.iTunes:LABEL", True,
              ("----:com.apple.iTunes:LABEL",)),
})
_MP3_BOOK_TAGS.update({
    "album": ("TALB", False, ("TALB",), ()),
    "artist": ("TPE1", False, ("TPE1",), ()),
    "album_artist": ("TPE2", False, ("TPE2",), ()),
    "composer": ("TCOM", False, ("TCOM",), ()),
    "work": ("WORK", True, (), ("work",)),
    "performer": ("PERFORMER", True, (), ("performer",)),
    "conductor": ("TPE3", False, ("TPE3",), ()),
    "ensemble": ("ENSEMBLE", True, (), ("ensemble", "orchestra")),
    "genre": ("TCON", False, ("TCON",), ()),
    "label": ("TPUB", False, ("TPUB",), ()),
})

# Named here because the refusal below tells the reader how to override it.
FORCE_FLAG = "--force"


def _picture(cover: str):
    from mutagen.flac import Picture

    picture = Picture()
    picture.mime = "image/jpeg"
    with open(cover, "rb") as handle:
        picture.data = handle.read()
    picture.type = 3  # front cover
    return picture


def embed_cover(audio: str, cover: str) -> int:
    """Put <cover> in <audio>, replacing whatever cover is there.

    FLAC keeps a picture in a native PICTURE block, and the existing ones are
    cleared first so a rerun replaces rather than accumulates. Opus carries the
    same structure base64-encoded in a METADATA_BLOCK_PICTURE comment. MP4 keeps
    neither: a `covr` atom holds the JPEG bytes on their own, with no picture
    structure around them. An MP3 keeps it in an ID3 APIC frame, and an .ogg
    whichever codec it holds the way Opus does.
    """
    try:
        if audio.lower().endswith(MP3_SUFFIXES):
            from mutagen.id3 import APIC, ID3, ID3NoHeaderError

            try:
                id3 = ID3(audio)
            except ID3NoHeaderError:
                id3 = ID3()
            with open(cover, "rb") as image:
                data = image.read()
            id3.delall("APIC")
            id3.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover",
                         data=data))
            id3.save(audio)
            return 0

        if audio.lower().endswith(MP4_SUFFIXES):
            from mutagen.mp4 import MP4, MP4Cover

            mp4 = MP4(audio)
            with open(cover, "rb") as image:
                data = image.read()
            # Assigned rather than appended, so a rerun replaces the cover the
            # way the other two branches do instead of stacking a second one.
            mp4["covr"] = [MP4Cover(data, imageformat=MP4Cover.FORMAT_JPEG)]
            mp4.save()
            return 0

        picture = _picture(cover)
        if audio.lower().endswith(".flac"):
            from mutagen.flac import FLAC

            handle = FLAC(audio)
            handle.clear_pictures()
            handle.add_picture(picture)
            handle.save()
            return 0

        opus = _open(audio)
        # Through the file rather than through `.tags`, which mutagen types as
        # optional - the same mapping the line below and `embed_chapters` already
        # use, and it answers "no picture" for a file with no tags at all rather
        # than raising on the membership test.
        if "METADATA_BLOCK_PICTURE" in opus:
            del opus["METADATA_BLOCK_PICTURE"]
        opus["METADATA_BLOCK_PICTURE"] = base64.b64encode(
            picture.write()).decode("ascii")
        opus.save()
        return 0
    except Exception:
        return 1


def remove_cover(audio: str) -> int:
    """Take every cover out of <audio>, wherever :func:`embed_cover` would
    have put one: the ID3 APIC frames, the MP4 `covr` atom, the FLAC
    PICTURE blocks, or the METADATA_BLOCK_PICTURE comment."""
    try:
        if audio.lower().endswith(MP3_SUFFIXES):
            from mutagen.id3 import ID3, ID3NoHeaderError

            try:
                id3 = ID3(audio)
            except ID3NoHeaderError:
                return 0
            id3.delall("APIC")
            id3.save(audio)
            return 0

        if audio.lower().endswith(MP4_SUFFIXES):
            from mutagen.mp4 import MP4

            mp4 = MP4(audio)
            if mp4.tags is not None and "covr" in mp4.tags:
                del mp4.tags["covr"]
                mp4.save()
            return 0

        if audio.lower().endswith(".flac"):
            from mutagen.flac import FLAC

            handle = FLAC(audio)
            handle.clear_pictures()
            if "METADATA_BLOCK_PICTURE" in handle:
                del handle["METADATA_BLOCK_PICTURE"]
            handle.save()
            return 0

        opus = _open(audio)
        if "METADATA_BLOCK_PICTURE" in opus:
            del opus["METADATA_BLOCK_PICTURE"]
            opus.save()
        return 0
    except Exception:
        return 1


def _open(audio: str):
    if audio.lower().endswith(".opus"):
        from mutagen.oggopus import OggOpus

        return OggOpus(audio)
    if audio.lower().endswith((".ogg", ".oga")):
        # An .ogg may hold Vorbis, Opus or FLAC: mutagen reads which.
        import mutagen

        handle = mutagen.File(audio)
        if handle is None:
            raise ValueError("not an Ogg file mutagen reads: %s" % audio)
        return handle
    from mutagen.flac import FLAC

    return FLAC(audio)


def has_tag(audio: str, name: str) -> bool:
    """Whether an Opus or FLAC file holds this Vorbis comment, non-empty."""
    try:
        return any(value.strip() for value in _open(audio).get(name) or [])
    except Exception:
        return False


def tag(audio: str, name: str) -> str:
    """This Vorbis comment of an Opus or FLAC file, "" where it has none."""
    try:
        return "\n".join(_open(audio).get(name) or [])
    except Exception:
        return ""


def set_tag(audio: str, name: str, value: str) -> int:
    """One Vorbis comment of an Opus or FLAC file set to ``value``, replacing
    whatever it held."""
    try:
        handle = _open(audio)
        handle[name] = value
        handle.save()
        return 0
    except Exception:
        return 1


def _vorbis_read_field(handle, check_keys: tuple[str, ...]) -> str:
    for key in check_keys:
        for entry in handle.get(key) or ():
            text = str(entry).strip()
            if text:
                return text
    return ""


def _mp4_text(values) -> str:
    for item in values or ():
        text = item.decode("utf-8", "replace") if isinstance(item, bytes) else str(item)
        text = text.strip()
        if text:
            return text
    return ""


def _mp4_read_field(handle, check_keys: tuple[str, ...]) -> str:
    lower_map = {str(k).lower(): k for k in handle}
    for key in check_keys:
        found_key = key if key in handle else lower_map.get(key.lower())
        if found_key is not None:
            text = _mp4_text(handle.get(found_key))
            if text:
                return text
    return ""


def _mp3_read_field(tags, frame_checks: tuple[str, ...],
                    txxx_descs: tuple[str, ...]) -> str:
    if tags is None:
        return ""
    for frame_id in frame_checks:
        for frame in tags.getall(frame_id):
            for entry in getattr(frame, "text", ()) or ():
                text = str(entry).strip()
                if text:
                    return text
    if txxx_descs:
        for frame in tags.getall("TXXX"):
            if str(getattr(frame, "desc", "")).strip().lower() in txxx_descs:
                for entry in getattr(frame, "text", ()) or ():
                    text = str(entry).strip()
                    if text:
                        return text
    return ""


def read_book_tags(audio: str,
                   fields: Sequence[str] = BOOK_TAG_FIELDS) -> dict[str, str]:
    """The non-empty canonical tags among ``fields`` already carried by
    ``audio`` (:data:`BOOK_TAG_FIELDS` unless given, or
    :data:`MUSIC_TAG_FIELDS` / :data:`CLASSICAL_TAG_FIELDS`). Empty dict for
    an unreadable or unsupported file."""
    lower = audio.lower()
    try:
        if lower.endswith(VORBIS_SUFFIXES):
            handle = _open(audio)
            return {field: value for field in fields
                    if (value := _vorbis_read_field(
                        handle, _VORBIS_BOOK_TAGS[field][1]))}
        if lower.endswith(MP4_SUFFIXES):
            from mutagen.mp4 import MP4

            mp4 = MP4(audio)
            return {field: value for field in fields
                    if (value := _mp4_read_field(
                        mp4, _MP4_BOOK_TAGS[field][2]))}
        if lower.endswith(".mp3"):
            from mutagen.mp3 import MP3

            mp3 = MP3(audio)
            return {field: value for field in fields
                    if (value := _mp3_read_field(
                        mp3.tags, _MP3_BOOK_TAGS[field][2],
                        _MP3_BOOK_TAGS[field][3]))}
    except Exception:
        return {}
    return {}


def fill_book_tags(audio: str, tags: Mapping[str, str],
                   written: list[str] | None = None,
                   fields: Sequence[str] = BOOK_TAG_FIELDS) -> int:
    """Write any canonical audiobook tag in ``tags`` whose slot in ``audio`` is
    currently empty, leaving every non-empty tag untouched.

    Supports Opus, FLAC, Ogg, M4A/M4B/MP4 and MP3. Appends the canonical names
    actually written to ``written`` when given. Returns 0 on success (including
    when nothing needed writing), 1 on error or unsupported container."""
    lower = audio.lower()
    added: list[str] = []
    try:
        if lower.endswith(VORBIS_SUFFIXES):
            handle = _open(audio)
            for field in fields:
                value = str(tags.get(field) or "").strip()
                if not value:
                    continue
                write_key, check_keys = _VORBIS_BOOK_TAGS[field]
                if _vorbis_read_field(handle, check_keys):
                    continue
                handle[write_key] = value
                added.append(field)
            if added:
                handle.save()
        elif lower.endswith(MP4_SUFFIXES):
            from mutagen.mp4 import MP4, MP4FreeForm

            mp4 = MP4(audio)
            if mp4.tags is None:
                mp4.add_tags()
            for field in fields:
                value = str(tags.get(field) or "").strip()
                if not value:
                    continue
                write_key, is_freeform, check_keys = _MP4_BOOK_TAGS[field]
                if _mp4_read_field(mp4, check_keys):
                    continue
                if is_freeform:
                    mp4[write_key] = [MP4FreeForm(value.encode("utf-8"))]
                else:
                    mp4[write_key] = [value]
                added.append(field)
            if added:
                mp4.save()
        elif lower.endswith(".mp3"):
            from mutagen.id3 import (
                TALB,
                TCOM,
                TCON,
                TDRC,
                TIT2,
                TLAN,
                TPE1,
                TPE2,
                TPE3,
                TPUB,
                TXXX,
            )
            from mutagen.mp3 import MP3

            frames = {"TIT2": TIT2, "TPE1": TPE1, "TDRC": TDRC, "TLAN": TLAN,
                      "TALB": TALB, "TPE2": TPE2, "TPE3": TPE3, "TCOM": TCOM,
                      "TCON": TCON, "TPUB": TPUB}
            mp3 = MP3(audio)
            for field in fields:
                value = str(tags.get(field) or "").strip()
                if not value:
                    continue
                target_id, is_txxx, frame_checks, txxx_descs = _MP3_BOOK_TAGS[field]
                if _mp3_read_field(mp3.tags, frame_checks, txxx_descs):
                    continue
                if mp3.tags is None:
                    mp3.add_tags()
                id3 = mp3.tags
                if id3 is None:
                    return 1
                if is_txxx:
                    id3.add(TXXX(encoding=3, desc=target_id, text=[value]))
                else:
                    id3.add(frames[target_id](encoding=3, text=[value]))
                added.append(field)
            if added:
                mp3.save()
        else:
            return 1
    except Exception:
        return 1
    if written is not None:
        written.extend(added)
    return 0


# ffprobe's names for the tags that have a place of their own, per container.
# Every other one goes in under its own name.
_VORBIS_NAMES = {"album_artist": "ALBUMARTIST", "track": "TRACKNUMBER",
                 "disc": "DISCNUMBER", "comment": "DESCRIPTION"}
_MP4_ATOMS = {"title": "\xa9nam", "artist": "\xa9ART", "album_artist": "aART",
              "album": "\xa9alb", "composer": "\xa9wrt", "date": "\xa9day",
              "genre": "\xa9gen", "comment": "\xa9cmt", "copyright": "cprt",
              "description": "desc", "synopsis": "ldes", "grouping": "\xa9grp",
              "lyrics": "\xa9lyr", "show": "tvsh", "sort_name": "sonm",
              "sort_artist": "soar", "sort_album": "soal",
              "sort_album_artist": "soaa", "sort_composer": "soco"}
_MP4_COUNTS = {"track": "trkn", "disc": "disk"}
_MP3_FRAMES = {"title": "TIT2", "artist": "TPE1", "album_artist": "TPE2",
               "album": "TALB", "composer": "TCOM", "date": "TDRC",
               "genre": "TCON", "copyright": "TCOP", "publisher": "TPUB",
               "language": "TLAN", "performer": "TPE3", "encoded_by": "TENC",
               "grouping": "TIT1", "track": "TRCK", "disc": "TPOS",
               "title-sort": "TSOT", "artist-sort": "TSOP", "album-sort": "TSOA"}


def _count(text: str) -> tuple[int, int] | None:
    """"3/12" as (3, 12), and None for what is no count."""
    number, _, total = text.partition("/")
    try:
        pair = int(number), int(total or 0)
    except ValueError:
        return None
    return pair if all(0 <= part < 65536 for part in pair) else None


def add_tags(audio: str, tags: Mapping[str, str]) -> int:
    """Write ``tags``, by ffprobe's names in lower case, into an Opus, FLAC, Ogg,
    MP4 or MP3 file, each over what it held under that name."""
    lower = audio.lower()
    try:
        if lower.endswith(VORBIS_SUFFIXES):
            handle = _open(audio)
            for name, text in tags.items():
                handle[_VORBIS_NAMES.get(name, name.upper())] = text
            handle.save()
        elif lower.endswith(MP4_SUFFIXES):
            from mutagen.mp4 import MP4, MP4FreeForm

            mp4 = MP4(audio)
            if mp4.tags is None:
                mp4.add_tags()
            for name, text in tags.items():
                count = _count(text) if name in _MP4_COUNTS else None
                if count:
                    mp4[_MP4_COUNTS[name]] = [count]
                elif name in _MP4_ATOMS:
                    mp4[_MP4_ATOMS[name]] = [text]
                else:
                    mp4["----:com.apple.iTunes:" + name.upper()] = [
                        MP4FreeForm(text.encode("utf-8"))]
            mp4.save()
        elif lower.endswith(MP3_SUFFIXES):
            from mutagen import id3
            from mutagen.mp3 import MP3

            mp3 = MP3(audio)
            if mp3.tags is None:
                mp3.add_tags()
            frames = mp3.tags
            if frames is None:
                return 1
            for name, text in tags.items():
                if name == "comment":
                    frames.add(id3.COMM(encoding=3, lang="und", desc="", text=[text]))
                elif name in _MP3_FRAMES:
                    frames.add(getattr(id3, _MP3_FRAMES[name])(
                        encoding=3, text=[text]))
                else:
                    frames.add(id3.TXXX(encoding=3, desc=name.upper(), text=[text]))
            mp3.save()
        else:
            return 1
    except Exception:
        return 1
    return 0


def _chapter_keys(handle) -> list[str]:
    # A snapshot, not a view: the caller deletes through it.
    keys = list(handle.keys())
    return [key for key in keys if key.upper().startswith("CHAPTER")]


def chapter_tags(audio: str) -> list[tuple[str, str]]:
    """The chapter tags a Vorbis-comment file holds, as (name, value) pairs;
    empty for a file that cannot be read."""
    try:
        handle = _open(audio)
        return [(key, str(handle[key][0])) for key in _chapter_keys(handle)
                if handle[key]]
    except Exception:
        return []


def _chapter_fields(chapter_file: str) -> list[tuple[str, str]]:
    fields = []
    with open(chapter_file, encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n").rstrip("\r")
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key:
                fields.append((key, value))
    return fields


def embed_chapters(audio: str, chapter_file: str, title: str = "",
                   force: bool = False, error=None) -> int:
    """Write <chapter_file>'s CHAPTER lines into <audio>, and the title with them.

    Chapters already in the file are KEPT, so marks placed by hand survive a
    rerun, and ``force`` makes the chapter file the whole truth instead. The
    title is written either way.

    <chapter_file> may be empty, or ``/dev/null``, when there are no chapters:
    only the title is then written.

    **Keeping is not a failure.** The status is 0 whether the chapters were
    written or the existing ones won. Only an error is non-zero.
    """
    error = error if error is not None else sys.stderr
    try:
        handle = _open(audio)
        existing = _chapter_keys(handle)
        if existing and not force:
            kept = len([k for k in existing if not k.upper().endswith("NAME")])
            error.write("kept the %d chapter(s) already in %s (pass %s to "
                        "replace them)\n" % (kept, audio, FORCE_FLAG))
            if title:
                handle["TITLE"] = title
                handle.save()
            return 0

        for key in existing:
            del handle[key]
        if chapter_file and os.path.exists(chapter_file):
            for key, value in _chapter_fields(chapter_file):
                # Vorbis-comment names are conventionally upper case, and the
                # CHAPTER convention relies on the exact CHAPTERnn /
                # CHAPTERnnNAME spelling the chapter file already carries.
                handle[key] = value
        if title:
            handle["TITLE"] = title
        handle.save()
        return 0
    except Exception:
        return 1
