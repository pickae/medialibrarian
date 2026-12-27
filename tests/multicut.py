"""Matroska files that hold several cuts, for the tests.

:func:`write_skeleton` writes the container by hand, with chapters and no
tracks: enough for what reads the editions, on any host. :func:`build` makes a
playable file with the real tools.

Both hold the same two cuts of a fifteen-second film. "Extended" is the default
and plays the first twelve seconds. "Theatrical" leaves out the middle and
plays a piece of its own instead, which sits after the end of the other cut.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

WHOLE_SECONDS = 15.0
DEFAULT_SECONDS = 12.0
DEFAULT_NAMES = ("Harbour", "Crossing", "Landfall")
DEFAULT_STARTS = (0.0, 4.0, 8.0)

# (name, default, ordered, [(start, end, name)])
CUTS = (
    ("Extended", True, True,
     [(0, 4, "Harbour"), (4, 8, "Crossing"), (8, 12, "Landfall")]),
    ("Theatrical", False, True,
     [(0, 4, "Harbour"), (12, 15, "Short Crossing"), (8, 12, "Landfall")]),
)

# Two plain lists of chapters, as mkvmerge writes them when both of the files
# it combines have chapters: an ordinary file, which plays from end to end.
UNORDERED = tuple((name, default, False, chapters)
                  for name, default, _ordered, chapters in CUTS)


def _element(identifier: int, payload: bytes) -> bytes:
    raw = identifier.to_bytes((identifier.bit_length() + 7) // 8, "big")
    return raw + (len(payload) | 1 << 56).to_bytes(8, "big") + payload


def _number(identifier: int, value: int) -> bytes:
    return _element(identifier, value.to_bytes(8, "big"))


def container(*parts: bytes) -> bytes:
    """A Matroska whose segment holds ``parts``."""
    return _element(0x1A45DFA3, b"") + _element(0x18538067, b"".join(parts))


def cluster() -> bytes:
    return _element(0x1F43B675, bytes(64))


def index(target: int, position: int) -> bytes:
    """An index saying that ``target`` is at ``position`` in the segment."""
    return _element(0x114D9B74, _element(
        0x4DBB, _element(0x53AB, target.to_bytes(4, "big"))
        + _number(0x53AC, position)))


def chapters_element(cuts=CUTS) -> bytes:
    payload = b""
    for name, default, ordered, chapters in cuts:
        edition = _number(0x45DB, default) + _number(0x45DD, ordered)
        if name:
            edition += _element(0x4520, _element(0x4521, name.encode()))
        for chapter in chapters:
            start, end, *titles = chapter
            edition += _element(0xB6, b"".join([
                _number(0x91, round(start * 1e9)),
                _number(0x92, round(end * 1e9)),
                *(_element(0x80, _element(0x85, title.encode()))
                  for title in titles)]))
        payload += _element(0x45B9, edition)
    return _element(0x1043A770, payload)


def write_skeleton(path, cuts=CUTS, *, at_the_end: bool = True,
                   second_index: bool = False) -> str:
    """A Matroska at ``path`` holding ``cuts``: its chapters behind the
    footage, where only the index finds them, or in front of it. With
    ``second_index`` the first index names only a second one."""
    chapters = chapters_element(cuts) if cuts else b""
    footage = cluster()
    if not cuts:
        payload = footage
    elif at_the_end:
        size = len(index(0x1043A770, 0))
        behind = size + len(footage)
        if second_index:
            payload = (index(0x114D9B74, behind) + footage
                       + index(0x1043A770, behind + size) + chapters)
        else:
            payload = index(0x1043A770, behind) + footage + chapters
    else:
        payload = _element(0xEC, bytes(16)) + chapters + footage
    Path(path).write_bytes(container(payload))
    return str(path)


def _stamp(seconds: float) -> str:
    return "00:00:%012.9f" % seconds


def editions_xml(cuts=CUTS) -> str:
    rows = ['<?xml version="1.0"?>', "<Chapters>"]
    for number, (name, default, ordered, chapters) in enumerate(cuts, 1):
        rows.append("<EditionEntry><EditionUID>%d</EditionUID>"
                    "<EditionFlagDefault>%d</EditionFlagDefault>"
                    "<EditionFlagOrdered>%d</EditionFlagOrdered>"
                    "<EditionDisplay><EditionString>%s</EditionString>"
                    "</EditionDisplay>" % (number, default, ordered, name))
        for start, end, title in chapters:
            rows.append("<ChapterAtom><ChapterTimeStart>%s</ChapterTimeStart>"
                        "<ChapterTimeEnd>%s</ChapterTimeEnd><ChapterDisplay>"
                        "<ChapterString>%s</ChapterString></ChapterDisplay>"
                        "</ChapterAtom>" % (_stamp(start), _stamp(end), title))
        rows.append("</EditionEntry>")
    return "\n".join([*rows, "</Chapters>"])


def build(path, cuts=CUTS, *, codec=("-c:v", "libx264", "-g", "24")) -> str:
    """A playable file at ``path``: a test picture, a German and an English
    soundtrack, a subtitle, ``cuts``, and the tag naming the second cut."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    work = path.parent.parent / (path.stem + "-parts")
    work.mkdir(exist_ok=True)
    clip, srt = work / "clip.mkv", work / "clip.srt"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24:d=%g" % WHOLE_SECONDS,
         "-f", "lavfi", "-i", "sine=f=440:d=%g" % WHOLE_SECONDS,
         "-f", "lavfi", "-i", "sine=f=660:d=%g" % WHOLE_SECONDS,
         "-map", "0", "-map", "1", "-map", "2", *codec, "-c:a", "flac",
         str(clip)], check=True, stdin=subprocess.DEVNULL)
    srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nline 1\n")
    (work / "editions.xml").write_text(editions_xml(cuts), encoding="utf-8")
    (work / "tags.xml").write_text(
        '<?xml version="1.0"?><Tags><Tag><Targets><TargetTypeValue>50'
        "</TargetTypeValue><EditionUID>2</EditionUID></Targets><Simple>"
        "<Name>TITLE</Name><String>Theatrical</String></Simple></Tag></Tags>")
    subprocess.run(
        ["mkvmerge", "-q", "-o", str(path), "--chapters",
         str(work / "editions.xml"), "--global-tags", str(work / "tags.xml"),
         "--language", "1:de", "--track-name", "1:Deutsch",
         "--language", "2:en", "--track-name", "2:English",
         str(clip), "--language", "0:en", str(srt)], check=True)
    return str(path)
