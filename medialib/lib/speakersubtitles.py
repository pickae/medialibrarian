"""A subtitle that tells its speakers apart, written two ways.

The transcription labels every line with the voice heard over it
(``[SPEAKER_00]: ...``, see :mod:`aispeakernames`). From that one transcript
come:

- an ASS subtitle, with each speaker's name in a smaller, faded grey line
  above what they say - :func:`ass_text`;
- the same cues as plain SubRip with the labels taken off - :func:`plain_text`
  - for the players and devices that show no ASS, or show it badly.

Both are written beside each other under one name, ``<stem>.<xx>.ass`` and
``<stem>.<xx>.srt`` (:func:`ass_path`), and wherever the ``.srt`` goes - muxed
in, renamed, carried over, thrown away - its ``.ass`` goes with it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from medialib.lib import aispeakernames, cuetimes

__all__ = [
    "ASS_EXTENSION",
    "TRANSCRIPT_EXTENSIONS",
    "PLAY_RES",
    "TEXT_SIZE",
    "NAME_SIZE",
    "NAME_COLOUR",
    "ass_path",
    "is_transcript_name",
    "form_of_path",
    "form_of_codec",
    "cues",
    "plain_text",
    "ass_text",
    "write_speaker_copies",
]

ASS_EXTENSION = ".ass"

# Every extension a commentary transcript is written under: the plain one,
# then the one with its speakers.
TRANSCRIPT_EXTENSIONS = (".srt", ASS_EXTENSION)

# The canvas the sizes below are measured on; a player scales it to the
# picture, so 1080 lines is no claim about the film.
PLAY_RES = (1920, 1080)

# What is said, and the speaker's name above it: smaller, and a faded grey
# that reads as a caption to the line rather than part of it. ASS colours are
# &HAABBGGRR, AA the transparency (00 opaque, FF invisible).
TEXT_SIZE = 64
NAME_SIZE = 42
NAME_COLOUR = "&H60C8C8C8"

_STYLE_FORMAT = ("Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                 "OutlineColour, BackColour, Bold, Italic, Underline, "
                 "StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, "
                 "Outline, Shadow, Alignment, MarginL, MarginR, MarginV, "
                 "Encoding")

_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: None

[V4+ Styles]
Format: {style_format}
Style: Default,Arial,{text_size},&H00FFFFFF,&H000000FF,&H00000000,\
&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,120,120,60,1
Style: Speaker,Arial,{name_size},{name_colour},&H000000FF,&H90000000,\
&HA0000000,0,0,0,0,100,100,0,0,1,2,0,2,120,120,60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_path(srt: str) -> str:
    """The ASS copy with speakers that stands beside the plain ``srt``."""
    stem = srt[:-len(".srt")] if srt.lower().endswith(".srt") else srt
    return stem + ASS_EXTENSION


def is_transcript_name(name: str) -> bool:
    """Whether a file name ends the way a commentary transcript's does."""
    return name.lower().endswith(TRANSCRIPT_EXTENSIONS)


def form_of_path(path: str) -> str:
    """``"ass"`` for a transcript with its speakers, ``"srt"`` otherwise."""
    return "ass" if path.lower().endswith(ASS_EXTENSION) else "srt"


def form_of_codec(codec: str) -> str:
    """:func:`form_of_path` for a subtitle track, by its codec in either
    spelling: mkvmerge's codec_id ("S_TEXT/ASS") or ffprobe's name
    ("ass")."""
    folded = (codec or "").lower()
    return "ass" if folded.endswith(("/ass", "/ssa")) \
        or folded in ("ass", "ssa") else "srt"


def cues(text: str) -> list[tuple[int, int, str]]:
    """Every cue of a SubRip transcript as (start ms, end ms, text)."""
    found = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        lines = block.strip("\n").split("\n")
        for at, line in enumerate(lines):
            timing = cuetimes.CUE_TIMING.search(line)
            if timing:
                groups = timing.groups()
                words = "\n".join(lines[at + 1:]).strip()
                if words:
                    found.append((cuetimes.ms(*groups[:4]),
                                  cuetimes.ms(*groups[4:]), words))
                break
    return found


def plain_text(text: str) -> str:
    """The transcript with every speaker label taken off."""
    return aispeakernames.LABEL.sub("", text)


def _stamp(milliseconds: int) -> str:
    """``H:MM:SS.cc``, as an ASS event writes its times."""
    centiseconds = max(milliseconds, 0) // 10
    return "%d:%02d:%02d.%02d" % (centiseconds // 360000,
                                  centiseconds // 6000 % 60,
                                  centiseconds // 100 % 60,
                                  centiseconds % 100)


def _said(words: str) -> str:
    """Words as an ASS event carries them: its line breaks ``\\N``, and the
    braces and backslashes that would start an override turned into their
    look-alikes."""
    words = (words.replace("\\", "⧵").replace("{", "(")
             .replace("}", ")"))
    return "\\N".join(line.strip() for line in words.strip().split("\n")
                      if line.strip())


def _event_text(words: str, called: Mapping[str, str]) -> str:
    """One cue's ASS text: each speaker's part under the speaker's name."""
    parts = []
    pieces = aispeakernames.LABEL.split(words)
    # split() alternates: what comes before the first label, then a label and
    # the words after it, for every label in the cue.
    if pieces[0].strip():
        parts.append(_said(pieces[0]))
    for label, spoken in zip(pieces[1::2], pieces[2::2], strict=True):
        if not spoken.strip():
            continue
        name = _said(called.get(label, "")).replace("\\N", " ")
        said = _said(spoken)
        parts.append("{\\rSpeaker}%s{\\r}\\N%s" % (name, said) if name
                     else said)
    return "\\N".join(parts)


def ass_text(text: str, called: Mapping[str, str]) -> str:
    """The labelled SubRip ``text`` as an ASS subtitle, each speaker's name
    from ``called`` (by label) above what they say."""
    lines = [_HEADER.format(
        width=PLAY_RES[0], height=PLAY_RES[1], style_format=_STYLE_FORMAT,
        text_size=TEXT_SIZE, name_size=NAME_SIZE, name_colour=NAME_COLOUR)]
    for start, end, words in cues(text):
        event = _event_text(words, called)
        if event:
            lines.append("Dialogue: 0,%s,%s,Default,,0,0,0,,%s\n"
                         % (_stamp(start), _stamp(end), event))
    return "".join(lines)


def _write(path: str, text: str) -> None:
    """``text`` in place of the file at ``path``, whole or not at all."""
    staged = path + ".part"
    with open(staged, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(staged, path)


def write_speaker_copies(srt: str, called: Mapping[str, str]) -> bool:
    """The labelled transcript at ``srt`` written two ways: its ASS copy
    with the speakers' names (:func:`ass_path`), and itself, in place, as
    plain SubRip without them.

    Where ``called`` gives every voice the same name - or there is a single
    voice - the names would say nothing, and only the plain one is written.
    Whether the ASS copy was written.
    """
    try:
        with open(srt, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return False
    heard = aispeakernames.labels(text)
    named = len({called.get(label, label) for label in heard}) > 1
    if named:
        _write(ass_path(srt), ass_text(text, called))
    if heard:
        _write(srt, plain_text(text))
    return named
