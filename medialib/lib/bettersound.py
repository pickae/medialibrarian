"""Whether a soundtrack of a library's copy of a film is better than what the
copy being ingested has in the same language, and what to do about it.

An improved copy has two places for a soundtrack in each language, and a track
competes only with its own kind:

- the MAIN one: lossless sound converted to Opus or FLAC, DTS, AAC. More
  channels are better, then a lossless source over a lossy one;
- the SURROUND one: AC-3 and E-AC-3 from 5.1 up, for the receivers that take
  nothing else, by the ladder of :mod:`medialib.lib.objectaudio`.

Tracks are weighed as they will be once the film is improved, not as they are:
converted, a lossless track loses its Atmos or DTS:X objects, so an E-AC-3 track
beside it can be the only one that has them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from medialib.lib import languages, objectaudio
from medialib.lib.plexcompare import Audio

__all__ = ["ADD", "REPLACE", "Better", "decide", "describe", "finished"]

ADD, REPLACE = "add", "replace"

_CODECS = {"A_EAC3": "E-AC-3", "A_AC3": "AC-3", "A_TRUEHD": "TrueHD",
           "A_DTS": "DTS", "A_AAC": "AAC", "A_OPUS": "Opus", "A_FLAC": "FLAC",
           "A_PCM": "PCM", "A_VORBIS": "Vorbis", "A_MPEG/L3": "MP3"}


class Better(NamedTuple):
    """A soundtrack of the library's copy worth having: to ``add``, or to
    ``replace`` the film's own ``over`` with, and ``why`` in words."""

    track: Audio
    action: str
    over: Audio | None
    why: str


# Whether two tracks, the film's and the library's, are one recording: None
# where that cannot be told.
Recording = Callable[[Audio, Audio], "bool | None"]


def decide(mine: tuple, theirs: tuple, same: Recording,
           keep_audio: bool = False, replace: bool = True) -> list:
    """What of ``theirs``, the soundtracks of the library's copy, is worth
    having beside or in place of ``mine``, in the languages both have. With
    ``keep_audio`` nothing is converted, so lossless tracks keep their objects;
    without ``replace`` a better track is only ever added."""
    found = []
    spoken = {_language(track) for track in mine}
    for language in sorted({_language(track) for track in theirs} & spoken):
        own = [track for track in mine if _language(track) == language]
        for place in (_MAIN, _SURROUND):
            offered = [track for track in theirs if _language(track) == language
                       and _place(track) is place and not _padded(track)]
            if not offered:
                continue
            best = max(offered, key=lambda track: _rank(track, keep_audio))
            better = _weigh(best, own, same, keep_audio)
            if better is not None:
                found.append(better if replace or better.action == ADD
                             else better._replace(action=ADD, over=None))
    return found


def _weigh(track: Audio, own: list, same: Recording,
           keep_audio: bool) -> Better | None:
    """What to do with ``track``, the library's best in its place, against the
    film's ``own`` in its language."""
    def rank(one: Audio) -> tuple:
        return _rank(one, keep_audio)

    rivals = [one for one in own if _place(one) is _place(track)]
    if not rivals:
        beside = max(own, key=lambda one: one.channels)
        if same(beside, track) is False:
            return Better(track, ADD, None, "another recording than the film's")
        if _place(track) is _MAIN and track.channels < beside.channels:
            return None
        if track.objects and not any(finished(one, keep_audio).objects
                                     for one in own):
            return Better(track, ADD, None, "the only one with its objects")
        return Better(track, ADD, None, "the film has none of this kind")
    rival = max(rivals, key=rank)
    recording = same(rival, track)
    if recording is False:
        # Unless the film has that recording too, as one an earlier run added.
        if any(rank(one) >= rank(track) and same(one, track)
               for one in rivals if one is not rival):
            return None
        return Better(track, ADD, None, "another recording than the film's")
    if _padded(rival) and recording:
        return Better(track, REPLACE, rival, "complete, where the film's is padded")
    if rank(track) <= rank(rival):
        return None
    if rival.channels <= 2 < track.channels:
        # The narrower one may be the original mix.
        return Better(track, ADD, None, "the film has it in %s only"
                      % ("mono" if rival.channels == 1 else "stereo"))
    if not recording:
        return Better(track, ADD, None, "better than the film's %s, and not "
                      "known to be the same recording" % describe(rival))
    return Better(track, REPLACE, rival, "better than the film's %s"
                  % describe(rival))


def finished(track: Audio, keep_audio: bool = False) -> Audio:
    """The track as the improved copy has it."""
    if track.lossless and not keep_audio:
        return track._replace(objects=False)
    return track


_MAIN, _SURROUND = "main", "surround"


def _place(track: Audio) -> str:
    return _SURROUND if _rung(track) else _MAIN


def _rung(track: Audio) -> int:
    return int(objectaudio.audio_ladder_score(
        track.codec, str(track.channels), "1" if track.objects else "",
        "1" if track.ex else "") or 0)


def _rank(track: Audio, keep_audio: bool) -> tuple:
    if _place(track) is _SURROUND:
        return (_rung(track),)
    # An Opus track in a library was made from a lossless one.
    return (track.channels, finished(track, keep_audio).objects,
            track.lossless or _codec(track) == "Opus")


def _padded(track: Audio) -> bool:
    """Whether the track is silent, or another one, in places: it came from a
    cut without them, and its name says so."""
    return "padded" in track.name.casefold()


def _language(track: Audio) -> str:
    return languages.track_language(track.language, track.ietf) or track.language


def _codec(track: Audio) -> str:
    codec = track.codec.upper()
    return next((name for start, name in _CODECS.items()
                 if codec.startswith(start)), "")


def describe(track: Audio) -> str:
    """The track in a few words: ``E-AC-3 5.1 with objects``."""
    layout = {1: "mono", 2: "stereo", 6: "5.1", 8: "7.1"}.get(
        track.channels, "%dch" % track.channels)
    said = [_codec(track), layout, "EX" if track.ex else ""]
    if track.lossless and _codec(track) == "DTS":
        said[0] = "DTS-HD MA"
    elif track.lossless and _codec(track) not in ("TrueHD", "FLAC", "PCM"):
        said.append("lossless")
    if track.objects:
        said.append("with objects")
    return " ".join(part for part in said if part)
