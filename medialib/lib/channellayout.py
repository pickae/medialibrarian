"""Which channel layout a sound is encoded in, and where each channel goes.

ffmpeg's libopus wrapper takes one layout per channel count - mono, stereo,
3.0, quad, 5.0, 5.1, 6.1 and 7.1 - and anything else handed over with `-ac` is
REMIXED onto that count's default, not relabelled: a 4.1 loses its LFE, a 7.0
has its two back speakers folded into one. So the source's layout decides, and
one Opus has no place for is padded out to a wider one that has.

AAC takes every layout of up to eight channels as it is, but for the few with
height speakers.

Decisions only: nothing here reads a file or runs ffmpeg.
"""

from collections.abc import Iterable
from typing import NamedTuple

__all__ = ["Encoding", "NATIVE", "WIDEST", "aac_within", "common", "fitting",
           "is_named", "opus", "opus_within", "settled"]

# The channels of the widest layout either encoder takes, 7.1.
WIDEST = 8


class Encoding(NamedTuple):
    """The channels an encode comes out with, and the ffmpeg options that get
    it there."""

    channels: int
    args: tuple


# (channels, source layout) -> the options that encode it in its own layout.
# The side variants of 5.0 and 5.1 are the one remix that is harmless: ffmpeg
# moves the side pair onto the back pair at full level.
_OPUS_NATIVE = {
    (3, "3.0"): ("-channel_layout", "3.0"),
    (4, "quad"): ("-channel_layout", "quad"),
    (5, "5.0"): ("-ac", "5"),
    (5, "5.0(side)"): ("-ac", "5"),
    (6, "5.1"): ("-ac", "6"),
    (6, "5.1(side)"): ("-ac", "6"),
    (7, "6.1"): ("-ac", "7"),
    (8, "7.1"): ("-ac", "8"),
}

# (channels, source layout) -> (channels it is padded to, the pan filter). A
# layout with no opus equivalent is padded out to 5.1, or to 7.1 where 5.1 has
# too few speakers, with every source channel where that layout has it and
# silence in the rest - opus spends next to nothing on silence, so the padded
# layout's bitrate costs about what the source's own would. A back centre,
# which neither has, is shared equally by the back pair (-3 dB each), and a
# lone surround pair is 5.1's back pair or, beside a back centre, 7.1's sides.
_PADDED = {
    (3, "2.1"): (6, "pan=5.1|FL=FL|FR=FR|LFE=LFE"),
    (3, "3.0(back)"): (6, "pan=5.1|FL=FL|FR=FR|BL=0.7071*BC|BR=0.7071*BC"),
    (4, "3.1"): (6, "pan=5.1|FL=FL|FR=FR|FC=FC|LFE=LFE"),
    (4, "4.0"): (6, "pan=5.1|FL=FL|FR=FR|FC=FC|BL=0.7071*BC|BR=0.7071*BC"),
    (4, "quad(side)"): (6, "pan=5.1|FL=FL|FR=FR|BL=SL|BR=SR"),
    (5, "4.1"): (6, "pan=5.1|FL=FL|FR=FR|FC=FC|LFE=LFE"
                    "|BL=0.7071*BC|BR=0.7071*BC"),
    (6, "6.0"): (8, "pan=7.1|FL=FL|FR=FR|FC=FC"
                    "|BL=0.7071*BC|BR=0.7071*BC|SL=SL|SR=SR"),
    (7, "6.1(back)"): (8, "pan=7.1|FL=FL|FR=FR|FC=FC|LFE=LFE"
                          "|BL=0.7071*BC|BR=0.7071*BC|SL=BL|SR=BR"),
    (7, "7.0"): (8, "pan=7.1|FL=FL|FR=FR|FC=FC"
                    "|BL=BL|BR=BR|SL=SL|SR=SR"),
}


def is_named(layout: str) -> bool:
    """Whether ffprobe's ``layout`` names speakers: it prints nothing, or the
    bare "6 channels", for a sound whose layout nobody wrote down."""
    count, _, rest = layout.partition(" ")
    return bool(layout) and not (count.isdigit() and rest == "channels")


def opus(channels: int, layout: str) -> Encoding | None:
    """How Opus holds every channel of a sound, or None where it cannot.

    Mono and stereo are taken as they are. Past that the layout is encoded as
    it is where Opus has it, and padded where it does not. One without a name
    is left to ffmpeg's default for its count from five channels up, which is
    Opus's own; at three or four that default is a layout Opus refuses."""
    if channels <= 2:
        return Encoding(channels, ("-ac", str(channels)))
    if (channels, layout) in _OPUS_NATIVE:
        return Encoding(channels, _OPUS_NATIVE[(channels, layout)])
    if (channels, layout) in _PADDED:
        padded, pan = _PADDED[(channels, layout)]
        return Encoding(padded, ("-af", pan))
    if not is_named(layout) and channels >= 5:
        return Encoding(channels, ("-ac", str(channels)))
    return None


def _fold(channels: int) -> Encoding:
    return Encoding(channels, ("-ac", str(channels)))


def opus_within(channels: int, layout: str, ceiling: int) -> Encoding:
    """How a sound goes into Opus with at most ``ceiling`` channels.

    A sound at or below the ceiling keeps its channels, padded only where Opus
    has no layout for them and never past the ceiling; a wider one is folded
    down, by ffmpeg. One that could be neither kept nor padded is folded to the
    widest count whose default layout Opus takes."""
    if channels <= min(ceiling, 2):
        return Encoding(channels, ())
    if ceiling <= 2:
        return _fold(ceiling)
    if (channels, layout) == (4, "quad(side)"):
        # Opus's quad has the same speakers under another name.
        return Encoding(4, _OPUS_NATIVE[(4, "quad")])
    held = opus(channels, layout)
    if held is not None and held.channels <= ceiling:
        return held
    folded = min(channels, ceiling, WIDEST)
    return _fold(2 if folded in (3, 4) else folded)


# The layouts of up to eight channels ffmpeg's AAC encoder refuses, in one
# release or another, and the count whose own layout holds their floor speakers.
_AAC_REFUSED = {"3.1.2": 6, "5.1.2": 8, "5.1.2(back)": 8, "cube": 8}


def aac_within(channels: int, layout: str, ceiling: int) -> Encoding:
    """How a sound goes into AAC with at most ``ceiling`` channels: as it is,
    or folded down where it is wider or the encoder refuses its layout."""
    folded = min(channels, ceiling, WIDEST)
    if folded == channels and layout not in _AAC_REFUSED:
        return Encoding(channels, ())
    return _fold(min(folded, _AAC_REFUSED.get(layout, folded)))


# channels -> the layout Opus has for them. AC-3, AAC and FLAC have these too,
# up to the channels they hold.
NATIVE = {1: "mono", 2: "stereo", 3: "3.0", 4: "quad", 5: "5.0", 6: "5.1",
          7: "6.1", 8: "7.1"}

_SPEAKERS = {
    1: ("FC",),
    2: ("FL", "FR"),
    3: ("FL", "FR", "FC"),
    4: ("FL", "FR", "BL", "BR"),
    5: ("FL", "FR", "FC", "BL", "BR"),
    6: ("FL", "FR", "FC", "LFE", "BL", "BR"),
    7: ("FL", "FR", "FC", "LFE", "BC", "SL", "SR"),
    8: ("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"),
}


def settled(channels: int, layout: str) -> int:
    """The channels a sound has once it is in one of :data:`NATIVE`'s
    layouts, padded where it had none of its own."""
    return opus_within(channels, layout, WIDEST).channels


def common(sounds: Iterable[tuple[int, str]]) -> int:
    """The channels of the one layout that holds every speaker of all the
    ``sounds``, each given by its channels and its layout. Mono beside others
    needs a centre only where they are more than stereo."""
    counts = {settled(*sound) for sound in sounds}
    if len(counts) == 1:
        return counts.pop()
    if counts == {1, 2}:
        return 2
    wanted = {speaker for count in counts for speaker in _SPEAKERS[count]}
    for count, speakers in _SPEAKERS.items():
        if wanted <= set(speakers):
            return count
    # The back centre of 6.1 beside a back pair: 7.1 shares it out.
    return WIDEST


def fitting(channels: int, layout: str, target: int) -> str:
    """The ffmpeg filter that puts a sound into the layout of ``target``
    channels, which is at least as wide as its own: every speaker keeps its
    sound and the others are silent. Mono in stereo is on both sides, at the
    same level."""
    held = opus_within(channels, layout, WIDEST)
    steps = [option for flag, option in
             zip(held.args[::2], held.args[1::2], strict=True)
             if flag == "-af"]
    count = held.channels
    if not steps:
        steps = ["aformat=channel_layouts=" + NATIVE[count]]
    if count == target:
        return ",".join(steps)
    if count == 1:
        places = ({"FL": "FC", "FR": "FC"} if target == 2 else {"FC": "FC"})
    else:
        places = {speaker: speaker for speaker in _SPEAKERS[count]}
        if "BC" in places and target == WIDEST:
            del places["BC"]
            places.update(BL="0.7071*BC", BR="0.7071*BC")
    if not set(places) <= set(_SPEAKERS[target]):
        raise ValueError("%s has no room for %s"
                         % (NATIVE[target], NATIVE[count]))
    steps.append("pan=%s|%s" % (NATIVE[target], "|".join(
        "%s=%s" % (to, places[to]) for to in _SPEAKERS[target]
        if to in places)))
    return ",".join(steps)
