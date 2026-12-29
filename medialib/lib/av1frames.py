"""The headers of an AV1 stream, read as far as the film grain, and that grain written.

AV1 describes film grain as a few numbers at the very end of each frame's header, and
the decoder draws it. So grain can be given to a stream that is already encoded: the
picture data after the header is not touched, and a decoder that leaves the grain out
shows exactly the picture it showed before.

To know where a header ends, all of it has to be read: :class:`Stream` follows a
stream packet by packet, in the order they are stored, and says of each frame where its
grain goes (:class:`Coded`) and which shown frame it is seen in - a frame can be stored
hidden and shown by a later packet, and it is the frame's own header that holds its
grain. :class:`Writer` then writes the packets again.

What an encoder of films does not write - reduced still pictures, short reference
signalling, redundant headers, scaled references in more than one layer - is refused
with :class:`Unreadable` rather than guessed at.

The numbering of the sections is that of the AV1 bitstream specification, 5.5 to 5.9.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["Coded", "Grain", "Stream", "Unreadable", "Writer", "sequence_with_grain"]


class Unreadable(ValueError):
    """The stream holds something this does not read."""


class Grain(NamedTuple):
    """The grain of a frame, as its header holds it (6.8.20). The points are
    (brightness, strength) pairs of 0 to 255, in rising brightness; the strengths are
    in units of 2 to the minus ``shift``. The 24 coefficients of a filter, in 128ths, say how
    a pixel's grain follows that of the pixels up to three rows above and three columns
    away that come before it, row by row."""

    luma: tuple[tuple[int, int], ...]
    cb: tuple[tuple[int, int], ...]
    cr: tuple[tuple[int, int], ...]
    shift: int
    luma_filter: tuple[int, ...]
    cb_filter: tuple[int, ...]
    cr_filter: tuple[int, ...]


class Coded(NamedTuple):
    """A frame that a packet holds: the OBU it is in, the bits its grain goes at and
    ends at now, counted from the start of the OBU's content, whether it is a key frame
    or an inter frame, which slots it refers to and is kept in, and - counted from 0 - the
    shown frame it is seen as, or None where the stream never shows it. ``shown`` of a
    hidden frame is known once the packet that shows it has been read.

    A stored key frame that is shown takes every slot, and is one of these as well, with
    nothing to write (``bit`` is :data:`_SHOWN_AGAIN`) and the slot it was in."""

    obu: int
    bit: int
    end: int
    key: bool
    inter: bool
    refers: tuple[int, ...]
    kept: int
    shown: list


_SEQUENCE, _FRAME_HEADER, _FRAME, _REDUNDANT = 1, 3, 6, 7
_KEY, _INTER, _INTRA_ONLY, _SWITCH = 0, 1, 2, 3
_NO_PRIMARY = 7
_SHOWN_AGAIN = -1
_SELECT = 2
_SEGMENT_BITS = (8, 6, 6, 6, 6, 3, 0, 0)
_SEGMENT_SIGNED = (1, 1, 1, 1, 1, 0, 0, 0)


class _Bits:
    """A header read bit by bit, the first bit the highest of the first byte."""

    def __init__(self, data: bytes) -> None:
        self.value = int.from_bytes(data, "big")
        self.size = 8 * len(data)
        self.at = 0

    def f(self, count: int) -> int:
        self.at += count
        if self.at > self.size:
            raise Unreadable("a header ends early")
        return (self.value >> (self.size - self.at)) & ((1 << count) - 1)

    def su(self, count: int) -> int:
        value = self.f(count)
        return value - (1 << count) if value >> (count - 1) else value

    def ns(self, count: int) -> int:
        width = count.bit_length()
        spare = (1 << width) - count
        value = self.f(width - 1)
        return value if value < spare else (value << 1) - spare + self.f(1)

    def uvlc(self) -> None:
        zeros = 0
        while not self.f(1):
            zeros += 1
        if zeros < 32:
            self.f(zeros)

    def delta(self) -> int:
        return self.su(7) if self.f(1) else 0


def _leb128(data, at: int) -> tuple[int, int]:
    value = 0
    for step in range(8):
        byte = data[at + step]
        value |= (byte & 0x7F) << (7 * step)
        if not byte & 0x80:
            return value, at + step + 1
    raise Unreadable("a size that never ends")


def _as_leb128(value: int) -> bytes:
    out = bytearray()
    while True:
        out.append((value & 0x7F) | (0x80 if value > 0x7F else 0))
        value >>= 7
        if not value:
            return bytes(out)


def _obus(packet: bytes) -> list[tuple[int, int, int, int]]:
    """Each OBU of a packet as (type, where it starts, where its content starts, where
    it ends)."""
    found, at = [], 0
    while at < len(packet):
        head = packet[at]
        start = at + 1 + (head >> 2 & 1)
        size, content = (_leb128(packet, start) if head >> 1 & 1
                         else (len(packet) - start, start))
        if content + size > len(packet):
            raise Unreadable("an OBU runs past its packet")
        found.append((head >> 3 & 15, at, content, content + size))
        at = content + size
    return found


class _Sequence:
    """The sequence header, which holds for every frame after it (5.5)."""

    def __init__(self, data: bytes) -> None:
        b = _Bits(data)
        self.profile = b.f(3)
        b.f(1)
        if b.f(1):
            raise Unreadable("a still picture")
        self.model = self.equal_interval = 0
        self.time_length = self.removal_length = delay_length = 0
        if b.f(1):
            b.f(64)
            self.equal_interval = b.f(1)
            if self.equal_interval:
                b.uvlc()
            self.model = b.f(1)
            if self.model:
                delay_length = b.f(5) + 1
                b.f(32)
                self.removal_length = b.f(5) + 1
                self.time_length = b.f(5) + 1
        display_delay = b.f(1)
        self.points = []
        for _ in range(b.f(5) + 1):
            idc = b.f(12)
            if b.f(5) > 7:
                b.f(1)
            modelled = b.f(1) if self.model else 0
            if modelled:
                b.f(2 * delay_length + 1)
            if display_delay and b.f(1):
                b.f(4)
            self.points.append((idc, modelled))
        self.width_bits, self.height_bits = b.f(4) + 1, b.f(4) + 1
        self.width, self.height = b.f(self.width_bits) + 1, b.f(self.height_bits) + 1
        self.id_length = self.delta_id_length = 0
        if b.f(1):
            self.delta_id_length = b.f(4) + 2
            self.id_length = b.f(3) + self.delta_id_length + 1
        self.big_blocks = b.f(1)
        b.f(2)
        b.f(2)
        self.warped = b.f(1)
        b.f(1)
        self.order_hint = b.f(1)
        self.ref_mvs = 0
        if self.order_hint:
            b.f(1)
            self.ref_mvs = b.f(1)
        self.screen_tools = _SELECT if b.f(1) else b.f(1)
        self.integer_mv = _SELECT
        if self.screen_tools and not b.f(1):
            self.integer_mv = b.f(1)
        self.order_bits = b.f(3) + 1 if self.order_hint else 0
        self.superres, self.cdef, self.restoration = b.f(1), b.f(1), b.f(1)
        self._colour(b)
        self.grain_bit = b.at
        self.grain = b.f(1)

    def _colour(self, b: _Bits) -> None:
        deep = b.f(1)
        twelve = b.f(1) if self.profile == 2 and deep else 0
        self.mono = 0 if self.profile == 1 else b.f(1)
        told = (b.f(8), b.f(8), b.f(8)) if b.f(1) else (2, 2, 2)
        self.sub_x = self.sub_y = 1
        self.separate_uv = 0
        if self.mono:
            b.f(1)
            return
        if told == (1, 13, 0):
            self.sub_x = self.sub_y = 0
        else:
            b.f(1)
            if self.profile == 1:
                self.sub_x = self.sub_y = 0
            elif self.profile == 2:
                self.sub_x = b.f(1) if twelve else 1
                self.sub_y = b.f(1) if twelve and self.sub_x else 0
            if self.sub_x and self.sub_y:
                b.f(2)
        self.separate_uv = b.f(1)


class _Slot(NamedTuple):
    """What a decoder keeps of a frame that later ones refer to."""

    order: int
    size: tuple[int, int, int]          # upscaled width, width, height
    segments: tuple[tuple[int, ...], ...]
    shown: list
    key: bool


_NO_SEGMENTS: tuple[tuple[int, ...], ...] = ((0,) * 8,) * 8


class Stream:
    """An AV1 stream followed packet by packet: :meth:`packet` reads the next."""

    def __init__(self) -> None:
        self.sequence: _Sequence | None = None
        self.slots: list[_Slot | None] = [None] * 8
        self.count = 0          # frames shown so far

    def packet(self, packet: bytes) -> list[Coded]:
        """The frames coded in ``packet``."""
        found = []
        for number, (kind, _start, content, end) in enumerate(_obus(packet)):
            if kind == _SEQUENCE:
                self.sequence = _Sequence(packet[content:end])
            elif kind in (_FRAME, _FRAME_HEADER):
                if self.sequence is None:
                    raise Unreadable("a frame before its sequence header")
                # A header is a few hundred bytes at the most; the tiles follow it.
                coded = self._frame(number, _Bits(packet[content:min(end, content + 1024)]))
                if coded:
                    found.append(coded)
            elif kind == _REDUNDANT:
                raise Unreadable("a repeated frame header")
        return found

    def _frame(self, number: int, b: _Bits) -> Coded | None:
        s = self.sequence
        assert s is not None
        timed = s.model and not s.equal_interval
        if b.f(1):
            shown = b.f(3)
            slot = self.slots[shown]
            if slot is None:
                raise Unreadable("a frame shown that was never stored")
            slot.shown.append(self.count)
            self.count += 1
            if not slot.key:
                return None
            self.slots = [slot] * 8
            return Coded(number, _SHOWN_AGAIN, 0, True, False, (shown,), 0xFF, slot.shown)
        kind, show = b.f(2), b.f(1)
        intra = kind in (_KEY, _INTRA_ONLY)
        if show:
            if timed:
                b.f(s.time_length)
            showable = kind != _KEY
        else:
            showable = bool(b.f(1))
        resilient = 1 if kind == _SWITCH or (kind == _KEY and show) else b.f(1)
        fixed_cdf = b.f(1)
        screen = b.f(1) if s.screen_tools == _SELECT else s.screen_tools
        integer = 0
        if screen:
            integer = b.f(1) if s.integer_mv == _SELECT else s.integer_mv
        integer = 1 if intra else integer
        b.f(s.id_length)
        resized = 1 if kind == _SWITCH else b.f(1)
        order = b.f(s.order_bits)
        primary = _NO_PRIMARY if intra or resilient else b.f(3)
        if s.model and b.f(1):
            for idc, modelled in s.points:
                if not modelled:
                    continue
                if idc:
                    raise Unreadable("a stream in layers")
                b.f(s.removal_length)
        kept = 0xFF if kind == _SWITCH or (kind == _KEY and show) else b.f(8)
        if (not intra or kept != 0xFF) and resilient and s.order_hint:
            b.f(8 * s.order_bits)
        refers: tuple[int, ...] = ()
        copied = precise = 0
        if intra:
            size = self._size(b, resized)
            if screen and size[0] == size[1]:
                copied = b.f(1)
        else:
            if s.order_hint and b.f(1):
                raise Unreadable("references signalled in short")
            slots = []
            for _ in range(7):
                slots.append(b.f(3))
                b.f(s.delta_id_length)
            refers = tuple(slots)
            size = (self._size_of_reference(b, refers) if resized and not resilient
                    else self._size(b, resized))
            precise = 0 if integer else b.f(1)
            if not b.f(1):
                b.f(2)
            b.f(1)
            if s.ref_mvs and not resilient:
                b.f(1)
        if not fixed_cdf:
            b.f(1)
        self._tiles(b, size)
        lossless, segments = self._quantisers(b, primary, refers, copied)
        if not lossless and not copied:
            self._loop_filter(b)
            if s.cdef:
                b.f(2)
                b.f((1 << b.f(2)) * (6 if s.mono else 12))
        if s.restoration and not copied and not (lossless and size[0] == size[1]):
            self._restoration(b)
        if not lossless:
            b.f(1)
        both = 0 if intra else b.f(1)
        if both and self._skip_mode(order, refers):
            b.f(1)
        if not intra and not resilient and s.warped:
            b.f(1)
        b.f(1)
        if not intra:
            for _ in range(7):
                self._motion(b, precise)
        seen: list = []
        if show:
            seen.append(self.count)
            self.count += 1
        slot = _Slot(order, size, segments, seen, kind == _KEY)
        self.slots = [slot if kept >> at & 1 else old
                      for at, old in enumerate(self.slots)]
        if not show and not showable:
            return None
        bit = b.at
        if s.grain:
            self._skip_grain(b, not intra)
        return Coded(number, bit, b.at, kind == _KEY, not intra, refers, kept, seen)

    def _skip_grain(self, b: _Bits, inter: bool) -> None:
        """The grain a frame has already (5.9.30)."""
        s = self.sequence
        assert s is not None
        if not b.f(1):
            return
        b.f(16)
        if inter and not b.f(1):
            b.f(3)
            return

        def points() -> int:
            count = b.f(4)
            b.f(16 * count)
            return count

        luma, cb, cr = points(), 0, 0
        from_luma = 0 if s.mono else b.f(1)
        if not (s.mono or from_luma or (s.sub_x and s.sub_y and not luma)):
            cb, cr = points(), points()
        b.f(2)
        lag = b.f(2)
        taps = 2 * lag * (lag + 1)
        b.f(8 * taps * bool(luma))
        for used in (cb, cr):
            if used or from_luma:
                b.f(8 * (taps + bool(luma)))
        b.f(4)
        for used in (cb, cr):
            if used:
                b.f(25)
        b.f(2)

    def _slot(self, number: int) -> _Slot:
        slot = self.slots[number]
        if slot is None:
            raise Unreadable("a reference to a frame that was never stored")
        return slot

    def _shrunk(self, b: _Bits, width: int) -> int:
        """The width the frame is coded in (5.9.8)."""
        s = self.sequence
        assert s is not None
        if s.superres and b.f(1):
            part = b.f(3) + 9
            return (width * 8 + part // 2) // part
        return width

    def _size(self, b: _Bits, resized: int) -> tuple[int, int, int]:
        s = self.sequence
        assert s is not None
        width, height = s.width, s.height
        if resized:
            width, height = b.f(s.width_bits) + 1, b.f(s.height_bits) + 1
        coded = self._shrunk(b, width)
        if b.f(1):
            b.f(32)
        return width, coded, height

    def _size_of_reference(self, b: _Bits, refers: tuple[int, ...]) -> tuple[int, int, int]:
        for number in refers:
            if b.f(1):
                width, _coded, height = self._slot(number).size
                return width, self._shrunk(b, width), height
        return self._size(b, 1)

    def _tiles(self, b: _Bits, size: tuple[int, int, int]) -> None:
        s = self.sequence
        assert s is not None
        shift = 5 if s.big_blocks else 4
        cols, rows = (((side + 7 >> 3 << 1) + (1 << shift) - 1) >> shift
                      for side in size[1:])
        widest, largest = 4096 >> shift + 2, 4096 * 2304 >> 2 * (shift + 2)

        def log2(unit: int, target: int) -> int:
            return max(0, (-(-target // unit) - 1).bit_length())

        least_cols = log2(widest, cols)
        least = max(least_cols, log2(largest, rows * cols))
        if b.f(1):
            cols_log2 = least_cols
            most = log2(1, min(cols, 64))
            while cols_log2 < most and b.f(1):
                cols_log2 += 1
            rows_log2 = max(least - cols_log2, 0)
            most = log2(1, min(rows, 64))
            while rows_log2 < most and b.f(1):
                rows_log2 += 1
        else:
            left, count, broadest = cols, 0, 0
            while left > 0:
                width = b.ns(min(left, widest)) + 1
                broadest = max(broadest, width)
                left, count = left - width, count + 1
            cols_log2 = log2(1, count)
            area = rows * cols >> least + 1 if least else rows * cols
            highest = max(area // broadest, 1)
            left, count = rows, 0
            while left > 0:
                left, count = left - b.ns(min(left, highest)) - 1, count + 1
            rows_log2 = log2(1, count)
        if cols_log2 or rows_log2:
            b.f(cols_log2 + rows_log2 + 2)

    def _quantisers(self, b: _Bits, primary: int, refers: tuple[int, ...],
                    copied: int) -> tuple[bool, tuple[tuple[int, ...], ...]]:
        """The quantisers, segments and their deltas (5.9.12 to 5.9.18): whether every
        part of the frame is lossless, and the segments' own values."""
        s = self.sequence
        assert s is not None
        base = b.f(8)
        deltas = [b.delta()]
        if not s.mono:
            apart = b.f(1) if s.separate_uv else 0
            deltas += [b.delta() for _ in range(4 if apart else 2)]
        if b.f(1):
            b.f(8)
            if s.separate_uv:
                b.f(4)
        segments = _NO_SEGMENTS
        used = b.f(1)
        if used:
            given = 1
            if primary != _NO_PRIMARY:
                segments = self._slot(refers[primary]).segments
                if b.f(1):
                    b.f(1)
                given = b.f(1)
            if given:
                segments = tuple(tuple(
                    (b.su(1 + bits) if signed else b.f(bits)) if b.f(1) else 0
                    for bits, signed in zip(_SEGMENT_BITS, _SEGMENT_SIGNED, strict=True))
                    for _ in range(8))
        if base and b.f(1):
            b.f(2)
            if not copied and b.f(1):
                b.f(3)
        lossless = not any(deltas) and all(
            min(255, max(0, base + one[0])) == 0 for one in segments)
        return lossless, segments

    def _loop_filter(self, b: _Bits) -> None:
        s = self.sequence
        assert s is not None
        first, second = b.f(6), b.f(6)
        if not s.mono and (first or second):
            b.f(12)
        b.f(3)
        if b.f(1) and b.f(1):
            for _ in range(10):
                b.delta()

    def _restoration(self, b: _Bits) -> None:
        s = self.sequence
        assert s is not None
        kinds = [b.f(2) for _ in range(1 if s.mono else 3)]
        if not any(kinds):
            return
        if b.f(1) and not s.big_blocks:
            b.f(1)
        if s.sub_x and s.sub_y and any(kinds[1:]):
            b.f(1)

    def _skip_mode(self, order: int, refers: tuple[int, ...]) -> bool:
        """Whether the frame may skip (5.9.22): it has a reference on either side of
        it, or two different ones before it."""
        s = self.sequence
        assert s is not None
        if not s.order_hint:
            return False
        half = 1 << s.order_bits - 1

        def apart(one: int, other: int) -> int:
            gap = one - other
            return (gap & half - 1) - (gap & half)

        orders = [self._slot(number).order for number in refers]
        before = [one for one in orders if apart(one, order) < 0]
        if not before:
            return False
        if any(apart(one, order) > 0 for one in orders):
            return True
        nearest = before[0]
        for one in before:
            if apart(one, nearest) > 0:
                nearest = one
        return any(apart(one, nearest) < 0 for one in orders)

    @staticmethod
    def _motion(b: _Bits, precise: int) -> None:
        """One reference's global motion (5.9.24). How long a value is does not
        depend on the value it is told against."""
        if not b.f(1):
            return
        turned = b.f(1)
        moved = 0 if turned else b.f(1)
        for _ in range(2 if turned else 0 if moved else 4):
            _parameter(b, 12)
        for _ in range(2):
            _parameter(b, 9 - (not precise) if moved else 12)


def _parameter(b: _Bits, bits: int) -> None:
    count, base, step = (2 << bits) + 1, 0, 0
    while True:
        width = 3 + step - 1 if step else 3
        if count <= base + 3 * (1 << width):
            b.ns(count - base)
            return
        if not b.f(1):
            b.f(width)
            return
        base += 1 << width
        step += 1


# --- writing ------------------------------------------------------------------

class _Out:
    """Bits written one after the other."""

    def __init__(self, value: int = 0, size: int = 0) -> None:
        self.value, self.size = value, size

    def f(self, value: int, count: int) -> None:
        self.value = self.value << count | value
        self.size += count

    def bytes(self) -> bytes:
        spare = -self.size % 8
        return (self.value << spare).to_bytes((self.size + spare) // 8, "big")


def _describe(out: _Out, grain: Grain, seed: int, inter: bool, like: int | None,
              mono: bool) -> None:
    """film_grain_params() of a frame (5.9.30): all of ``grain``, or, for a frame that
    refers to one with the same grain, in slot ``like``, only that it is the same."""
    out.f(1, 1)
    out.f(seed, 16)
    if inter:
        out.f(int(like is None), 1)
        if like is not None:
            out.f(like, 3)
            return

    def points(pairs) -> None:
        out.f(len(pairs), 4)
        for at, strength in pairs:
            out.f(at, 8)
            out.f(strength, 8)

    points(grain.luma)
    if not mono:
        out.f(0, 1)
        if grain.luma:
            points(grain.cb)
            points(grain.cr)
    cb, cr = (grain.cb, grain.cr) if grain.luma and not mono else ((), ())
    out.f(grain.shift - 8, 2)
    out.f(3, 2)
    # A filter reaches three pixels back, and the chroma ones end with their share of the
    # luma grain, which is none.
    for used, taps in ((grain.luma, grain.luma_filter),
                       (cb, (*grain.cb_filter, 0)), (cr, (*grain.cr_filter, 0))):
        if used:
            for tap in taps:
                out.f(tap + 128, 8)
    out.f(1, 2)
    out.f(0, 2)
    for used in (cb, cr):
        if used:
            # Strength by the brightness of the luma beside it, and by nothing else.
            out.f(128, 8)
            out.f(192, 8)
            out.f(256, 9)
    out.f(1, 1)
    out.f(0, 1)


def sequence_with_grain(content: bytes) -> bytes:
    """A sequence header's content that says its frames can have grain."""
    at = _Sequence(content).grain_bit
    out = bytearray(content)
    out[at // 8] |= 0x80 >> at % 8
    return bytes(out)


class Writer:
    """Packets written again with grain, in the order they are stored."""

    def __init__(self) -> None:
        self.kept: list[Grain | None] = [None] * 8

    def packet(self, packet: bytes, frames: list[Coded], mono: bool, grain_of) -> bytes:
        """``packet``, whose ``frames`` :class:`Stream` has read, with the grain that
        ``grain_of(shown frame)`` gives as (:class:`Grain`, seed), or None for none."""
        at = {one.obu: one for one in frames}
        out = bytearray()
        for number, (kind, start, content, end) in enumerate(_obus(packet)):
            if kind == _SEQUENCE:
                body = sequence_with_grain(packet[content:end])
            elif number in at and at[number].bit == _SHOWN_AGAIN:
                self.kept = [self.kept[at[number].refers[0]]] * 8
                out += packet[start:end]
                continue
            elif number in at:
                body = self._frame(packet[content:end], at[number], mono, grain_of,
                                   kind == _FRAME)
            else:
                out += packet[start:end]
                continue
            head = packet[start] | 2
            out.append(head)
            if head >> 2 & 1:
                out.append(packet[start + 1])
            out += _as_leb128(len(body))
            out += body
        return bytes(out)

    def _frame(self, content: bytes, one: Coded, mono: bool, grain_of,
               with_tiles: bool) -> bytes:
        whole = (one.bit + 7) // 8
        out = _Out(int.from_bytes(content[:whole], "big") >> 8 * whole - one.bit, one.bit)
        tiles = (one.end + 7) // 8
        given = grain_of(one.shown[0]) if one.shown else None
        grain = given[0] if given else None
        if given and grain:
            like = next((slot for slot in one.refers if self.kept[slot] == grain), None)
            _describe(out, grain, given[1], one.inter, like, mono)
        else:
            out.f(0, 1)
        self.kept = [grain if one.kept >> slot & 1 else old
                     for slot, old in enumerate(self.kept)]
        if with_tiles:
            return out.bytes() + content[tiles:]
        out.f(1, 1)
        return out.bytes()
