"""convert-images against a real ImageMagick, one format at a time.

The three formats -o writes disagree about everything an encoder call carries -
the bit depth, and the NAME and the DIRECTION of the effort setting - and none
of that can be checked by reading the argv back. ImageMagick answers an effort
value it does not accept in one of two ways, and both are silent: WebP refuses
the write, and JPEG XL clamps. With stderr discarded, either one reads as a run
in which nothing could be converted.

So the cases below hand the real tool every value the mapping can emit and
require a file back. `heic:speed=10` is exactly the bug this tier exists to
catch: it is one past the top of the range, it is refused rather than clamped,
and it leaves a zero-byte file - a whole tree of them, on a run that named it.

Skipped, not failed, where the build cannot write a format: a host without
libjxl is a normal host, and the point is to test what it CAN do.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from medialib.cli import convert_images as ci
from medialib.lib import imagemagick

# Asked once, at collection: an unreadable listing means there is no real
# ImageMagick to test against - including the Windows box where `convert` is
# the unrelated system32 utility, which answers nothing this can parse.
_MODES = imagemagick.format_modes()

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(
        not _MODES,
        reason="tier D needs an ImageMagick whose -list format can be read"),
]

_WRITABLE = sorted(name for name in ci.FORMATS if "w" in _MODES.get(name, ""))


def _needs(image_format: str) -> None:
    """Skip a case for a format this build was not given the delegate for.

    ``pytest.skip`` from inside the case, and not a ``skipif`` marker handed to
    ``request.applymarker``: a skip condition is evaluated in setup, before the
    body runs, so a marker applied from the body applies to nothing.
    """
    if image_format not in _WRITABLE:
        pytest.skip("this ImageMagick cannot write %s (needs %s)"
                    % (image_format,
                       imagemagick.DELEGATES.get(image_format, "?")))


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """One small real image, made by the tool that will re-encode it."""
    path = tmp_path_factory.mktemp("source") / "page.png"
    subprocess.run(imagemagick.convert_argv(
        ["-size", "96x72", "plasma:fractal", str(path)]), check=True)
    return path


def _encode(source, out, arguments) -> int:
    return subprocess.run(imagemagick.convert_argv(arguments),
                          stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode


def _identify(path, spec="%m %z"):
    done = subprocess.run(
        imagemagick.identify_argv(["-format", spec, str(path)]),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if done.returncode != 0:
        return ""
    return done.stdout.decode("utf-8", "replace").strip()


def _av1c(data: bytes):
    """The AV1 profile and bit depth an AVIF file declares in its av1C box.

    The byte after the box type is the marker and version. The next one holds
    the profile in its top three bits. The one after that holds high_bitdepth
    (0x40) and twelve_bit (0x20).
    """
    at = data.find(b"av1C")
    assert at >= 0, "no av1C box"
    profile = data[at + 5] >> 5
    flags = data[at + 6]
    bits = 12 if flags & 0x60 == 0x60 else 10 if flags & 0x40 else 8
    return profile, bits


class _Bits:
    """The JPEG XL codestream's bit order: least significant bit first."""

    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def u(self, n: int) -> int:
        value = 0
        for i in range(n):
            byte = self.data[self.at >> 3]
            value |= ((byte >> (self.at & 7)) & 1) << i
            self.at += 1
        return value

    def u32(self, *choices) -> int:
        """A U32 field: two bits choose one of four distributions, each a
        plain value or (bit count, offset)."""
        chosen = choices[self.u(2)]
        if isinstance(chosen, tuple):
            return self.u(chosen[0]) + chosen[1]
        return chosen

    def size_header(self) -> None:
        div8 = self.u(1)
        edge = ((9, 1), (13, 1), (18, 1), (30, 1))
        self.u(5) if div8 else self.u32(*edge)
        if self.u(3) == 0:
            self.u(5) if div8 else self.u32(*edge)


def _jxl_bit_depth(data: bytes):
    """(float_sample, bits_per_sample) from a JPEG XL file's image header.

    Only as much of the header is parsed as ImageMagick writes: a preview or an
    animation header ahead of the bit depth fails the assertion here rather
    than being misread.
    """
    if data[:2] != b"\xff\x0a":
        # The ISO BMFF container: the codestream is in a jxlc box, or split
        # across jxlp boxes, each with a 4-byte sequence number first.
        at = data.find(b"jxlc")
        at = at + 4 if at >= 0 else data.find(b"jxlp") + 8
        data = data[at:]
    assert data[:2] == b"\xff\x0a", "no JPEG XL codestream"
    bits = _Bits(data[2:])
    bits.size_header()
    if bits.u(1):                      # all_default
        return False, 8
    if bits.u(1):                      # extra_fields
        bits.u(3)                      # orientation
        if bits.u(1):
            bits.size_header()         # intrinsic size
        assert not bits.u(1), "preview header not parsed"
        assert not bits.u(1), "animation header not parsed"
    if bits.u(1):                      # float_sample
        return True, bits.u32(32, 16, 24, (6, 1))
    return False, bits.u32(8, 10, 12, (6, 1))


def _run(image_format, speed=ci.DEFAULT_SPEED, chroma=ci.DEFAULT_CHROMA):
    """A Run whose options main() would have settled for these flags."""
    return ci.Run("/in", "/out", "/counters", {
        "crop": False,
        "format": image_format,
        "chroma": chroma,
        "quality": 55,
        "effortLevel": ci.FORMATS[image_format].level(speed),
        "fuzzCommand": "10%",
        "maxResCommand": "%dx%d>" % (ci.UNBOUNDED_EDGE, ci.UNBOUNDED_EDGE),
    }, 1)


class TestEveryFormatReallyEncodes:
    @pytest.mark.parametrize("image_format", sorted(ci.FORMATS),
                             ids=sorted(ci.FORMATS))
    def test_the_default_call_produces_a_file_of_that_format(
            self, image_format, source, tmp_path):
        _needs(image_format)
        out = tmp_path / ("page." + image_format)
        argv = _run(image_format)._encode_arguments(str(source), str(out))
        assert _encode(source, out, argv) == 0
        assert out.is_file() and out.stat().st_size > 0
        assert _identify(out, "%m").lower() == image_format

    @pytest.mark.parametrize("source_depth", [8, 16])
    @pytest.mark.parametrize("image_format", sorted(ci.FORMATS),
                             ids=sorted(ci.FORMATS))
    def test_the_depth_asked_for_is_the_depth_carried(
            self, image_format, source_depth, source, tmp_path):
        """The depth is read from the written file's own header, and not
        from identify's %z, which is the depth the decoder gave back.

        Both source depths are tried because each one exposed the bug in a
        different way. With -depth set before the source, an 8-bit source came
        out 8-bit, and a 16-bit one came out as 12-bit AVIF, which is profile 2
        and which many decoders cannot play. A check for "more than 8" passes
        on that 12-bit file.
        """
        _needs(image_format)
        src = tmp_path / ("src%d.png" % source_depth)
        subprocess.run(imagemagick.convert_argv(
            [str(source), "-depth", str(source_depth), str(src)]), check=True)
        out = tmp_path / ("depth." + image_format)
        argv = _run(image_format)._encode_arguments(str(src), str(out))
        assert _encode(src, out, argv) == 0
        asked = ci.FORMATS[image_format].depth
        data = out.read_bytes()
        if image_format == "avif":
            profile, bits = _av1c(data)
            assert bits == asked
            # Main (4:2:0) or High (4:4:4). Never Professional, which is what a
            # 12-bit or 4:2:2 stream needs.
            assert profile in (0, 1)
        elif image_format == "jxl":
            # ImageMagick's JXL writer only offers integer samples of 8 or 16
            # bits, so any depth above 8 is stored as 16.
            assert _jxl_bit_depth(data) == (False, 8 if asked == 8 else 16)
        else:
            assert int(_identify(out, "%z") or 0) == asked == 8


class TestEverySpeedTheMappingCanEmit:
    """The regression guard for the range. Every -s the check accepts,
    through the real encoder, for every format this build can write."""

    @pytest.mark.parametrize("speed", range(ci.MAX_SPEED + 1))
    @pytest.mark.parametrize("image_format", sorted(ci.FORMATS),
                             ids=sorted(ci.FORMATS))
    def test_the_encoder_accepts_it_and_writes_something(
            self, image_format, speed, source, tmp_path):
        _needs(image_format)
        out = tmp_path / ("s%d.%s" % (speed, image_format))
        argv = _run(image_format, speed)._encode_arguments(str(source),
                                                           str(out))
        assert _encode(source, out, argv) == 0, argv
        assert out.is_file() and out.stat().st_size > 0, argv


class TestTheTopOfTheRangeIsWhereItIs:
    """Why MAX_SPEED is 9 and not 10, asked of the encoder rather than of a
    manual page - so a libheif that widens the range shows up as a failure
    here and the constant can be raised with evidence."""

    @pytest.mark.skipif("avif" not in _WRITABLE,
                        reason="this ImageMagick cannot write avif")
    def test_the_top_speed_encodes(self, source, tmp_path):
        out = tmp_path / "top.avif"
        assert _encode(source, out, [
            "-format", "avif", "-quality", "55",
            "-define", "heic:speed=%d" % ci.MAX_SPEED,
            str(source), str(out)]) == 0
        assert out.stat().st_size > 0

    @pytest.mark.skipif("avif" not in _WRITABLE,
                        reason="this ImageMagick cannot write avif")
    def test_one_past_the_top_does_not(self, source, tmp_path):
        """The failure the option check exists to prevent: not an exception,
        not a clamp - a zero-byte file and a silent non-zero exit."""
        out = tmp_path / "over.avif"
        code = _encode(source, out, [
            "-format", "avif", "-quality", "55",
            "-define", "heic:speed=%d" % (ci.MAX_SPEED + 1),
            str(source), str(out)])
        left_behind = out.stat().st_size if out.exists() else 0
        assert code != 0 or left_behind == 0


def _av1_subsampling(path) -> tuple[int, int]:
    """(subsampling x, subsampling y) as the file's av1C box states them - the
    encoder's own record of what it wrote, which ImageMagick does not report.
    The two flags are bits 3 and 2 of the third byte after the box's type.

    The profile is deliberately not read: it follows the bit depth as well as
    the chroma, and the depth written follows the source."""
    data = path.read_bytes()
    flags = data[data.index(b"av1C") + 6]
    return (flags >> 3) & 1, (flags >> 2) & 1


class TestFullChromaIsWhatGetsWritten:
    """-u only matters if the file really comes out 4:4:4 - a define the
    encoder does not know is ignored without a word."""

    def test_the_default_is_four_two_zero(self, source, tmp_path):
        _needs("avif")
        out = tmp_path / "subsampled.avif"
        assert _encode(source, out, _run("avif")._encode_arguments(
            str(source), str(out))) == 0
        assert _av1_subsampling(out) == (1, 1)

    def test_full_chroma_is_four_four_four(self, source, tmp_path):
        _needs("avif")
        out = tmp_path / "full.avif"
        assert _encode(source, out, _run("avif", chroma="444")
                       ._encode_arguments(str(source), str(out))) == 0
        assert _av1_subsampling(out) == (0, 0)


class TestTheDelegateProbeAgreesWithTheTool:
    def test_what_the_probe_calls_writable_really_writes(self, source,
                                                         tmp_path):
        """The probe is only worth having if its answer matches what happens,
        so the two are compared on this host's own build.

        "Wrote it" has to mean the file IS that format, not that a file
        appeared. Handed a suffix its build has no delegate for, ImageMagick
        does not fail: it writes the SOURCE's format under the name it was
        given, so a `.jxl` holding a PNG exits 0 and is not empty - the silent
        mislabelling `require_format` exists to stop.
        """
        for image_format in sorted(ci.FORMATS):
            out = tmp_path / ("agree." + image_format)
            argv = _run(image_format)._encode_arguments(str(source), str(out))
            wrote = _encode(source, out, argv) == 0 and out.exists() \
                and out.stat().st_size > 0 \
                and _identify(out, "%m").lower() == image_format
            assert wrote == (image_format in _WRITABLE), image_format

    def test_a_format_the_probe_refuses_is_refused_before_any_work(self,
                                                                   capsys):
        """HEIC where it is listed r-- : readable, never writable, and the one
        case that proves presence in the listing is not the test."""
        if "w" in _MODES.get("heic", ""):
            pytest.skip("this build writes HEIC, so it is not the example")
        if "heic" not in _MODES:
            pytest.skip("this build does not know HEIC at all")
        assert imagemagick.require_format("convert-images", "heic") == 1
        assert "cannot write HEIC" in capsys.readouterr().err


class TestTheCornerProbeAgainstImageMagick:
    """What the probe answers for a page of each colour, measured by the
    ImageMagick on this host."""

    @pytest.mark.parametrize("colour,margin", [
        ("white", True),
        ("#f5ecd7", True),                  # cream paper
        ("#d0e8ff", True),                  # a pale tint
        ("gray80", True),
        ("gray79", False),
        ("red", False),
        ("yellow", False),
        ("#2050a0", False),                 # dark blue
        ("#8b0000", False),                 # dark red
        ("#231f20", False),                 # near-black with a warm tint
    ])
    def test_only_paper_is_light_enough(self, tmp_path, colour, margin):
        page = tmp_path / "page.png"
        subprocess.run(imagemagick.convert_argv(
            ["-size", "8x8", "xc:" + colour, str(page)]), check=True)
        found = ci.box_and_corners(str(page), "10%", 8, 8)[1]
        assert found is not None
        assert (found[1] >= ci.LIGHTNESS_THRESHOLD) is margin

    def test_the_colour_is_one_a_border_can_be_drawn_in(self, tmp_path):
        page = tmp_path / "page.png"
        subprocess.run(imagemagick.convert_argv(
            ["-size", "8x8", "xc:#f5ecd7", str(page)]), check=True)
        colour = ci.box_and_corners(str(page), "10%", 8, 8)[1][0]
        bordered = subprocess.run(imagemagick.convert_argv(
            [str(page), "-bordercolor", colour, "-border", "1",
             "-format", "%[pixel:p{0,0}]", "info:"]),
            stdout=subprocess.PIPE, check=True)
        assert bordered.stdout.decode() == colour


class TestTheBoxAndCornersInOneCall:
    """The measuring call answers what the trim box and the corner probe
    each answer on their own, for a page in each colour model."""

    @pytest.mark.parametrize("colorspace", ["sRGB", "Gray", "CMYK"])
    def test_same_answers_as_two_calls(self, tmp_path, colorspace):
        page = tmp_path / "page.jpg"
        subprocess.run(imagemagick.convert_argv(
            ["-size", "200x300", "xc:#f5ecd7", "-fill", "#2050a0",
             "-draw", "rectangle 20,30 170,260", "-colorspace", colorspace,
             str(page)]), check=True)
        run = ci.Run.__new__(ci.Run)
        run.options = {"fuzzCommand": "10%"}
        box, corners = run._box_and_corners(str(page), 200, 300)
        alone = subprocess.run(imagemagick.identify_argv(
            ["-fuzz", "10%", "-format", "%@", str(page)]),
            stdout=subprocess.PIPE, check=True).stdout.decode()
        # Within the plain trim's box - the specks left out of it, and a
        # CMYK JPEG's ringing measured in sRGB as the corners are - and
        # around the drawn rectangle to within a cell of the speck mask.
        plain = ci._parse_box(alone)
        assert box is not None and plain is not None
        width, height, left, top = box
        assert plain[2] <= left <= 20 and plain[3] <= top <= 30
        assert 171 <= left + width <= plain[2] + plain[0]
        assert 261 <= top + height <= plain[3] + plain[1]
        alone = subprocess.run(imagemagick.convert_argv(
            [str(page), "-colorspace", "sRGB", "-format", ci._CORNER_FORMAT,
             "info:"]), stdout=subprocess.PIPE, check=True).stdout.decode()
        assert corners == ci._parse_corners(alone)

    def test_an_unreadable_page_answers_nothing(self, tmp_path):
        page = tmp_path / "page.jpg"
        page.write_bytes(b"not a picture")
        run = ci.Run.__new__(ci.Run)
        run.options = {"fuzzCommand": "10%"}
        assert run._box_and_corners(str(page), 200, 300) == (None, None)


def test_the_environment_really_is_the_one_being_claimed():
    """A guard on the tier itself: these cases mean nothing if they quietly
    ran against no tool at all."""
    assert _MODES, "collected without a readable -list format"
    assert os.environ.get("SKIP_TOOL_PREFLIGHT", "") == "" or _WRITABLE


class TestHowAPageWentOut:
    """Under -v, by the file that was written: ImageMagick keeps the colour
    planes of a transparent page however grey it is."""

    @pytest.mark.parametrize("transparent, said", [
        ([], "greys (0.0% of it coloured)"),
        (["-alpha", "set", "-channel", "A", "-evaluate", "set", "50%",
          "+channel"],
         "colour, though judged greys (0.0% of it coloured)"),
    ])
    def test_the_reason_says_what_was_written(self, tmp_path, monkeypatch,
                                              transparent, said):
        source, out = str(tmp_path / "page.png"), str(tmp_path / "page.avif")
        subprocess.run(imagemagick.convert_argv(
            ["-size", "200x200", "xc:rgb(128,130,128)", *transparent, source]),
            check=True)
        lines = []
        monkeypatch.setattr(ci.runlog, "detail", lines.append)
        monkeypatch.setattr(ci.runlog, "verbosity", lambda: ci.runlog.VERBOSE)
        options = {"format": "avif", "quality": 45, "effortLevel": 9,
                   "chroma": "444", "grayscale": "auto",
                   "maxResCommand": "10000x10000>"}
        state = ci.Run(str(tmp_path), str(tmp_path), str(tmp_path), options, 1)
        state._encode(state._encode_arguments(
            source, out, grayscale=state._is_grayscale(source)), source, out)
        assert lines == ["%s: %s" % (source, said)]


class TestTheTrimLeavesSpecksOut:
    """A dust speck in a paper margin does not hold the trim out, as it does
    not on the card (--trim-specks); a page of nothing but specks is blank."""

    def _page(self, tmp_path, *draws):
        page = tmp_path / "page.png"
        subprocess.run(imagemagick.convert_argv(
            ["-size", "1000x1500", "xc:white", "-fill", "black",
             *[arg for draw in draws for arg in ("-draw", draw)],
             str(page)]), check=True)
        return str(page)

    def test_a_speck_in_the_margin_is_left_out(self, tmp_path):
        page = self._page(tmp_path, "rectangle 100,150 899,1349",
                          "rectangle 20,20 21,21")
        box, _corners = ci.box_and_corners(page, "10%", 1000, 1500)
        assert box is not None
        width, height, left, top = box
        assert 96 <= left <= 100 and 146 <= top <= 150
        assert left + width == 900 and top + height == 1350

    @pytest.mark.parametrize("size, kept", [((8, 8), False), ((16, 12), True)])
    def test_the_smallest_mark_that_counts(self, tmp_path, size, kept):
        """2 x 2 cells of ink are 16 in the mask, 4 x 3 are 30."""
        page = self._page(tmp_path, "rectangle 100,152 899,1349",
                          "rectangle 400,40 %d,%d" % (399 + size[0],
                                                      39 + size[1]))
        box, _corners = ci.box_and_corners(page, "10%", 1000, 1500)
        assert box is not None and (box[3] == 40) is kept

    def test_a_page_of_specks_alone_is_blank(self, tmp_path):
        page = self._page(tmp_path, "rectangle 20,20 21,21",
                          "rectangle 900,1400 901,1401")
        box, corners = ci.box_and_corners(page, "10%", 1000, 1500)
        assert box is not None
        verdict = ci.trim_verdict(1000, 1500, box[:2], lambda: corners)[0]
        assert verdict == "blank"

    def test_a_page_number_is_kept(self, tmp_path):
        page = self._page(tmp_path, "rectangle 100,150 899,1349",
                          "rectangle 495,1420 504,1439")
        box, _corners = ci.box_and_corners(page, "10%", 1000, 1500)
        assert box is not None and box[3] + box[1] == 1440


class TestTheLimitInDpi:
    """-m 300dpi: a share of each image's own size, from its own resolution."""

    @staticmethod
    def _image(path, dpi, size="600x800"):
        subprocess.run(imagemagick.convert_argv(
            ["-size", size, "gradient:red-blue", "-units", "PixelsPerInch",
             "-density", str(dpi), str(path)]), check=True)
        return str(path)

    @staticmethod
    def _state(**more):
        state = _run("avif")
        state.options.update(maxHeight=0, maxDpi=100, **more)
        return state

    @pytest.mark.parametrize("dpi,size", [
        (200, (300, 400)), (100, (600, 800)), (50, (600, 800))])
    def test_it_scales_down_and_never_up(self, tmp_path, dpi, size):
        source = self._image(tmp_path / "in.jpg", dpi)
        out = str(tmp_path / "out.jpg")
        argv = self._state()._encode_arguments(source, out)
        subprocess.run(imagemagick.convert_argv(argv), check=True)
        assert _identify(out, "%w %h") == "%d %d" % size
        # What is written says so, and is not scaled down a second time.
        assert _identify(out, "%x") == str(min(dpi, 100))

    def test_a_trimmed_page_comes_to_the_same_resolution(self, tmp_path):
        source = self._image(tmp_path / "in.jpg", 200)
        out = str(tmp_path / "out.jpg")
        subprocess.run(imagemagick.convert_argv(self._state()._encode_arguments(
            source, out, ["-crop", "500x600+0+0", "+repage"])), check=True)
        assert _identify(out, "%w %h") == "250 300"

    def test_one_without_a_resolution_counts_as_a4(self, tmp_path):
        source = self._image(tmp_path / "in.jpg", 72, "1654x2338")
        assert self._state()._share(source) == pytest.approx(0.5, abs=0.001)

    def test_the_card_is_told_the_height_that_makes(self, tmp_path):
        source = self._image(tmp_path / "in.jpg", 200)
        pixels, _crop, fit, *_size, reason = self._state()._gpu_job(source)
        assert (pixels, fit, reason) == (300 * 400, "x400", "")
        pixels, _crop, fit, *_size, reason = self._state()._gpu_job(
            self._image(tmp_path / "small.jpg", 90))
        assert (pixels, fit, reason) == (600 * 800, "", "")

    @pytest.mark.parametrize("orientation,fit", [
        ("TopLeft", "300x"), ("RightTop", "x300")])
    def test_a_width_on_either_road(self, tmp_path, orientation, fit):
        source = str(tmp_path / "in.jpg")
        subprocess.run(imagemagick.convert_argv(
            ["-size", "600x800", "gradient:red-blue", source]), check=True)
        state = _run("avif")
        state.options.update(maxHeight=0, maxWidth=300, maxResCommand="300x>")
        out = str(tmp_path / "out.jpg")
        subprocess.run(imagemagick.convert_argv(
            state._encode_arguments(source, out)), check=True)
        assert _identify(out, "%w %h") == "300 400"
        pixels, _crop, told, *_size, _reason = state._gpu_job(
            source, None, "Undefined 8 600 800 %s sRGB" % orientation)
        assert (pixels, told) == (300 * 400, fit)
