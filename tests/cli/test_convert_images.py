"""The white box for medialib/cli/convert_images.py.

`disambiguated_output` is the script's whole anti-clobber story: two source
images in one folder that differ only in extension (a.jpg and a.png) would both
map to a.avif, so when that happens the source extension is folded into the
output name and neither conversion can overwrite the other.

Two properties make it safe to call from inside each parallel worker, and both
are asserted below: it is DETERMINISTIC (no shared state, so every worker derives
the same answer) and STABLE across re-runs (so the resume check keeps
recognising an already-converted file).

The helper is Python, so these are asserted against it directly.

The other half is -e, the output encoding. AVIF, WebP and JPEG XL agree about
nothing - the bit depth each can carry, and the name AND the direction of each
one's encoder effort setting - so what is pinned below is that the one -s knob
still means "slower" in all three, that each format's number stays inside the
range its encoder accepts, and that the default -e avif call is byte for byte
the call this command made before there was an -e at all.
"""


import json
import os
import re
import time

import pytest

from medialib.cli import convert_images as ci
from medialib.lib import adequacy, clioptions, enums, runlog
from tests import blackbox

pytestmark = pytest.mark.fs

OUT = "/out"


def _out(tmp_path, relative, extension="avif"):
    return ci.disambiguated_output(relative, extension, str(tmp_path), OUT)


def _touch(tmp_path, *names):
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")


class TestDisambiguatedOutput:
    def test_a_lone_stem_keeps_its_name(self, tmp_path):
        _touch(tmp_path, "lone/photo.jpg")
        assert _out(tmp_path, "lone/photo.jpg") == "/out/lone/photo.avif"

    def test_a_shared_stem_folds_the_source_extension_in(self, tmp_path):
        _touch(tmp_path, "clash/photo.jpg", "clash/photo.png")
        assert _out(tmp_path, "clash/photo.jpg") == "/out/clash/photo-jpg.avif"
        assert _out(tmp_path, "clash/photo.png") == "/out/clash/photo-png.avif"

    def test_the_two_colliding_sources_map_to_different_outputs(self, tmp_path):
        _touch(tmp_path, "clash/photo.jpg", "clash/photo.png")
        assert _out(tmp_path, "clash/photo.jpg") != \
            _out(tmp_path, "clash/photo.png")

    def test_the_same_input_is_answered_identically_twice(self, tmp_path):
        """Each parallel worker computes it independently, and a re-run has to
        recognise what the last one wrote."""
        _touch(tmp_path, "clash/photo.jpg", "clash/photo.png")
        assert _out(tmp_path, "clash/photo.jpg") == \
            _out(tmp_path, "clash/photo.jpg")

    def test_a_non_image_sibling_does_not_trigger_disambiguation(self,
                                                                 tmp_path):
        """Only the image types this script converts are counted, so a stray
        sidecar cannot rename the output."""
        _touch(tmp_path, "sidecar/photo.jpg", "sidecar/photo.txt",
               "sidecar/photo.xmp")
        assert _out(tmp_path, "sidecar/photo.jpg") == "/out/sidecar/photo.avif"

    def test_an_upper_case_sibling_still_triggers_it(self, tmp_path):
        """Extensions are lower-cased only later, so the count is
        case-tolerant here."""
        _touch(tmp_path, "upper/photo.jpg", "upper/photo.PNG")
        assert _out(tmp_path, "upper/photo.jpg") == "/out/upper/photo-jpg.avif"

    def test_the_upper_case_source_keeps_its_own_spelling(self, tmp_path):
        _touch(tmp_path, "upper/photo.jpg", "upper/photo.PNG")
        assert _out(tmp_path, "upper/photo.PNG") == "/out/upper/photo-PNG.avif"

    def test_an_avif_sibling_counts_towards_the_collision(self, tmp_path):
        """What keeps the answer stable when the conversion writes in place -
        the interaction between the disambiguation and the resume check."""
        _touch(tmp_path, "resumed/photo.jpg", "resumed/photo.avif")
        assert _out(tmp_path, "resumed/photo.jpg") == \
            "/out/resumed/photo-jpg.avif"

    def test_a_top_level_source_needs_no_directory_part(self, tmp_path):
        _touch(tmp_path, "top.jpg")
        assert _out(tmp_path, "top.jpg") == "/out/top.avif"

    def test_a_top_level_collision_is_disambiguated_too(self, tmp_path):
        _touch(tmp_path, "top.jpg", "top.png")
        assert _out(tmp_path, "top.jpg") == "/out/top-jpg.avif"

    def test_a_nested_path_is_mirrored_whole(self, tmp_path):
        _touch(tmp_path, "a/b/c/page.webp")
        assert _out(tmp_path, "a/b/c/page.webp") == "/out/a/b/c/page.avif"

    def test_only_the_last_dot_is_the_extension(self, tmp_path):
        _touch(tmp_path, "tricky/my photo.v2.jpg")
        assert _out(tmp_path, "tricky/my photo.v2.jpg") == \
            "/out/tricky/my photo.v2.avif"

    def test_the_output_extension_is_whatever_was_asked_for(self, tmp_path):
        """The same logic serves the reverse (avif -> jpeg) direction."""
        _touch(tmp_path, "rev/page.avif")
        assert _out(tmp_path, "rev/page.avif", "jpg") == "/out/rev/page.jpg"


# What each encoder's own effort setting reads as at the two ends of -s, in that
# encoder's units: the value at the slowest -s first, the fastest second. AVIF
# counts a speed and the other two count an effort, which is why two of these
# pairs run backwards.
_ENDS = {"avif": (0, 9), "webp": (6, 0), "jxl": (9, 1)}

_SLOWEST_SPEED = 0
_FASTEST_SPEED = ci.MAX_SPEED


def _run(image_format="avif", speed=5, quality=60, max_res=ci.UNBOUNDED_EDGE,
         chroma=ci.DEFAULT_CHROMA):
    """A Run carrying the options main() would have settled for these flags.

    Only the encoder arguments are asked of it, so the directories and the
    counter directory are names rather than places.
    """
    options = {
        "crop": False,
        "skipStarved": False,
        "format": image_format,
        "chroma": chroma,
        "quality": quality,
        "effortLevel": ci.FORMATS[image_format].level(speed),
        "fuzzCommand": "10%",
        "maxResCommand": "%dx%s>" % (ci.UNBOUNDED_EDGE, max_res),
    }
    return ci.Run("/in", OUT, "/counters", options, 1)


class TestTheFormatTable:
    """The three formats -e takes, and the -s knob translated into each one."""

    def test_the_table_covers_the_central_list_and_nothing_else(self):
        """enums.IMAGE_CODECS is what the page offers and the check accepts, so
        a codec there with no entry here would be accepted and then crash."""
        assert sorted(ci.FORMATS) == sorted(enums.IMAGE_CODECS)

    def test_every_format_names_its_own_effort_define(self):
        """A define borrowed from another format is silently ignored by
        ImageMagick, so the three cannot share one."""
        efforts = [ci.FORMATS[name].effort for name in ci.FORMATS]
        assert len(set(efforts)) == len(efforts)

    @pytest.mark.parametrize("name", sorted(_ENDS))
    def test_the_slowest_speed_asks_for_the_slowest_encode(self, name):
        assert ci.FORMATS[name].level(_SLOWEST_SPEED) == _ENDS[name][0]

    @pytest.mark.parametrize("name", sorted(_ENDS))
    def test_the_fastest_speed_asks_for_the_fastest_encode(self, name):
        assert ci.FORMATS[name].level(_FASTEST_SPEED) == _ENDS[name][1]

    @pytest.mark.parametrize("name", sorted(_ENDS))
    def test_no_speed_lands_outside_the_encoder_s_own_range(self, name):
        """The whole -s range, not just its ends: a value ImageMagick does not
        accept would only surface as a per-image failure."""
        low, high = sorted(_ENDS[name])
        levels = [ci.FORMATS[name].level(speed)
                  for speed in range(_SLOWEST_SPEED, _FASTEST_SPEED + 1)]
        assert [level for level in levels if not low <= level <= high] == []

    @pytest.mark.parametrize("name", sorted(_ENDS))
    def test_the_translation_never_doubles_back(self, name):
        """Monotone across the whole range, so a -s the user turned DOWN never
        asks for a faster encode than the -s above it."""
        levels = [ci.FORMATS[name].level(speed)
                  for speed in range(_SLOWEST_SPEED, _FASTEST_SPEED + 1)]
        towards_fast = levels if _ENDS[name][0] < _ENDS[name][1] else \
            list(reversed(levels))
        assert towards_fast == sorted(towards_fast)


class TestEncodeArguments:
    def test_the_quality_source_and_size_reach_the_call(self):
        argv = _run()._encode_arguments("page.jpg", "/out/page.avif")
        assert argv[argv.index("-quality") + 1] == "60"
        assert "jpeg:page.jpg" in argv
        assert argv[argv.index("-resize") + 1] == "10000x10000>"
        assert argv[-1] == "/out/page.avif"

    @pytest.mark.parametrize("name", sorted(ci.FORMATS))
    def test_the_depth_is_set_on_the_image_and_not_on_the_read(self, name):
        """Before the source, -depth only changes how the source is read, and
        the file is written at the source's own depth. It has to come after
        every operation on the loaded image and just before the output."""
        argv = _run(name)._encode_arguments(
            "miff:trimmed", "/out/page." + name,
            ["-bordercolor", "white", "-border", "7"])
        assert argv.index("-resize") < argv.index("-depth") \
            == len(argv) - 3

    @pytest.mark.parametrize("name,depth", [("avif", "10"), ("webp", "8"),
                                            ("jxl", "10")])
    def test_each_format_is_written_at_the_depth_it_can_carry(self, name,
                                                              depth):
        argv = _run(name)._encode_arguments("page.jpg", "/out/page." + name)
        assert argv[argv.index("-depth") + 1] == depth

    @pytest.mark.parametrize("name", sorted(ci.FORMATS))
    def test_each_format_names_itself_to_the_encoder(self, name):
        argv = _run(name)._encode_arguments("page.jpg", "/out/page." + name)
        assert argv[argv.index("-format") + 1] == name

    @pytest.mark.parametrize("name,define", [("avif", "heic:speed=5"),
                                             ("webp", "webp:method=3"),
                                             ("jxl", "jxl:effort=5")])
    def test_the_speed_reaches_the_encoder_under_its_own_name(self, name,
                                                              define):
        argv = _run(name)._encode_arguments("page.jpg", "/out/page." + name)
        assert argv[argv.index("-define") + 1] == define

    def test_full_chroma_is_asked_of_the_encoder(self):
        argv = _run(chroma="444")._encode_arguments("page.jpg",
                                                    "/out/page.avif")
        at = argv.index("heic:chroma=444")
        assert argv[at - 1] == "-define"

    def test_the_chroma_is_a_setting_not_an_operation(self):
        """A define read after the source would still apply, but it belongs
        with the other encoder settings, ahead of anything done to the
        image."""
        argv = _run(chroma="444")._encode_arguments("page.jpg",
                                                    "/out/page.avif")
        assert argv.index("heic:chroma=444") < argv.index("jpeg:page.jpg")

    def test_the_encoder_s_own_default_is_not_named(self):
        """-u 420 is what libheif writes anyway, so it is the same call as no
        -u at all."""
        assert _run(chroma="420")._encode_arguments(
            "page.jpg", "/out/page.avif") == _run()._encode_arguments(
            "page.jpg", "/out/page.avif")
        assert not any(word.startswith("heic:chroma")
                       for word in _run()._encode_arguments("page.jpg",
                                                            "/out/page.avif"))

    def test_the_border_sits_between_the_source_and_the_resize(self):
        """Where the crop's restored margin has to go: an operation on the
        loaded image is applied after it is read and before it is scaled."""
        argv = _run("jxl")._encode_arguments(
            "miff:trimmed", "/out/page.jxl",
            ["-bordercolor", "white", "-border", "7"])
        assert argv.index("miff:trimmed") < argv.index("-bordercolor") \
            < argv.index("-resize")

    def test_the_output_path_is_the_last_word(self):
        """ImageMagick reads the last argument as the destination, so nothing
        the extra arguments add may follow it."""
        argv = _run("webp")._encode_arguments(
            "miff:trimmed", "/out/page.webp",
            ["-bordercolor", "white", "-border", "7"])
        assert argv[-1] == "/out/page.webp"

    def test_grayscale_adds_colorspace_gray_and_drops_full_chroma(self):
        argv = _run(chroma="444")._encode_arguments(
            "page.jpg", "/out/page.avif", grayscale=True)
        assert "-colorspace" in argv
        at = argv.index("-colorspace")
        assert argv[at + 1] == "Gray"
        assert argv.index("-resize") < at < argv.index("-depth")
        assert not any(word.startswith("heic:chroma") for word in argv)

    def test_gpu_encode_identifies_chroma_and_splits_grayscale_chunks(
            self, tmp_path, monkeypatch):
        src = tmp_path / "in"
        out = tmp_path / "out"
        cnt = tmp_path / "cnt"
        src.mkdir()
        out.mkdir()
        cnt.mkdir()
        for name in ("01_cover.jpg", "02_page.jpg", "03_page.jpg"):
            (src / name).write_bytes(b"img")
        options = {
            "crop": False, "skipStarved": False, "format": "avif",
            "chroma": "420", "grayscale": "auto", "quality": 60,
            "effortLevel": 5, "fuzzCommand": "10%",
            "maxResCommand": "10000x10000>", "maxHeight": 10000,
            "gpuQuality": 60, "gpuPreset": "turbo",
        }
        state = ci.Run(str(src), str(out), str(cnt), options, 3)
        monkeypatch.setattr(state, "gpu_job",
                            lambda rel: (1_000_000, "", 1000, 1000))
        identified_paths = []

        def fake_identify(encoder, paths):
            identified_paths.extend(paths)
            return {
                str(src / "01_cover.jpg"): {"chroma_p99": 120},
                str(src / "02_page.jpg"): {"chroma_p99": 4,
                                            "chroma_max": 20},
                str(src / "03_page.jpg"): {"chroma_p99": 0,
                                            "chroma_max": 0},
            }

        calls = []

        def fake_encode(encoder, items, workdir, quality, preset,
                        chroma="420", depth=10, extra=(), report=None):
            calls.append((sorted(os.path.basename(i[0]) for i in items),
                          tuple(extra)))
            return list(range(len(items))), 0

        monkeypatch.setattr(ci.av1gpu, "identify_chroma", fake_identify)
        monkeypatch.setattr(ci.av1gpu, "encode_chunk", fake_encode)
        said = []
        monkeypatch.setattr(ci.runlog, "detail", said.append)
        monkeypatch.setattr(ci.runlog, "verbosity",
                            lambda: ci.runlog.VERBOSE)
        monkeypatch.chdir(src)
        left = ci._encode_on_gpu(
            state, ["01_cover.jpg", "02_page.jpg", "03_page.jpg"], 2, "av1gpu")
        assert left == []
        assert sorted(line for line in said if "chroma" in line) == [
            "01_cover.jpg: colour (chroma 120)",
            "02_page.jpg: greys (chroma 4)",
            "03_page.jpg: greys (chroma 0)"]
        assert len(identified_paths) == 3
        assert dict((extra, pages) for pages, extra in calls) == {
            (): ["01_cover.jpg"],
            ("--colorspace", "Gray"): ["02_page.jpg", "03_page.jpg"],
        }

    def test_a_reason_that_cannot_be_kept_costs_no_page(self, tmp_path,
                                                        monkeypatch):
        """The scratch disk is full, or the file is gone."""
        options = {"grayscale": "auto",
                   "grayReasons": str(tmp_path / "gone" / "reasons")}
        monkeypatch.setattr(ci.runlog, "verbosity",
                            lambda: ci.runlog.VERBOSE)
        state = ci.Run(str(tmp_path), str(tmp_path), str(tmp_path), options, 1)
        state._gray_by_name["page.jpg"] = ci.imagegray.STORED_SO
        state._say_gray("page.jpg", str(tmp_path / "page.avif"))

    @pytest.mark.parametrize("asked", [False, True])
    def test_the_info_log_alone_gets_each_reason_once(self, tmp_path,
                                                      monkeypatch, asked):
        """Said here, or left for the run that asked for it to say."""
        reasons, said = tmp_path / "reasons", []
        reasons.touch()
        monkeypatch.setattr(ci.runlog, "verbosity", lambda: ci.runlog.NORMAL)
        monkeypatch.setattr(ci.runlog, "info_level", lambda: ci.runlog.VERBOSE)
        monkeypatch.setattr(ci.runlog, "detail", said.append)
        options = {"grayscale": "auto",
                   "grayReasons": str(reasons) if asked else ""}
        state = ci.Run(str(tmp_path), str(tmp_path), str(tmp_path), options, 1)
        state._gray_by_name["page.jpg"] = ci.imagegray.STORED_SO
        state._say_gray("page.jpg", str(tmp_path / "page.avif"))
        assert (len(said), len(reasons.read_text().splitlines())) == (
            (0, 1) if asked else (1, 0))


class TestTheFormatReachesTheOutputName:
    """disambiguated_output is called with whatever -e settled on, and the
    collision set has to know every one of those extensions."""

    @pytest.mark.parametrize("name", sorted(ci.FORMATS))
    def test_a_lone_stem_takes_the_chosen_extension(self, tmp_path, name):
        _touch(tmp_path, "lone/photo.jpg")
        assert _out(tmp_path, "lone/photo.jpg", name) == \
            os.path.join(OUT, "lone/photo." + name)

    @pytest.mark.parametrize("name", sorted(ci.FORMATS))
    def test_every_written_extension_counts_towards_a_collision(self, tmp_path,
                                                                name):
        """A source already in the target format is what the resume check reads
        back, so it has to keep the disambiguated name stable."""
        _touch(tmp_path, "resumed/photo.jpg", "resumed/photo." + name)
        assert _out(tmp_path, "resumed/photo.jpg", name) == \
            os.path.join(OUT, "resumed/photo-jpg." + name)

    def test_a_jxl_sibling_is_not_mistaken_for_a_sidecar(self, tmp_path):
        assert "jxl" in ci._SAME_STEM and "JXL" in ci._SAME_STEM


class TestAFailedConversion:
    """An image is counted once ImageMagick has written it, not before."""

    def _run(self, tmp_path, status, writes=True):
        counters = tmp_path / "counters"
        counters.mkdir()
        for name in ("current", "converted", "trimmed", "failed"):
            (counters / name).write_text("0")
        options = {"crop": False, "skipStarved": False, "format": "avif",
                   "chroma": ci.DEFAULT_CHROMA, "quality": 60,
                   "effortLevel": 5, "fuzzCommand": "10%",
                   "maxResCommand": "10000x10000>"}
        state = ci.Run(str(tmp_path), str(tmp_path / "out"), str(counters),
                       options, 1)
        def convert(arguments):
            if writes:
                with open(arguments[-1], "w") as out:
                    out.write("avif")
            return status

        state._convert = convert
        return state

    def test_a_conversion_that_fails_is_counted_as_failed(self, tmp_path,
                                                          monkeypatch, capfd):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LOG_VERBOSITY", "quiet")
        state = self._run(tmp_path, status=1)
        state.transcode("page.jpg")
        assert state.counter("converted") == 0
        assert state.counter("failed") == 1
        # Said even under -q, as every error is.
        assert "FAILED: page.jpg" in capfd.readouterr().err

    def test_one_that_succeeds_is_counted_as_converted(self, tmp_path,
                                                       monkeypatch):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, status=0)
        state.transcode("page.jpg")
        assert (state.counter("converted"), state.counter("failed")) == (1, 0)

    def test_an_exit_0_that_wrote_nothing_is_a_failure_too(self, tmp_path,
                                                           monkeypatch):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, status=0, writes=False)
        state.transcode("page.jpg")
        assert (state.counter("converted"), state.counter("failed")) == (0, 1)


    def test_a_killed_encode_leaves_no_output_to_be_taken_as_done(
            self, tmp_path, monkeypatch):
        """The encoder writes beside the output under a name of its own, and
        only a finished file is moved onto the output's, so the next run's
        "already done" can only ever see a whole image."""
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, status=-9)
        state.transcode("page.jpg")
        assert os.listdir(tmp_path / "out") == []
        assert state.counter("failed") == 1

    @pytest.mark.parametrize("worker", ["transcode", "reverse_to_jpeg"])
    def test_the_source_is_read_by_the_coder_its_name_implies(
            self, tmp_path, monkeypatch, worker):
        """Left to itself ImageMagick goes by the content, and would draw a
        page.jpg that holds SVG; named "jpeg:", it is read as a JPEG or not
        at all."""
        (tmp_path / "page.jpg").write_bytes(b"<svg/>")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, status=0)
        given = []
        convert = state._convert
        state._convert = lambda arguments: given.append(arguments) \
            or convert(arguments)
        state._identify = lambda arguments: given.append(arguments) or ""
        getattr(state, worker)("page.jpg")
        assert given and all("jpeg:page.jpg" in arguments
                             and "page.jpg" not in arguments
                             for arguments in given), given

    def test_what_a_killed_run_left_staged_is_cleared(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / (ci.PARTIAL_PREFIX + "12-page.avif")).write_text("")
        (tmp_path / "sub" / "page.avif").write_text("avif")
        ci._drop_partials(str(tmp_path))
        assert os.listdir(tmp_path / "sub") == ["page.avif"]

    def test_a_finished_encode_is_moved_onto_the_output(self, tmp_path,
                                                        monkeypatch):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, status=0)
        state.transcode("page.jpg")
        assert os.listdir(tmp_path / "out") == ["page.avif"]
        assert (tmp_path / "out" / "page.avif").read_text() == "avif"


class TestAnEncoderThatDiesOfMemory:
    """The kernel's out-of-memory killer, or a wrapper that answers it as 137:
    the image is failed as any other, but the line says what killed it, with
    the size of the image that cost it."""

    def _run(self, tmp_path, status, pixels):
        counters = tmp_path / "counters"
        counters.mkdir()
        for name in ("current", "converted", "trimmed", "failed"):
            (counters / name).write_text("0")
        options = {"crop": False, "skipStarved": False, "format": "avif",
                   "chroma": ci.DEFAULT_CHROMA, "quality": 60,
                   "effortLevel": 5, "fuzzCommand": "10%",
                   "maxResCommand": "10000x10000>"}
        state = ci.Run(str(tmp_path), str(tmp_path / "out"), str(counters),
                       options, 1)
        state._convert = lambda arguments: status
        state._pixels = lambda source: pixels
        return state

    @pytest.mark.parametrize("status", [-9, 137])
    def test_the_failure_line_says_killed_and_names_the_size(self, tmp_path,
                                                             monkeypatch,
                                                             capfd, status):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, status, 1_500_000)
        state.transcode("page.jpg")
        assert state.counter("failed") == 1
        assert ("FAILED (killed, probably out of memory, 1.5 MP): "
                "page.jpg") in capfd.readouterr().err

    def test_without_a_size_the_line_says_killed_only(self, tmp_path,
                                                      monkeypatch, capfd):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, -9, 0)
        state.transcode("page.jpg")
        assert ("FAILED (killed, probably out of memory): page.jpg"
                in capfd.readouterr().err)

    @pytest.mark.parametrize("status", [1, 3])
    def test_an_ordinary_failure_stays_ordinary(self, tmp_path, monkeypatch,
                                                capfd, status):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state = self._run(tmp_path, status, 1_500_000)
        state.transcode("page.jpg")
        err = capfd.readouterr().err
        assert "FAILED: page.jpg" in err
        assert "out of memory" not in err


class TestThePoolSizeIsCappedByTheRAM:
    """The default pool: what the cores allow, capped by what the RAM holds of
    the largest image, said under -v with what bounded it."""

    def _state(self, tmp_path, sizes):
        counters = tmp_path / "counters"
        counters.mkdir()
        state = ci.Run(str(tmp_path), "/out", str(counters), {}, len(sizes))
        state._pixels = lambda source: sizes.get(source, 0)
        return state

    @pytest.fixture
    def said(self, monkeypatch):
        lines = []
        monkeypatch.setattr(ci.runlog, "detail", lines.append)
        return lines

    def test_the_ram_caps_the_pool(self, tmp_path, monkeypatch, said):
        monkeypatch.setattr(ci, "_mem_available", lambda: 100 * 10**9)
        state = self._state(tmp_path, {"big.jpg": 2_500_000_000})
        # 2.5e9 pixels at 8 bytes a pixel is 20 GB: the RAM fits 5 of it.
        assert ci._default_jobs(state, ["big.jpg"], 8, 4.0) == 5
        assert said == ["5 encoder(s) at once - the RAM fits 5 of the "
                        "largest image (20.00 GB at 8 bytes a pixel), fewer "
                        "than the 8 the %d core(s) allow"
                        % runlog.cpu_count()]

    def test_when_one_copy_does_not_fit_one_encoder_still_runs(self,
                                                               tmp_path,
                                                               monkeypatch,
                                                               said):
        monkeypatch.setattr(ci, "_mem_available", lambda: 10 * 10**9)
        state = self._state(tmp_path, {"big.jpg": 2_500_000_000})
        assert ci._default_jobs(state, ["big.jpg"], 8, 4.0) == 1
        assert said == ["1 encoder(s) at once - the RAM fits 0 of the "
                        "largest image (20.00 GB at 8 bytes a pixel), fewer "
                        "than the 8 the %d core(s) allow"
                        % runlog.cpu_count()]

    def test_the_cores_bound_when_the_ram_holds_more(self, tmp_path,
                                                     monkeypatch, said):
        monkeypatch.setattr(ci, "_mem_available", lambda: 10**12)
        state = self._state(tmp_path, {"a.jpg": 1_500_000,
                                       "b.jpg": 1_500_000})
        assert ci._default_jobs(state, ["a.jpg", "b.jpg"], 8, 4.0) == 8
        assert said == ["8 encoder(s) at once - %d core(s), 4 thread(s) a "
                        "conversion; the RAM fits 83333 of the largest image"
                        % runlog.cpu_count()]

    def test_without_a_readable_ram_the_cores_decide(self, tmp_path,
                                                     monkeypatch, said):
        monkeypatch.setattr(ci, "_mem_available", lambda: 0)
        state = self._state(tmp_path, {"a.jpg": 1_500_000})
        assert ci._default_jobs(state, ["a.jpg"], 8, 4.0) == 8
        assert said == ["8 encoder(s) at once - %d core(s), 4 thread(s) a "
                        "conversion" % runlog.cpu_count()]

    def test_without_sizes_the_cores_decide_too(self, tmp_path, monkeypatch,
                                                said):
        monkeypatch.setattr(ci, "_mem_available", lambda: 10**12)
        state = self._state(tmp_path, {"a.jpg": 0})
        assert ci._default_jobs(state, ["a.jpg"], 8, 4.0) == 8
        assert "RAM" not in said[0]


class TestTheStarvedSkip:
    """The -a decision, which is what this command does INSTEAD of converting.

    The verdict itself belongs to imagebitrate and is pinned there; what is
    pinned here is that the flag reaches the decision, that a skipped image
    leaves no output, and that the two exemptions - -a and -r - are exemptions.
    """

    def _run(self, tmp_path, verdict, skip_starved=True):
        """A Run over one image, with the model's answer stood in for: the
        conversion path is what is under test, not the arithmetic."""
        counters = tmp_path / "counters"
        counters.mkdir()
        for name in ("current", "converted", "trimmed", "blank", "starved",
                     "alreadyDone", "notFound"):
            (counters / name).write_text("0")
        options = {
            "crop": False,
            "skipStarved": skip_starved,
            "format": "avif",
            "chroma": ci.DEFAULT_CHROMA,
            "quality": 60,
            "effortLevel": 5,
            "fuzzCommand": "10%",
            "maxResCommand": "10000x10000>",
        }
        state = ci.Run(str(tmp_path), str(tmp_path / "out"), str(counters),
                       options, 1)
        state._starved_judgement = lambda relative: (verdict, "")
        converted = []

        def convert(arguments):
            # What ImageMagick would leave: the image, at the last argument.
            converted.append(arguments)
            with open(arguments[-1], "w") as out:
                out.write("avif")
            return 0

        state._convert = convert
        return state, converted

    def test_a_starved_image_is_not_converted(self, tmp_path, monkeypatch):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state, converted = self._run(tmp_path, verdict=True)
        state.transcode("page.jpg")
        assert converted == []
        assert state.counter("starved") == 1
        assert not (tmp_path / "out" / "page.avif").exists()

    def test_one_that_is_not_starved_is(self, tmp_path, monkeypatch):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state, converted = self._run(tmp_path, verdict=False)
        state.transcode("page.jpg")
        assert len(converted) == 1
        assert state.counter("converted") == 1

    def test_and_neither_is_asked_when_the_run_was_told_to_convert_everything(
            self, tmp_path, monkeypatch):
        """-a: the question is not asked at all, so an image the model would
        have refused is converted with the rest."""
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        state, converted = self._run(tmp_path, verdict=True,
                                     skip_starved=False)
        state.transcode("page.jpg")
        assert len(converted) == 1
        assert state.counter("starved") == 0

    def test_an_image_that_could_not_be_measured_is_converted(self, tmp_path,
                                                              monkeypatch):
        """The same answer convert-video's -t gives an unreadable source: the
        check exists to avoid pointless work, and refusing a conversion over a
        missing measurement would lose one worth doing."""
        image = tmp_path / "page.jpg"
        image.write_bytes(b"not an image at all")
        monkeypatch.chdir(tmp_path)
        assert ci.Run(str(tmp_path), str(tmp_path / "out"), "/counters",
                      {}, 1).starved("page.jpg") is False

    def test_a_starved_image_says_what_it_was_judged_on_under_verbose(
            self, tmp_path, monkeypatch, capfd):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LOG_VERBOSITY", "verbose")
        note = ("already starved - it is 20.5 kB, and 40.0 kB would be "
                "adequate for a jpeg at 1000x1500, colour, so re-encoding "
                "can only make it worse")
        state, converted = self._run(tmp_path, verdict=True)
        state._starved_judgement = lambda relative: (True, note)
        state.transcode("page.jpg")
        assert converted == []
        assert "page.jpg: %s" % note in capfd.readouterr().err

    def test_a_conversion_says_why_it_was_not_starved_under_verbose(
            self, tmp_path, monkeypatch, capfd):
        (tmp_path / "page.jpg").write_bytes(b"x")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LOG_VERBOSITY", "verbose")
        note = ("not starved - it is 40.0 kB, and 40.0 kB would be adequate "
                "for a jpeg at 1000x1500, colour")
        state, converted = self._run(tmp_path, verdict=False)
        state._starved_judgement = lambda relative: (False, note)
        state.transcode("page.jpg")
        assert len(converted) == 1
        assert "page.jpg: %s" % note in capfd.readouterr().err


class TestTheStarvedFigures:
    """The check's own answer, with the figures it was reached on: the size
    the image is, and the size its format at its size would need - or what
    was missing when the check could not be reached."""

    def _state(self, tmp_path, monkeypatch, figures):
        (tmp_path / "page.jpg").write_bytes(b"x")
        monkeypatch.chdir(tmp_path)
        import medialib.lib.imagebitrate as ib
        monkeypatch.setattr(ib, "image_adequacy_figures",
                            lambda path, detail="", size_bytes=None: figures)
        return ci.Run(str(tmp_path), str(tmp_path / "out"), "/counters",
                      {"skipStarved": True}, 1)

    def test_a_starved_image_says_what_it_is_and_what_it_would_need(
            self, tmp_path, monkeypatch):
        state = self._state(tmp_path, monkeypatch,
                            (adequacy.STARVED, 20480, 40000, "jpeg", 1000,
                             1500, "colour"))
        starved, note = state._starved_judgement("page.jpg")
        assert starved is True
        assert note == ("already starved - it is 20.5 kB, and 40.0 kB would "
                        "be adequate for a jpeg at 1000x1500, colour, so "
                        "re-encoding can only make it worse")

    def test_one_that_is_not_starved_says_so_with_the_same_figures(
            self, tmp_path, monkeypatch):
        state = self._state(tmp_path, monkeypatch,
                            (adequacy.ADEQUATE, 40000, 40000, "png", 100,
                             100, "grey"))
        starved, note = state._starved_judgement("page.jpg")
        assert starved is False
        assert note == ("not starved - it is 40.0 kB, and 40.0 kB would be "
                        "adequate for a png at 100x100, grey")

    @pytest.mark.parametrize("figures,note", [
        ((adequacy.UNKNOWN, 0, "", "", 0, 0, ""),
         "the starved check was not reached - its header could not be "
         "read, so it is converted"),
        ((adequacy.UNKNOWN, 0, "", "jpeg", 1000, 1500, "colour"),
         "the starved check was not reached - its size could not be "
         "read, so it is converted"),
        ((adequacy.UNKNOWN, 1000, "", "tiff", 100, 100, "colour"),
         "the starved check was not reached - the model has no "
         "requirement for a tiff at 100x100, so it is converted")])
    def test_a_check_that_cannot_be_reached_says_what_was_missing(
            self, tmp_path, monkeypatch, figures, note):
        state = self._state(tmp_path, monkeypatch, figures)
        starved, got = state._starved_judgement("page.jpg")
        assert starved is False
        assert got == note


class TestTheOptionsAreSettledUpFront:
    """Both new checks refuse the run before an image is touched, because
    neither mistake would show up until deep inside it."""

    @staticmethod
    def _parse(*argv):
        return clioptions.parse(ci.spec("convert-images"), list(argv))

    @pytest.mark.parametrize("name", sorted(enums.IMAGE_CODECS))
    def test_each_offered_format_is_accepted(self, name):
        assert self._parse("-e", name, "in", "out").values["outputFormat"] \
            == name

    def test_a_format_no_encoder_here_writes_is_refused(self):
        with pytest.raises(clioptions.UsageError) as refusal:
            self._parse("-e", "gif", "in", "out")
        assert ", ".join(enums.IMAGE_CODECS) in refusal.value.message

    def test_every_format_the_page_offers_is_accepted(self):
        """Read off the page a reader sees, so a format offered there and
        refused by the check is a refusal of what the page told them to type."""
        page = clioptions.page(ci.spec("convert-images"))
        line = next(line for line in page.splitlines()
                    if "output encoding:" in line)
        offered = re.split(r", | or ", line.split("output encoding:")[1]
                           .split(", default")[0].strip())
        assert len(offered) > 1
        for name in offered:
            assert self._parse("-e", name, "in", "out").values["outputFormat"] \
                == name

    def test_the_long_form_is_the_same_option(self):
        assert self._parse("--encoding=jxl", "in", "out").values["outputFormat"] \
            == "jxl"

    def test_the_starved_skip_is_on_unless_a_flag_turns_it_off(self):
        assert "a" not in self._parse("in", "out").given
        assert "a" in self._parse("-a", "in", "out").given
        assert "a" in self._parse("--always", "in", "out").given

    def test_a_speed_that_is_not_a_number_is_refused(self):
        """Every format's effort setting is derived from -s arithmetically, so
        a non-number would be a traceback rather than a refusal."""
        with pytest.raises(clioptions.UsageError):
            self._parse("-s", "fast", "in", "out")

    @pytest.mark.parametrize("speed", ["-1", "10", "11"])
    def test_a_speed_outside_the_range_is_refused(self, speed):
        """10 is the one that matters. The AVIF encoder REFUSES it rather than
        clamping - it writes a zero-byte file and says "Invalid parameter
        value" - so a run that accepted it would produce a tree of empty
        images with stderr silenced."""
        with pytest.raises(clioptions.UsageError):
            self._parse("-s", speed, "in", "out")

    def test_the_top_of_the_range_is_accepted(self):
        assert self._parse("-s", str(ci.MAX_SPEED), "in",
                           "out").values["speedPreset"] == str(ci.MAX_SPEED)

    @pytest.mark.parametrize("chroma", ["420", "444"])
    def test_each_chroma_is_accepted(self, chroma):
        assert self._parse("-u", chroma, "in", "out").values["chroma"] == chroma
        assert self._parse("--chroma=" + chroma, "in",
                           "out").values["chroma"] == chroma

    @pytest.mark.parametrize("chroma", ["422", "full", "4:4:4"])
    def test_any_other_chroma_is_refused(self, chroma):
        with pytest.raises(clioptions.UsageError):
            self._parse("-u", chroma, "in", "out")

    def test_the_chroma_default_is_the_encoder_s_own(self):
        assert self._parse("in", "out").values["chroma"] == ""

    @pytest.mark.parametrize("argv,named", [
        (["-u", "444", "-e", "webp"], "webp"),
        (["-u", "420", "-e", "jxl"], "jxl"),
        (["-u", "444", "-r"], "jpeg"),
    ])
    def test_full_chroma_is_refused_where_there_is_no_avif_to_write(
            self, tmp_path, capsys, argv, named):
        """Accepted and ignored, it would read as a run that did what it was
        asked. The refusal names what the run would have written instead."""
        source, target = tmp_path / "in", tmp_path / "out"
        source.mkdir()
        (source / "page.jpg").write_bytes(b"not looked at")
        assert ci.main([*argv, str(source), str(target)]) == 1
        error = capsys.readouterr().err
        assert "-u only applies when writing avif, not %s." % named in error
        assert "Nothing was changed." in error
        assert not target.exists()

    @pytest.mark.parametrize("mode", ["auto", "off", "always"])
    def test_each_grayscale_mode_is_accepted(self, mode):
        assert self._parse("-g", mode, "in", "out").values["grayscale"] == mode
        assert self._parse("--grayscale=" + mode, "in",
                           "out").values["grayscale"] == mode

    @pytest.mark.parametrize("mode", ["on", "mono", "400"])
    def test_any_other_grayscale_mode_is_refused(self, mode):
        with pytest.raises(clioptions.UsageError):
            self._parse("-g", mode, "in", "out")

    def test_grayscale_is_refused_with_reverse(self, tmp_path, capsys):
        source, target = tmp_path / "in", tmp_path / "out"
        source.mkdir()
        (source / "page.avif").write_bytes(b"not looked at")
        assert ci.main(["-g", "always", "-r", str(source), str(target)]) == 1
        assert "-g does not apply with -r." in capsys.readouterr().err
        assert not target.exists()

    def test_no_format_given_leaves_the_default_to_the_run(self):
        assert self._parse("in", "out").values["outputFormat"] == ""


class TestTheFooter:
    """The closing report counts what was encoded, and gives the breakdown only
    when there is more to it than "all of them"."""

    @pytest.fixture
    def footer(self, tmp_path, capsys, monkeypatch):
        # No stats file: that is the caller's record, not this report.
        monkeypatch.delenv("imageStatsFile", raising=False)

        def run(total, **counts):
            for name, count in counts.items():
                (tmp_path / name).write_text(str(count))
            state = ci.Run("/in", OUT, str(tmp_path), {}, total)
            ci._print_footer(state, time.time(), False)
            return capsys.readouterr().err
        return run

    def test_a_run_that_converted_everything_says_it_in_one_line(self, footer):
        out = footer(3, converted=3)
        assert "Converted 3 images in " in out
        assert "seconds per image" in out
        assert "converted: " not in out

    def test_a_skip_makes_it_a_share_with_the_breakdown(self, footer):
        out = footer(4, converted=2, trimmed=1, alreadyDone=1)
        assert "Converted 3 of 4 images in " in out
        assert "already done: 1 (25.0%)" in out
        assert "trimmed: 1 (25.0%)" in out

    def test_nothing_encoded_gives_no_time_per_image(self, footer):
        out = footer(2, alreadyDone=2)
        assert "Converted 0 of 2 images in " in out
        assert "seconds per image" not in out
        assert "already done: 2 (100.0%)" in out


class TestARunWithOnlyEmptyImagesIsRefusedUntouched:
    """A folder whose every image is a 0-byte file has nothing to convert, and
    is refused BEFORE the preparation that would prune and lower-case it: what a
    user is told "nothing was changed" about has to be what they left there."""

    @pytest.fixture
    def refused(self, sandbox, tmp_path):
        sandbox.with_tool("fdupes", "exit 0")
        folder = tmp_path / "in"
        (folder / "Chapter").mkdir(parents=True)
        (folder / "cover.jpg").write_bytes(b"")
        (folder / "Chapter" / "01.PNG").write_bytes(b"")
        before = blackbox.tree_of(folder)
        done = sandbox.run("convert-images", folder, tmp_path / "out")
        return done, folder, before, blackbox.tree_of(folder)

    @pytest.mark.stubbed
    def test_it_exits_non_zero_and_says_there_was_nothing(self, refused):
        done, folder, _, _ = refused
        log = done.stdout + done.stderr
        assert done.returncode != 0, log
        assert "nothing" in log.lower(), log
        assert str(folder) in log, log

    @pytest.mark.stubbed
    def test_the_input_is_left_exactly_as_it_was(self, refused):
        _, _, before, after = refused
        assert after == before


class TestAQuietRun:
    """-q leaves out the per-image lines and the closing report; the stats
    record a calling run sums is a result, and is written all the same."""

    @pytest.fixture
    def run(self, sandbox, tmp_path):
        sandbox.with_tool("fdupes", "exit 0")
        sandbox.with_tool("identify", 'echo "1000 1500"')
        sandbox.with_tool("convert", 'out="${!#}"; echo converted > "$out"')
        folder = tmp_path / "in"
        folder.mkdir()
        (folder / "cover.jpg").write_text("a page")
        (folder / "back.jpg").write_text("another page")
        stats = tmp_path / "stats"
        done = sandbox.run("convert-images", "-q", folder, tmp_path / "out",
                           env={"imageStatsFile": str(stats)})
        return sandbox, done, folder, tmp_path / "out", stats

    @pytest.mark.stubbed
    def test_both_images_are_converted_without_a_line_of_their_own(self, run):
        _, done, _, out, _ = run
        log = done.stdout + done.stderr
        assert done.returncode == 0, log
        assert blackbox.tree_of(out) == ["back.avif", "cover.avif"]
        assert "CONV: " not in log, log
        assert "Converted 2 images in " not in log, log
        assert "seconds per image" not in log, log
        assert done.stdout == "", done.stdout

    @pytest.mark.stubbed
    def test_the_stats_record_is_still_written(self, run):
        _, _, _, _, stats = run
        assert stats.read_text().split()[:2] == ["2", "2"]

    @pytest.mark.stubbed
    def test_a_rerun_does_not_announce_its_skips(self, run):
        sandbox, _, folder, out, _ = run
        again = sandbox.run("convert-images", "-q", folder, out)
        log = again.stdout + again.stderr
        assert again.returncode == 0, log
        assert "SKIP (already done)" not in log, log
        assert "already done: 2" not in log, log


class TestThePoolSizeIsSaidAtStartup:
    """The width the pool was settled at, and what bounded it, is on the
    record before the pool starts, under -v; at the ordinary verbosity the
    run says nothing about its own width."""

    @pytest.fixture
    def run(self, sandbox, tmp_path):
        sandbox.with_tool("fdupes", "exit 0")
        sandbox.with_tool("identify", 'echo "1000 1500"')
        sandbox.with_tool("convert", 'out="${!#}"; echo converted > "$out"')
        folder = tmp_path / "in"
        folder.mkdir()
        (folder / "page.jpg").write_text("a page")
        return lambda *flags: sandbox.run("convert-images", *flags, folder,
                                          tmp_path / "out")

    @pytest.mark.stubbed
    def test_under_verbose_the_width_and_its_bound_are_said(self, run):
        done = run("-v")
        log = done.stdout + done.stderr
        assert done.returncode == 0, log
        line = re.search(r"\d+ encoder\(s\) at once - .+", log)
        assert line, log
        # A startup line: it is said before the first image is encoded.
        assert line.start() < log.index("CONV: page.jpg")

    @pytest.mark.stubbed
    def test_at_the_ordinary_verbosity_the_width_is_not_said(self, run):
        done = run()
        log = done.stdout + done.stderr
        assert done.returncode == 0, log
        assert "encoder(s) at once" not in log, log

    @pytest.mark.stubbed
    def test_an_asked_width_is_said_as_asked(self, run):
        done = run("-j", "1", "-v")
        log = done.stdout + done.stderr
        assert done.returncode == 0, log
        assert "1 encoder(s) at once - what -j asked for" in log, log


class TestATrimThatCannotBeMeasured:
    """-c measures the page, trims it, and measures the trim. A page whose trim
    gives no size back is still converted, untrimmed: the same answer a page
    gets when it cannot be measured at all."""

    @pytest.mark.parametrize("answer", ["", "not a size", "800 tall"])
    def test_the_page_is_converted_whole(self, tmp_path, answer, monkeypatch):
        # The encode is stood in for, so the image it would write is too.
        monkeypatch.setattr(ci, "_written", lambda path: True)
        monkeypatch.setattr(ci.os, "replace", lambda *_a: None)
        counters = tmp_path / "counters"
        counters.mkdir()
        state = _run()
        state.counter_dir = str(counters)
        answers = iter(["1000 1500", answer])
        state._identify = lambda arguments: next(answers)
        converted = []
        state._convert = lambda arguments: converted.append(arguments) or 0
        state.crop_convert("page.jpg")
        expected = state._encode_arguments("page.jpg", OUT + "/page.avif")
        # Written under its staged name, beside the output.
        assert converted[-1][:-1] == expected[:-1]
        assert converted[-1][-1] == ci._staged_output(OUT + "/page.avif")
        assert state.counter("converted") == 1


class TestADecidedCrop:
    """A page whose crop the calling run decided (imageCropBoxes) is cut to
    that box instead of being trimmed - the trim is never measured."""

    def test_the_page_is_cut_to_the_box(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ci, "_written", lambda path: True)
        monkeypatch.setattr(ci.os, "replace", lambda *_a: None)
        counters = tmp_path / "counters"
        counters.mkdir()
        state = _run()
        state.counter_dir = str(counters)
        state.options["cropBoxes"] = {"page.jpg": (900, 1400, 30, 40)}
        state._identify = lambda arguments: "1000 1500"
        converted = []
        state._convert = lambda arguments: converted.append(arguments) or 0
        state.crop_convert("Page.JPG")
        assert len(converted) == 1, converted
        call = converted[0]
        assert call[call.index("-crop") + 1] == "900x1400+30+40"
        assert "-trim" not in call
        assert state.counter("trimmed") == 1

    def test_the_boxes_are_read_by_lower_cased_name(self, tmp_path):
        boxes = tmp_path / "crops.json"
        boxes.write_text(json.dumps({"Sub/Page.jpg": [9, 8, 7, 6],
                                     "bad": [1, 2]}))
        assert ci._crop_boxes(str(boxes)) == {
            os.path.normpath("sub/page.jpg"): (9, 8, 7, 6)}
        assert ci._crop_boxes("") == {}
        assert ci._crop_boxes(str(tmp_path / "missing.json")) == {}


# A 1000 x 1500 page: 1% is 10 x 15, 20% is 200 x 300, 99% is 990 x 1485.
_W, _H = 1000, 1500
_LIGHT = "srgb(240,232,208)"


def _light():
    return _LIGHT, ci.LIGHTNESS_THRESHOLD


class TestTheTrimVerdict:
    """What a -c trim meant, read from how much it took off each edge."""

    pytestmark = pytest.mark.pure

    @pytest.mark.parametrize("cut,verdict", [
        ((_W, _H), "converted"),            # nothing came off
        ((990, 1485), "trimmed"),           # exactly the 1% floor on both
        ((991, 1485), "converted"),         # a pixel under it across
        ((990, 1486), "converted"),         # a pixel under it down
        ((800, 1200), "trimmed"),           # exactly the 20% ceiling on both
        ((799, 1200), "converted"),         # a pixel over it across
        ((800, 1199), "converted"),         # a pixel over it down
        ((10, _H), "converted"),            # exactly 99% across is not blank
        ((9, _H), "blank"),                 # past it is
        ((_W, 14), "blank"),                # down as well as across
        ((0, 0), "blank"),                  # all border: ImageMagick's 0x0
        ((0, _H), "converted"),             # two colours split across:
        ((_W, 0), "converted"),             #   the edges met, nothing blank
        (None, "converted"),                # the trim could not be measured
    ])
    def test_the_share_that_came_off_decides(self, cut, verdict):
        assert ci.trim_verdict(_W, _H, cut, _light)[0] == verdict

    def test_a_margin_keeps_the_corner_s_colour_and_a_thin_border(self):
        """The border given back is 1% of the page's shorter edge, and the
        corners' reading comes back with it: the figure the verdict was
        reached on."""
        assert ci.trim_verdict(_W, _H, (900, 1400), _light) == (
            "trimmed", _LIGHT, 10, ci.LIGHTNESS_THRESHOLD)

    def test_the_note_says_what_the_verdict_was_reached_on(self):
        """The how-much and the corners - the figures a -v line states,
        one wording per verdict the trim can reach."""
        cases = [
            ((900, 1400), _light,
             "trimmed 1000x1500 to 900x1400 - the corners read "
             "srgb(240,232,208) at 80, 10 px of margin given back"),
            ((990, 1486), _light,
             "converted whole - the trim took 0.9% of the height, short of "
             "the 1% that would be a margin"),
            ((800, 1199), _light,
             "converted whole - the trim took 20.1% of the height, past "
             "the 20% that would be a margin"),
            ((9, 1500), _light,
             "blank - the trim took 99.1% of the width and 0.0% of the "
             "height, past the 99% that leaves a page"),
            (None, _light,
             "converted whole - the trim could not be measured, so the "
             "page was encoded as stored"),
        ]
        for cut, corner, want in cases:
            verdict, colour, border, lightness = ci.trim_verdict(
                _W, _H, cut, corner)
            assert ci._trim_note(_W, _H, cut, verdict, colour, border,
                                 lightness) == want

    def test_the_note_names_the_corner_that_kept_it_whole(self):
        """A margin in the band but read dark: the note says what it read as,
        as does one whose corners could not be read at all."""
        def dark():
            return ("srgb(35,31,32)", 12.9412)
        verdict, colour, border, lightness = ci.trim_verdict(
            _W, _H, (800, 1200), dark)
        assert verdict == "converted"
        assert ci._trim_note(_W, _H, (800, 1200), verdict, colour, border,
                             lightness) == \
            ("converted whole - the trim took 20.0% of the width and 20.0% "
             "of the height, but the corners read srgb(35,31,32) at 13, "
             "dark for the 80% that is paper")
        verdict, colour, border, lightness = ci.trim_verdict(
            _W, _H, (800, 1200), lambda: None)
        assert ci._trim_note(_W, _H, (800, 1200), verdict, colour, border,
                             lightness) == \
            ("converted whole - the trim took 20.0% of the width and 20.0% "
             "of the height, and the corners could not be read")

    @pytest.mark.parametrize("corner,verdict", [
        ((_LIGHT, ci.LIGHTNESS_THRESHOLD), "trimmed"),
        (("srgb(203,203,203)", 79.6078), "converted"),
        (("srgb(35,31,32)", 12.9412), "converted"),
        (None, "converted"),
    ], ids=["light", "just-under", "dark", "unmeasured"])
    def test_a_margin_is_only_one_when_its_corner_is_light(self, corner,
                                                           verdict):
        """A dark edge is part of the picture, not paper around it."""
        assert ci.trim_verdict(_W, _H, (900, 1400),
                               lambda: corner)[0] == verdict

    @pytest.mark.parametrize("cut", [(_W, _H), (9, _H), (700, 1000), None])
    def test_the_corner_is_only_asked_about_a_margin(self, cut):
        """It costs a call of its own, per page."""
        def corner():
            raise AssertionError("the corner was asked")
        ci.trim_verdict(_W, _H, cut, corner)


def _corners(*lines):
    return "".join(line + "\n" for line in lines)


_WHITE = "srgb(255,255,255) 100"
_INK = "srgb(35,31,32) 12.9412"


class TestTheCornerProbe:
    """Four `<colour> <lightness>` lines as ImageMagick prints them for the
    page's corners, read as the margin they surround."""

    pytestmark = pytest.mark.pure

    @pytest.mark.parametrize("text,corner", [
        (_corners(*[_WHITE] * 4), ("srgb(255,255,255)", 100.0)),
        (_corners(*["gray(204) 80"] * 4), ("gray(204)", 80.0)),
        # a picture running off one corner, or a speck on it, is outvoted
        (_corners(_INK, _WHITE, _WHITE, _WHITE), ("srgb(255,255,255)", 100.0)),
        (_corners(_WHITE, _WHITE, _WHITE, _INK), ("srgb(255,255,255)", 100.0)),
        # two dark corners are a dark edge
        (_corners(_INK, _WHITE, _INK, _WHITE), ("srgb(35,31,32)", 12.9412)),
        # three light corners: the darkest of them speaks for the margin
        (_corners(_WHITE, "srgb(238,238,238) 93.3333", _INK, _WHITE),
         ("srgb(238,238,238)", 93.3333)),
    ], ids=["white", "grey", "one-dark-corner", "another-dark-corner",
            "dark-edge", "the-darkest-light-one"])
    def test_the_answer_is_read(self, text, corner):
        assert ci._parse_corners(text) == corner

    @pytest.mark.parametrize("text", [
        "",
        _corners(*[_WHITE] * 3),
        _corners(*[_WHITE] * 5),
        _corners(_WHITE, _WHITE, _WHITE, "srgb(255,255,255)"),
        _corners(_WHITE, _WHITE, _WHITE, "srgb(255,255,255) nan"),
        _corners(_WHITE, _WHITE, _WHITE, "srgb(255,255,255) light"),
    ], ids=["nothing", "three", "five", "no-lightness", "nan", "not-a-number"])
    def test_anything_else_is_unmeasured(self, text):
        assert ci._parse_corners(text) is None


class TestTheCpuTrimOfACardPage:
    """A page listed for the card to trim that the CPU encodes after all gets
    the trim decided there, as if it had never been the card's."""

    pytestmark = pytest.mark.pure

    def _entry(self):
        return {"input": "/in/page.jpg", "output": "/out/page.avif",
                "size": [_W, _H], "fuzz": "10%",
                "cpu": ["magick", "-quality", "45", "jpeg:/in/page.jpg",
                        "-resize", "10000x2960>", "/out/page.avif"]}

    @pytest.mark.parametrize("box,verdict,note", [
        ((900, 1400, 50, 50), "trimmed",
         "trimmed 1000x1500 to 900x1400 - the corners read "
         "srgb(240,232,208) at 80, 10 px of margin given back"),
        ((_W, _H, 0, 0), "converted",
         "converted whole - the trim took 0.0% of the width, short of the "
         "1% that would be a margin and 0.0% of the height, short of the "
         "1% that would be a margin"),
        ((5, 5, 0, 0), "blank",
         "blank - the trim took 99.5% of the width and 99.7% of the "
         "height, past the 99% that leaves a page"),
        (None, "converted",
         "converted whole - the trim could not be measured, so the page "
         "was encoded as stored")])
    def test_the_verdict_the_call_and_the_figures(self, monkeypatch, box,
                                                  verdict, note):
        asked = []

        def measure(source, fuzz, width, height):
            asked.append((source, fuzz, width, height))
            return box, _light()
        monkeypatch.setattr(ci, "box_and_corners", measure)
        entry = self._entry()
        argv, got, figures = ci.cpu_trim(entry)
        assert got == verdict and asked == [("/in/page.jpg", "10%", _W, _H)]
        assert figures == note
        if verdict == "blank":
            assert argv is None
        elif verdict == "converted":
            assert argv == entry["cpu"]
        else:
            assert argv == ["magick", "-quality", "45", "jpeg:/in/page.jpg",
                            "-crop", "900x1400+50+50", "+repage",
                            "-bordercolor", _LIGHT, "-border", "10",
                            "-resize", "10000x2960>", "/out/page.avif"]

    def test_the_card_is_given_the_same_conditions(self):
        """The share a trim must take, the corners' lightness, the share past
        which a page is blank and the margin given back - the constants
        trim_verdict decides by."""
        argv = ci.gpu_trim_arguments("10%")

        def value(option):
            return argv[argv.index(option) + 1]
        assert "--trim" in argv and value("--fuzz") == "10%"
        assert value("--trim-margin") == "%d%%" % ci.MIN_TRIM_PERCENT
        assert value("--trim-limits") == "%d%%,%d%%" % (
            ci.MIN_TRIM_PERCENT, ci.MAX_TRIM_PERCENT)
        assert value("--trim-lightness") == str(ci.LIGHTNESS_THRESHOLD)
        assert value("--skip-blank") == str(ci.BLANK_TRIM_PERCENT)
