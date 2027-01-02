"""The per-file measurements ``prepare`` takes before it encodes anything.

The grain probe is measured HERE rather than once per run, because a clean file
must not be given grain it never had; the bitrate test asks the same measurement
a different question. Both reach `medialib/lib/videograin.py`, whose own white
box covers what a measurement means - what is pinned here is the CALL, which is
the one thing a test of the library alone can never see.
"""

import contextlib
import os
import types

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_hdr as hdr
from medialib.cli import convert_video_probes as probes
from medialib.cli import convert_video_run as run_module
from medialib.cli import convert_video_source as videosource
from medialib.cli import convert_video_startup as startup
from medialib.lib import durationcheck, hdr10plus, hostos, runlog, upscale

pytestmark = pytest.mark.fs


@pytest.fixture
def measured(monkeypatch, tmp_path):
    """One file through ``prepare``, stopping at the bitrate test's verdict.

    A refused conversion returns before any encode, which leaves the two grain
    measurements as the whole of what the call did.
    """
    def run(grain_probe_wanted=False, probe="12 0.3400"):
        source_dir = tmp_path / "in"
        source_dir.mkdir(exist_ok=True)
        (source_dir / "film.mkv").write_text("")

        monkeypatch.setattr(run_module.pausecontrol, "wait_while_paused",
                            lambda *a, **k: None)
        monkeypatch.setattr(videosource, "_media_duration", lambda path: 600.0)
        monkeypatch.setattr(videosource, "video_dimensions",
                            lambda path: ("1920", "1080", "progressive", "1:1"))
        monkeypatch.setattr(run_module.videograin, "grain_probe_level",
                            lambda *a, **k: probe)
        monkeypatch.setattr(run_module, "log", lambda *a, **k: None)

        judged = []
        measured_with = []

        def worthwhile(relative, width, height, enc_width, enc_height,
                       source_grain, settings):
            judged.append(source_grain)
            measured_with.append(settings)
            return False

        monkeypatch.setattr(rules, "conversion_worthwhile", worthwhile)

        settings = rules.Settings(
            input_dir=str(source_dir), output_dir=str(tmp_path / "out"),
            chunk_root=str(tmp_path / "chunks"), cores=1,
            grain_probe_wanted=grain_probe_wanted,
            # Its refusal is what stops the run before an encoder is reached.
            test_source_bitrate=True,
        )
        os.makedirs(settings.output_dir, exist_ok=True)
        state = run_module.Run(settings)
        plan = state.prepare("film.mkv")
        # The file's own settings are the ones measured; the run's are left
        # alone, since the next file prepared would otherwise inherit them.
        assert settings.grain_level == "0"
        return measured_with[0], judged, plan
    return run


def test_the_grain_probe_measures_the_source_it_is_given(measured):
    settings, judged, plan = measured(grain_probe_wanted=True)
    assert plan is None
    assert settings.grain_level == "12"
    assert judged == ["12"]


def test_an_unmeasurable_source_synthesises_none(measured):
    settings, _judged, _plan = measured(grain_probe_wanted=True, probe="0")
    assert settings.grain_level == "0"


@pytest.fixture
def removed(monkeypatch, tmp_path):
    """The settings of a file at grain level 25, once its size is settled."""
    def run(megabits=5.0, size=("3840", "2160"), **values):
        source_dir = tmp_path / "in"
        source_dir.mkdir(exist_ok=True)
        (source_dir / "film.mkv").write_text("")
        monkeypatch.setattr(run_module.pausecontrol, "wait_while_paused",
                            lambda *a, **k: None)
        monkeypatch.setattr(videosource, "_media_duration", lambda path: 600.0)
        monkeypatch.setattr(videosource, "video_dimensions",
                            lambda path: (*size, "progressive", "1:1"))
        monkeypatch.setattr(run_module.videograin, "grain_probe_level",
                            lambda *a, **k: "25 0.5000")
        monkeypatch.setattr(run_module, "log", lambda *a, **k: None)
        asked = []
        monkeypatch.setattr(run_module.finetexture, "cost",
                            lambda *a, **k: asked.append(a) or megabits)
        settings = rules.Settings(
            input_dir=str(source_dir), output_dir=str(tmp_path / "out"),
            chunk_root=str(tmp_path / "chunks"), cores=1,
            **{"grain_probe_wanted": True, **values})
        seen = []

        def stop(_self, plan, *_args):
            seen.append(plan.settings)
            raise run_module._NotConverted()

        monkeypatch.setattr(run_module.Run, "_settle_picture", stop)
        run_module.Run(settings).prepare("film.mkv")
        return seen[0], asked
    return run


def test_a_clean_film_keeps_its_fine_texture(removed):
    settings, _asked = removed(megabits=5.0)
    assert (settings.grain_level, settings.softer) == ("4", 4)


def test_removal_forwards_source_frame_rate_to_finetexture(
        tmp_path, monkeypatch):
    source_dir = tmp_path / "in"
    source_dir.mkdir()
    (source_dir / "film.mkv").write_text("")
    monkeypatch.setattr(run_module.pausecontrol, "wait_while_paused",
                        lambda *a, **k: None)
    monkeypatch.setattr(videosource, "_media_duration", lambda path: 600.0)
    monkeypatch.setattr(videosource, "video_dimensions",
                        lambda path: (3840, 2160, "progressive", "1:1"))
    monkeypatch.setattr(videosource, "video_frame_rate",
                        lambda path: "60000/1001")
    monkeypatch.setattr(run_module.videograin, "grain_probe_level",
                        lambda *a, **k: "25 0.5000")
    monkeypatch.setattr(run_module, "log", lambda *a, **k: None)
    seen_fps = []
    monkeypatch.setattr(run_module.finetexture, "cost",
                        lambda *a, **k: seen_fps.append(k.get("fps")) or 5.0)
    monkeypatch.setattr(run_module.Run, "_settle_picture",
                        lambda *_a: (_ for _ in ()).throw(run_module._NotConverted()))
    settings = rules.Settings(
        input_dir=str(source_dir), output_dir=str(tmp_path / "out"),
        chunk_root=str(tmp_path / "chunks"), cores=1, grain_probe_wanted=True)
    run_module.Run(settings).prepare("film.mkv")
    assert seen_fps == [pytest.approx(60000 / 1001)]


def test_a_software_encode_pays_for_what_it_keeps_on_the_GPU_as_always(
        removed):
    """The GPU filter stands in for the encoder's denoise; the texture it
    leaves in is paid for exactly as the encoder's own denoise would have,
    so the same command makes the same film on any machine."""
    settings, _asked = removed(megabits=5.0, encoder="libsvtav1",
                               scrub_binary="/bin/scrub")
    assert (settings.grain_level, settings.softer) == ("4", 4)


def test_av1Nvencs_scrub_is_calibrated_without_the_softer_level(removed):
    settings, _asked = removed(megabits=5.0, encoder="av1_nvenc",
                               scrub_binary="/bin/scrub")
    assert (settings.grain_level, settings.softer) == ("4", 0)


@pytest.mark.parametrize("megabits", [30.0, None])
def test_a_grainy_or_unmeasured_film_is_denoised_as_measured(removed, megabits):
    settings, asked = removed(megabits=megabits)
    assert asked
    assert (settings.grain_level, settings.softer) == ("25", 0)


@pytest.mark.parametrize("values", [
    {"size": ("1920", "1080")}, {"max_resolution": "1080p"},
    {"grain_probe_wanted": False, "grain_level": "25"}])
def test_only_a_2160p_encode_of_measured_grain_is_looked_at(removed, values):
    settings, asked = removed(**values)
    assert not asked
    assert settings.softer == 0


def test_the_bitrate_test_measures_the_source_on_its_own(measured):
    settings, judged, _plan = measured()
    # Nothing is being synthesised, so the run's own level is left alone and
    # only the verdict sees the measurement.
    assert judged == ["12"]
    assert settings.grain_level == "0"


def test_an_unmeasurable_source_is_judged_clean_by_the_bitrate_test(measured):
    _settings, judged, _plan = measured(probe="0")
    assert judged == ["0"]


class TestTheSizeAFileIsAnnouncedAt:
    """A crop and a scale do quite different things to a picture - one throws
    bands away, the other resamples what is left - so the line names each step it
    really took rather than collapsing them into one arrow."""

    @pytest.fixture
    def size_text(self):
        return run_module.Run(rules.Settings())._size_text

    def test_an_untouched_file_is_named_once(self, size_text):
        assert size_text("1920", "1080", "1920", "1080",
                         "1920", "1080") == "1920x1080"

    def test_a_crop_names_the_source_and_what_is_left_of_it(self, size_text):
        assert size_text("1920", "1080", "1920", "804", "1920", "804") == (
            "1920x1080 -> cropped 1920x804")

    def test_a_scale_alone_still_reads_as_it_always_did(self, size_text):
        assert size_text("3840", "2160", "3840", "2160", 1920, 1080) == (
            "3840x2160 -> 1920x1080")

    def test_both_are_named_in_the_order_the_filters_apply(self, size_text):
        """The ceiling is a ceiling on the PICTURE, so the crop is the middle
        step and the encoded size follows from it, not from the source."""
        assert size_text("1920", "1080", "1920", "804", 1280, 536) == (
            "1920x1080 -> cropped 1920x804 -> 1280x536")

    def test_a_size_that_could_not_be_read_says_so(self, size_text):
        assert size_text("", "", "", "", "", "") == "size unknown"

    def test_a_half_read_size_names_the_axis_that_came_through(self, size_text):
        assert size_text("", "1080", "", "1080", "", "1080") == "?x1080"


class TestTheRenderNodeDecodedOn:
    """Which ``/dev/dri`` node an Intel decode is opened on. A desktop with an
    NVIDIA card and an Intel iGPU lists both, and the NVIDIA one may open a VA
    display too, through a VA-API driver of its own: it must still not be taken
    for the iGPU."""

    pytestmark = pytest.mark.pure

    INTEL, NVIDIA, AMD = "0x8086", "0x10de", "0x1002"

    @pytest.mark.parametrize("vendors,opens,chosen", [
        # The mixed machine, either way round.
        ({"renderD128": NVIDIA, "renderD129": INTEL},
         {"renderD128", "renderD129"}, "renderD129"),
        ({"renderD128": INTEL, "renderD129": NVIDIA},
         {"renderD128", "renderD129"}, "renderD128"),
        # A discrete card's VA-API driver opens, and still is not taken.
        ({"renderD128": NVIDIA}, {"renderD128"}, ""),
        ({"renderD128": AMD, "renderD129": NVIDIA},
         {"renderD128", "renderD129"}, ""),
        # An Intel node that will not open gives way to the next Intel one.
        ({"renderD128": INTEL, "renderD129": INTEL}, {"renderD129"},
         "renderD129"),
        # A host with no vendor files: the first node that opens.
        ({"renderD128": "", "renderD129": ""}, {"renderD129"}, "renderD129"),
        # An Intel node is preferred to one with no vendor file before it.
        ({"renderD128": "", "renderD129": INTEL},
         {"renderD128", "renderD129"}, "renderD129"),
        ({"renderD128": INTEL}, set(), ""),
        ({}, set(), ""),
    ])
    def test_the_node_chosen(self, vendors, opens, chosen):
        node = probes.pick_render_node(
            sorted(vendors), vendors.get,
            lambda path: path.rsplit("/", 1)[1] in opens)
        assert node == ("/dev/dri/" + chosen if chosen else "")


class TestTheHardwareDecodeLadder:
    """Which interface a run decodes through, and what it says it chose.

    One rung per platform's own way of reaching the same silicon. The rungs are
    probed in order and each probe opens the device for real, so what is
    pinned here is the ORDER and the fall-through - the probes themselves are
    an ffmpeg away and belong to the media tier.
    """

    pytestmark = pytest.mark.pure

    def test_an_intel_igpu_is_taken_first(self, monkeypatch):
        monkeypatch.setattr(probes, "intel_render_node",
                            lambda: "/dev/dri/renderD128")
        flags, said = startup._decode_accel()
        assert flags == "-hwaccel vaapi -hwaccel_device /dev/dri/renderD128"
        assert "VAAPI" in said

    def test_a_mac_reaches_the_same_silicon_through_videotoolbox(self,
                                                                 monkeypatch):
        """There is no /dev/dri to walk there, and on Apple Silicon there is no
        discrete GPU to fall back on either."""
        monkeypatch.setattr(probes, "intel_render_node", lambda: "")
        monkeypatch.setattr(hostos, "is_macos", lambda *_a: True)
        monkeypatch.setattr(probes, "videotoolbox_works", lambda: True)
        flags, said = startup._decode_accel()
        assert flags == "-hwaccel videotoolbox"
        assert "VideoToolbox" in said

    def test_a_mac_whose_ffmpeg_was_built_without_it_decodes_in_software(
            self, monkeypatch):
        """Every Mac has the hardware, so the probe is really asking about the
        BUILD - and a static one fetched from elsewhere may not have it."""
        monkeypatch.setattr(probes, "intel_render_node", lambda: "")
        monkeypatch.setattr(hostos, "is_macos", lambda *_a: True)
        monkeypatch.setattr(probes, "videotoolbox_works", lambda: False)
        assert startup._decode_accel() == (
            "", "Hardware decode: no usable iGPU found, decoding in software.")

    def test_no_other_platform_pays_for_the_macos_probe(self, monkeypatch):
        """It costs an ffmpeg start, and nothing but a Mac has the framework
        to find."""
        probed = []
        monkeypatch.setattr(probes, "intel_render_node", lambda: "")
        monkeypatch.setattr(hostos, "is_macos", lambda *_a: False)
        monkeypatch.setattr(probes, "videotoolbox_works",
                            lambda: probed.append(1) or True)
        flags, _said = startup._decode_accel()
        assert (flags, probed) == ("", [])


class TestWhichDecoderReadsAFilm:
    """The ladder's top rung, settled per file: whether the card's decode
    units are asked of, carried for the whole run once they answer, and given
    up on when they never do."""

    pytestmark = pytest.mark.pure

    def test_the_card_that_answers_is_carried_for_the_whole_run(
            self, monkeypatch):
        from medialib.lib import gpu
        monkeypatch.setattr(gpu, "card_mib", lambda: 32768)
        asked = []

        def answers(path):
            asked.append(path)
            return True

        monkeypatch.setattr(probes, "nvdec_decodes", answers)
        run = run_module.Run(types.SimpleNamespace())
        plans = [types.SimpleNamespace(source=name,
                                       settings=types.SimpleNamespace(
                                           decode_accel=""))
                 for name in ("a.mkv", "b.mkv", "c.mkv")]
        for plan in plans:
            run._settle_file_decode(plan)
        assert all(plan.settings.decode_accel == probes.NVDEC_DECODE
                   for plan in plans)
        assert asked == ["a.mkv"]

    def test_a_card_that_never_answers_is_given_up_on(self, monkeypatch):
        from medialib.lib import gpu
        monkeypatch.setattr(gpu, "card_mib", lambda: 32768)
        asked = []
        monkeypatch.setattr(probes, "nvdec_decodes",
                            lambda path: bool(asked.append(path)))
        run = run_module.Run(types.SimpleNamespace())
        for number in range(run_module.Run._NVDEC_GIVE_UP + 2):
            plan = types.SimpleNamespace(
                source="%d.mkv" % number,
                settings=types.SimpleNamespace(decode_accel="-hwaccel vaapi"))
            run._settle_file_decode(plan)
            assert plan.settings.decode_accel == "-hwaccel vaapi"
        assert len(asked) == run_module.Run._NVDEC_GIVE_UP

    def test_without_a_card_nothing_is_asked(self, monkeypatch):
        from medialib.lib import gpu
        monkeypatch.setattr(gpu, "card_mib", lambda: None)
        asked = []
        monkeypatch.setattr(probes, "nvdec_decodes",
                            lambda path: asked.append(path) or True)
        run = run_module.Run(types.SimpleNamespace())
        plan = types.SimpleNamespace(source="a.mkv",
                                     settings=types.SimpleNamespace(
                                         decode_accel=""))
        run._settle_file_decode(plan)
        assert plan.settings.decode_accel == ""
        assert not asked


class TestDecodingForNvenc:
    """An NVENC encode is decoded on its own card where that can decode the file."""

    pytestmark = pytest.mark.pure

    @pytest.mark.parametrize("values, decodes, flags, said", [
        ({"hardware_encode": True}, True, ["-hwaccel", "cuda"], ""),
        ({"hardware_encode": True}, False, ["-hwaccel", "vaapi"], "using the iGPU"),
        ({"hardware_encode": True, "decode_accel": ""}, False, [], "using software"),
        ({"hardware_encode": True, "decode_accel": probes.NVDEC_DECODE,
          "decode_machine_accel": ""}, False, [], "using software"),
        ({}, True, ["-hwaccel", "vaapi"], ""),
        ({"hardware_encode": True, "upscale_size": "1920x1080"}, True,
         ["-hwaccel", "vaapi"], ""),
    ])
    def test_which_decoder_a_file_gets(self, monkeypatch, values, decodes, flags, said):
        lines = []
        monkeypatch.setattr(run_module, "log", lines.append)
        monkeypatch.setattr(probes, "nvdec_decodes", lambda path: decodes)
        settings = rules.Settings(**{"decode_accel": "-hwaccel vaapi", **values})
        plan = types.SimpleNamespace(relative="film.mkv", settings=settings)
        run_module.Run(settings)._settle_decoding(plan)
        assert rules.encode_decode_args(settings) == flags
        assert said in "".join(lines) and bool(lines) == bool(said)

    def test_the_encoders_own_input_stays_on_the_machines_rung(self):
        """Reads promoted onto the card govern the run's probes, planning and
        grain measure; the encode's own input keeps the machine's rung - a
        read that fails falls back and measures again, an encode that died on
        a decoder failing mid-film costs the film."""
        vaapi = "-hwaccel vaapi -hwaccel_device /dev/dri/renderD128"
        settings = rules.Settings(decode_accel=probes.NVDEC_DECODE,
                                  decode_machine_accel=vaapi)
        assert rules.encode_decode_args(settings) == vaapi.split()
        # A machine with no iGPU / VideoToolbox settled on software (""), so
        # promoting reads onto the card must still leave the encode on CPU.
        settings = rules.Settings(decode_accel=probes.NVDEC_DECODE,
                                  decode_machine_accel="")
        assert rules.encode_decode_args(settings) == []
        # Without the settled rung recorded - settings assembled by hand
        # anywhere else - whatever decode_accel holds is what the encode reads
        # on, exactly as it always was.
        settings = rules.Settings(decode_accel=vaapi)
        assert rules.encode_decode_args(settings) == vaapi.split()
        # The NVENC path answers for itself, as it always has.
        settings.nvdec = True
        assert rules.encode_decode_args(settings) == ["-hwaccel", "cuda"]


class TestTheArgumentsOfOneChunk:
    """Where a chunk starts and stops. The frames each argv selects are asserted
    against real video in `test_convert_video_chunks_media.py`; this pins the
    argv itself."""

    @pytest.fixture
    def chunk_argv(self, monkeypatch, tmp_path):
        monkeypatch.setattr(rules, "build_video_args",
                            lambda base, path, settings: "-c:v libx265")
        monkeypatch.setattr(run_module.safety, "trap_worker_abort",
                            lambda: None)
        seen = []
        monkeypatch.setattr(encode, "run_quiet_encode",
                            lambda argv, *a, **k: seen.append(argv) or 0)
        settings = rules.Settings(input_dir=str(tmp_path / "in"),
                                  chunk_root=str(tmp_path / "chunks"))

        def run(index, total, start, span):
            encode.encode_video_chunk(settings, rules.Chunk(
                "film.mkv", index, start, span, index == total - 1, total))
            return seen[-1]
        return run

    def test_a_chunk_is_cut_by_trim_and_not_by_minus_t(self, chunk_argv):
        argv = chunk_argv(1, 3, "40.000", "40.000")
        assert "-t" not in argv
        assert argv[argv.index("-ss") + 1] == "40.000"
        assert argv.index("-ss") < argv.index("-i")
        assert argv[argv.index("-vf") + 1] == "trim=end=40.000"

    def test_the_last_chunk_runs_to_the_end_of_the_stream(self, chunk_argv):
        argv = chunk_argv(2, 3, "80.000", "40.000")
        assert "-t" not in argv
        assert "-vf" not in argv
        assert argv[argv.index("-ss") + 1] == "80.000"


class TestTheResumeSkip:
    """An output already in place is skipped when it spans its source - measured
    with the slack the length check accepts a finished mux with, so a finished
    file whose audio ends a few milliseconds early is recognised, and one cut
    short is not."""

    SOURCE = 40.023

    class Encoded(Exception):
        """``prepare`` got past the resume check and on to the encode's own
        measurements - raised there so nothing else has to be stubbed."""

    @pytest.fixture
    def resume(self, monkeypatch, tmp_path):
        def run(output_seconds, source_seconds=self.SOURCE):
            (tmp_path / "in").mkdir()
            (tmp_path / "in" / "clip.mkv").write_text("")
            (tmp_path / "out").mkdir()
            (tmp_path / "out" / "clip.mkv").write_text("")

            monkeypatch.setattr(run_module.pausecontrol, "wait_while_paused",
                                lambda *a, **k: None)
            monkeypatch.setattr(
                videosource, "_media_duration",
                lambda path: (source_seconds if "/in/" in path
                              else output_seconds))

            def encoded(path):
                raise self.Encoded()

            monkeypatch.setattr(videosource, "video_dimensions", encoded)
            lines = []
            monkeypatch.setattr(run_module, "log", lines.append)

            state = run_module.Run(rules.Settings(
                input_dir=str(tmp_path / "in"), output_dir=str(tmp_path / "out"),
                chunk_root=str(tmp_path / "chunks"), cores=1))
            try:
                state.prepare("clip.mkv")
            except self.Encoded:
                return False
            assert state.skipped == 1
            assert lines == ["Up to date, skipping: clip.mkv"]
            return True
        return run

    def test_an_output_as_long_as_its_source_is_skipped(self, resume):
        assert resume(self.SOURCE)

    def test_an_opus_track_ending_milliseconds_early_is_still_up_to_date(
            self, resume):
        # The case that was re-encoded on every run: 40.008 against 40.023.
        assert resume(40.008)

    def test_up_to_the_slack_short_is_still_up_to_date(self, resume):
        assert resume(self.SOURCE - durationcheck.TOLERANCE_SECONDS)

    def test_an_output_cut_short_is_converted_again(self, resume):
        assert not resume(self.SOURCE - durationcheck.TOLERANCE_SECONDS - 0.1)

    def test_a_film_is_given_the_length_checks_share_of_its_length(
            self, resume):
        # Two hours: the length check accepts a mux 72 seconds short of it, so
        # an output 30 seconds short is a finished one, not one to redo.
        assert resume(7170.0, source_seconds=7200.0)

    def test_and_past_that_share_it_is_converted_again(self, resume):
        assert not resume(7100.0, source_seconds=7200.0)

    def test_a_truncated_output_is_converted_again(self, resume):
        assert not resume(self.SOURCE / 2)


class TestTheLengthTheVideoIntermediateIsHeldTo:
    """The picture's own length, not the container's: an audio track running
    past the last frame made every encode of such a source look short."""

    @pytest.fixture
    def probed(self, monkeypatch):
        def run(answer, container=7212.736):
            monkeypatch.setattr(videosource, "_probe", lambda args: answer)
            return videosource._video_duration("film.mkv", container)
        return run

    def test_a_matroska_duration_tag_is_read(self, probed):
        assert probed("N/A\n02:00:04.698000000\n") == pytest.approx(7204.698)

    def test_an_mp4_stream_duration_is_read(self, probed):
        assert probed("7204.698000\n") == pytest.approx(7204.698)

    def test_a_source_stating_neither_falls_back_to_the_container(self, probed):
        assert probed("N/A\n") == 7212.736
        assert probed("") == 7212.736

    def test_a_figure_past_the_container_is_not_believed(self, probed):
        assert probed("03:00:00.000000000\n") == 7212.736


class TestTheFramesEachUpscaledChunkIsGiven:
    """An upscaled chunk is handed frame numbers rather than times, and the
    chunks must tile the film: each ends at the frame the next one starts at,
    the first starts at frame 0 and the last runs to the end. A boundary that
    falls on a half frame is the hard case, since the two sides of it are worked
    out from different figures."""

    @pytest.fixture
    def ranges(self, monkeypatch, tmp_path):
        monkeypatch.setattr(rules, "build_video_args",
                            lambda base, path, settings: "-c:v libx265")
        monkeypatch.setattr(run_module.safety, "trap_worker_abort",
                            lambda: None)
        monkeypatch.setattr(run_module.console.Console, "show",
                            lambda *a, **k: None)
        monkeypatch.setattr(run_module, "log", lambda *a, **k: None)
        monkeypatch.setattr(encode, "reconcat_video_only",
                            lambda *a: 0)
        monkeypatch.setattr(
            run_module, "_run_chunk_pool",
            lambda settings, tokens, width: [
                encode.encode_video_chunk(settings, token)
                for token in tokens])
        seen = []
        monkeypatch.setattr(
            encode, "run_upscaled_encode",
            lambda settings, source, args, progress, out, start, end, label:
            seen.append((start, end)) or 0)

        def run(bounds, fps):
            settings = rules.Settings(input_dir=str(tmp_path / "in"),
                                      chunk_root=str(tmp_path / "chunks"),
                                      upscale_size="1920x1080",
                                      upscale_fps=fps)
            state = run_module.Run(settings)
            status = state._encode(settings, "film.mkv",
                                   str(tmp_path / "chunks" / "film"),
                                   float(bounds[-1]), bounds, "1280x720")
            assert status == 0
            return seen
        return run

    @pytest.mark.parametrize("fps,bounds", [
        ("24000/1001", run_module.chunk_bounds(5423.417, 37)),
        # 1.820 s and 4.060 s are each exactly half a frame past a frame at
        # 25 fps, which is where a sum of start and span lands either side.
        ("25/1", ["0", "1.234", "1.820", "4.060", "60.000"]),
    ])
    def test_the_chunks_tile_the_frames_exactly(self, ranges, fps, bounds):
        frames = ranges(bounds, fps)
        assert len(frames) == len(bounds) - 1
        assert frames[0][0] == 0
        assert frames[-1][1] == -1
        for (_start, end), (next_start, _end) in zip(frames, frames[1:],
                                                     strict=False):
            assert end == next_start


class TestAnUpscaledChunkThatFailed:
    """The ffmpeg at the end of the upscaler's pipe finishes cleanly on whatever
    it was given, so a chunk whose vspipe died is a short file that looks whole.
    A failed pipe must take its output with it."""

    @pytest.fixture
    def encode(self, monkeypatch, tmp_path):
        monkeypatch.setattr(run_module.upscale, "pipeline_argv",
                            lambda stack, script, values, encode: encode)

        def run(status):
            out = tmp_path / "0003.mkv"

            def pipe(argv, *_a, **_k):
                out.write_text("the frames before vspipe died")
                return status

            monkeypatch.setattr(encode, "run_quiet_encode", pipe)
            settings = rules.Settings(upscale_size="1920x1080",
                                      upscale_fps="24000/1001")
            returned = encode.run_upscaled_encode(
                settings, "film.mkv", "-c:v libx265",
                str(tmp_path / "prog.0003"), str(out), 0, 959)
            return returned, out.exists()
        return run

    def test_a_failed_pipe_leaves_no_chunk(self, encode):
        assert encode(1) == (1, False)

    def test_a_whole_one_is_kept(self, encode):
        assert encode(0) == (0, True)


class TestTheDolbyVisionModeAFileIsEncodedWith:
    """"" leaves ffmpeg's own default alone and "0" switches Dolby Vision off.
    Mixed up, the default turns DV back on for a source already known not to
    encode with it, and the encode fails."""

    @pytest.fixture
    def mode(self, monkeypatch):
        monkeypatch.setattr(rules, "build_video_args",
                            lambda base, path, settings: "-c:v libsvtav1")
        lines = []
        monkeypatch.setattr(hdr, "log", lines.append)

        def run(profile, enhancement="", support=True, probe=(0, b"")):
            status, stderr = probe

            class Done:
                returncode = status

            Done.stderr = stderr
            monkeypatch.setattr(probes, "_run",
                                lambda argv, capture=False: Done())
            settings = rules.Settings(encoder="libsvtav1",
                                      dv_encoder_support=support)
            return (hdr.dolby_vision_mode_for(
                "film.mkv", profile, enhancement, settings), lines)
        return run

    def test_no_dolby_vision_leaves_the_default_alone(self, mode):
        assert mode("")[0] == ""

    def test_an_encoder_that_cannot_code_an_rpu_leaves_the_default_alone(
            self, mode):
        assert mode("8", support=False)[0] == ""

    def test_a_dual_layer_source_is_switched_off(self, mode):
        assert mode("7", "1")[0] == "0"

    def test_a_probe_that_encodes_a_frame_carries_it(self, mode):
        assert mode("8")[0] == "1"

    def test_a_failed_probe_is_switched_off_and_says_why(self, mode):
        stderr = (b"Svt[info]: -------------------------------------------\n"
                  b"Svt[info]: SVT [version]:\tSVT-AV1 Encoder Lib v3.0.0\n"
                  b"Svt[warn]: Failed to set thread priority\n"
                  b"\n"
                  b"[libsvtav1 @ 0x55d6c2b3e440] Unsupported Dolby Vision "
                  b"profile 5\n"
                  b"Error while opening encoder - maybe incorrect parameters\n")
        chosen, lines = mode("5", probe=(1, stderr))
        assert chosen == "0"
        assert ("([libsvtav1 @ 0x55d6c2b3e440] Unsupported Dolby Vision "
                "profile 5)" in lines[-1])


class TestADolbyVisionOnlyFile:
    """Profile 5 has no HDR10 layer to fall back to, so it keeps its RPU, has
    its picture converted, or is not encoded at all."""

    @pytest.fixture
    def choose(self, monkeypatch):
        def run(profile="5", support=True, carries=(False, "no such profile"),
                converts=(True, "")):
            lines = []
            monkeypatch.setattr(hdr, "log", lines.append)
            monkeypatch.setattr(hdr, "dolby_vision_probe",
                                lambda relative, settings: carries)
            monkeypatch.setattr(hdr, "to_hdr10_probe",
                                lambda relative, settings: converts)
            settings = rules.Settings(encoder="libsvtav1",
                                      dv_encoder_support=support)
            choice = hdr.dolby_vision_only_choice("film.mkv", profile, settings)
            assert len(lines) == 1
            return choice, lines[0]
        return run

    def test_an_encoder_that_takes_the_rpu_carries_it(self, choose):
        choice, said = choose(carries=(True, ""))
        assert choice == hdr.CARRY
        assert "carrying the profile 5 RPU" in said

    def test_a_refused_rpu_has_the_picture_converted(self, choose):
        choice, said = choose()
        assert choice == hdr.TO_HDR10
        assert "no such profile" in said
        assert "converting its picture to HDR10" in said

    def test_an_encoder_with_no_rpu_support_is_not_asked(self, choose):
        choice, said = choose(support=False, carries=(True, ""))
        assert choice == hdr.TO_HDR10
        assert "libsvtav1 cannot code an RPU" in said

    def test_a_container_that_signals_no_rpu_is_converted(self, choose):
        assert choose(profile="", carries=(True, ""))[0] == hdr.TO_HDR10

    def test_with_no_conversion_the_film_is_left_and_the_reason_given(
            self, choose):
        choice, said = choose(converts=(False, "no Vulkan device"))
        assert choice == hdr.LEAVE
        assert "not converted" in said and "no Vulkan device" in said
        assert "keeping HDR10" not in said

    @pytest.mark.parametrize("choice, support, mode, to_hdr10", [
        (hdr.CARRY, True, "1", False),
        (hdr.TO_HDR10, True, "0", True),
        # An ffmpeg without the switch must not be given it.
        (hdr.TO_HDR10, False, "", True),
    ])
    def test_the_settings_the_choice_becomes(self, monkeypatch, choice, support,
                                             mode, to_hdr10):
        plan = self._settled(monkeypatch, choice, support)
        assert plan.settings.dolby_vision_mode == mode
        assert plan.settings.dolby_vision_to_hdr10 is to_hdr10

    def test_a_film_left_as_it_is_counts_as_skipped(self, monkeypatch):
        with pytest.raises(run_module._NotConverted) as dropped:
            self._settled(monkeypatch, hdr.LEAVE, True)
        assert dropped.value.skipped

    def _settled(self, monkeypatch, choice, support):
        monkeypatch.setattr(run_module.pausecontrol, "wait_while_paused",
                            lambda *a, **k: None)
        monkeypatch.setattr(videosource, "dolby_vision_profile",
                            lambda path: ("5", "0"))
        monkeypatch.setattr(videosource, "dolby_vision_only", lambda path: True)
        monkeypatch.setattr(hdr, "dolby_vision_only_choice", lambda *a: choice)
        settings = rules.Settings(input_dir="in", output_dir="out",
                                  chunk_root="work",
                                  dv_encoder_support=support)
        plan = run_module.Plan("film.mkv", settings)
        run_module.Run(settings)._settle_dolby_vision(plan)
        return plan


class TestTheProbeForConvertingToHdr10:

    @pytest.fixture
    def probe(self, monkeypatch):
        def run(rpu=True, returncode=0, stderr=b""):
            monkeypatch.setattr(videosource, "frame_dolby_vision",
                                lambda path: {"signal_color_space": 2}
                                if rpu else {})
            monkeypatch.setattr(hdr.modelserver, "card_turn",
                                lambda *a: contextlib.nullcontext())
            monkeypatch.setattr(
                probes, "_run", lambda argv, capture=False:
                types.SimpleNamespace(returncode=returncode, stderr=stderr))
            return hdr.to_hdr10_probe("film.mkv", rules.Settings())
        return run

    def test_a_converted_frame_settles_it(self, probe):
        assert probe() == (True, "")

    def test_a_picture_with_no_rpu_is_refused_though_ffmpeg_would_convert_it(
            self, probe):
        assert probe(rpu=False)[0] is False

    def test_a_failure_is_named_by_its_first_line(self, probe):
        assert probe(returncode=1, stderr=b"\nNo Vulkan device\nmore\n") == (
            False, "No Vulkan device")


class TestWhetherAFileIsUpscaled:
    """-u for one 720x480 anamorphic DVD file cropped to 720x360, which would be
    enlarged to 1920x810. HDR keeps its own size; a file the upscaler cannot be
    set up for is skipped, not encoded as it is, so a later run still gets to
    it."""

    PROGRESSIVE = (0, 0, 500)

    @pytest.fixture
    def settle(self, monkeypatch, tmp_path):
        lines = []
        monkeypatch.setattr(run_module, "log", lines.append)
        monkeypatch.setattr(run_module.pausecontrol, "wait_while_paused",
                            lambda *a, **k: None)

        def run(fields=self.PROGRESSIVE, transfer="bt709", color_range="tv",
                fps="30000/1001", engine=("/engines/720x480.engine", ""),
                indexed=True, deinterlace=""):
            monkeypatch.setattr(videosource, "video_color_space",
                                lambda path: ("smpte170m", color_range,
                                              transfer))
            monkeypatch.setattr(videosource, "video_frame_rate",
                                lambda path: fps)
            monkeypatch.setattr(run_module.upscale, "engine_for",
                                lambda stack, w, h: engine)
            monkeypatch.setattr(run_module.upscale, "index_source",
                                lambda stack, source, index, rate: indexed)
            settings = rules.Settings(input_dir=str(tmp_path / "in"),
                                      chunk_root=str(tmp_path / "chunks"),
                                      upscale_resolution="1080p",
                                      crop="720:360:0:60",
                                      deinterlace=deinterlace)
            plan = run_module.Plan("film.mkv", settings)
            plan.fields = fields
            converted = run_module.Run(settings)._settle_upscale(
                plan, "720", "480", "32:27", "720", "360")
            return converted, settings, lines
        return run

    def test_an_hdr_source_keeps_its_own_size(self, settle):
        converted, settings, _lines = settle(transfer="smpte2084")
        assert converted
        assert settings.upscale_size == ""

    @pytest.mark.parametrize("case,why", [
        (dict(fields=(400, 0, 100)), "interlaced"),
        (dict(fields=None), "fields could not be measured"),
        (dict(fps=""), "frame rate"),
        (dict(engine=("", "out of GPU memory")), "out of GPU memory"),
        (dict(indexed=False), "source filter"),
    ])
    def test_a_file_the_upscaler_cannot_take_is_skipped(self, settle, case,
                                                        why):
        converted, settings, lines = settle(**case)
        assert not converted
        assert settings.upscale_size == ""
        assert "film.mkv" in lines[-1] and why in lines[-1]

    def test_an_upscaled_file_is_given_everything_its_chunks_need(self,
                                                                  settle):
        converted, settings, _lines = settle(color_range="pc")
        assert converted
        assert settings.upscale_size == "1920x810"
        assert settings.upscale_engine == "/engines/720x480.engine"
        assert settings.upscale_fps == "30000/1001"
        assert settings.upscale_crop == "0,0,60,60"
        assert settings.upscale_matrix == "170m"
        assert settings.upscale_range == "full"

    def test_an_interlaced_one_that_is_deinterlaced_is_taken(self, settle):
        converted, settings, _lines = settle(fields=(400, 0, 100), deinterlace="tff")
        assert converted and settings.upscale_size == "1920x810"

    def test_a_limited_range_source_stays_limited(self, settle):
        assert settle()[1].upscale_range == "limited"


class TestTheHdrSourceThatHoldsTheFork:
    @pytest.fixture
    def folder(self, monkeypatch, tmp_path):
        """An input folder and the transfer each source reports, keyed by name."""
        transfers = {}
        (tmp_path / "in").mkdir()
        (tmp_path / "out").mkdir()
        monkeypatch.setattr(probes, "_has_tool", lambda name: True)
        monkeypatch.setattr(
            videosource, "video_color_space",
            lambda path: ("", "", transfers[os.path.basename(path)]))

        def make(**files):
            for name, transfer in files.items():
                (tmp_path / "in" / name).write_text("")
                transfers[name] = transfer
            return rules.Settings(input_dir=str(tmp_path / "in"),
                                      output_dir=str(tmp_path / "out"))
        make.out = tmp_path / "out"
        return make

    @pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
    def test_an_hdr_source_holds_it(self, folder, transfer):
        assert probes.hdr_source_to_convert(folder(**{"a.mkv": "bt709",
                                                  "b.mkv": transfer}))

    def test_sdr_does_not(self, folder):
        assert not probes.hdr_source_to_convert(folder(**{"a.mkv": "bt709",
                                                      "b.mkv": "bt709"}))

    def test_an_hdr_source_already_converted_does_not(self, folder):
        settings = folder(**{"a.mkv": "bt709", "b.mkv": "smpte2084"})
        (folder.out / "b.mkv").write_text("")
        assert not probes.hdr_source_to_convert(settings)

    def test_without_ffprobe_the_fork_is_kept(self, folder, monkeypatch):
        settings = folder(**{"a.mkv": "bt709"})
        monkeypatch.setattr(probes, "_has_tool", lambda name: False)
        assert probes.hdr_source_to_convert(settings)


class TestWhichFilesAreSources:
    """The scan the no-input refusal and the conversion loop share: a .mkv or
    an .mp4, however its extension is spelled."""

    def test_an_upper_case_extension_is_a_source(self, tmp_path):
        for name in ("A.MKV", "b.Mp4", "notes.txt", "mkv", "clipmkv",
                     ".hidden.mkv"):
            (tmp_path / name).write_text("")
        assert probes._sources(str(tmp_path)) == ["A.MKV", "b.Mp4"]


class TestSourcesSharingAStem:
    """a.mkv and a.mp4 in one folder would both become a.mkv: one conversion
    would land on the other's output, or skip as up to date because of it.
    Each is given a name of its own instead."""

    @pytest.fixture
    def tree(self, tmp_path):
        (tmp_path / "in" / "sub").mkdir(parents=True)
        for name in ("a.mkv", "a.mp4", "a.srt", "b.mkv", "b.nfo",
                     "sub/a.mkv"):
            (tmp_path / "in" / name).write_text("")
        return str(tmp_path / "in")

    def test_each_keeps_its_source_extension_in_the_name(self, tree):
        assert rules.output_path_of("a.mkv", tree, "/out") == "/out/a-mkv.mkv"
        assert rules.output_path_of("a.mp4", tree, "/out") == "/out/a-mp4.mkv"

    def test_a_file_that_is_not_a_source_is_no_clash(self, tree):
        assert rules.output_path_of("b.mkv", tree, "/out") == "/out/b.mkv"

    def test_the_same_stem_in_another_folder_is_no_clash(self, tree):
        assert rules.output_path_of("sub/a.mkv", tree, "/out") == \
            "/out/sub/a.mkv"

    def test_the_failsafe_is_kept_apart_the_same_way(self, tree):
        assert rules.video_only_path_for("a.mp4", "/out", tree) == \
            "/out/a-mp4 (video only).mkv"

    def test_the_plan_writes_to_the_name_of_its_own(self, tree, tmp_path):
        settings = rules.Settings(input_dir=tree,
                                  output_dir=str(tmp_path / "out"),
                                  chunk_root=str(tmp_path / "chunks"))
        assert run_module.Plan("a.mp4", settings).output == \
            os.path.join(str(tmp_path / "out"), "a-mp4.mkv")
        assert encode.output_path_for("a.mkv", settings, False) == \
            os.path.join(str(tmp_path / "out"), "a-mkv.mkv")


class TestTheProbeComplaint:
    """The one-frame probe answers with what the build LACKED, so the ladder's
    walk can say why a build was passed over rather than only that it was."""

    def _answer(self, monkeypatch, *calls):
        """Probes answered in order, each with (returncode, stderr)."""
        given = list(calls)

        def fake_run(argv, capture=False):
            returncode, stderr = given.pop(0)
            return types.SimpleNamespace(returncode=returncode,
                                         stderr=stderr)
        monkeypatch.setattr(probes, "_run", fake_run)

    def test_a_refused_encode_comes_back_with_the_line_that_refused_it(
            self, monkeypatch):
        self._answer(monkeypatch, (1, b"Unknown option 'uhq'\n"))
        assert probes.ffmpeg_takes_args("ffmpeg",
                                        "-c:v hevc_nvenc -tune uhq") == \
            (False, "Unknown option 'uhq'")

    def test_a_silent_failure_says_so(self, monkeypatch):
        self._answer(monkeypatch, (1, b""))
        assert probes.ffmpeg_takes_args("ffmpeg", "-c:v hevc_nvenc") == \
            (False, "the one-frame encode failed")

    def test_a_dropped_parameter_comes_back_with_its_line(self, monkeypatch):
        stderr = (b"frame=    1 fps=0.0 q=0.0 Lsize=N/A time=00:00:00.04\n"
                  b'[libsvtav1 @ 0x1] Error parsing option "qm-min" '
                  b'with value "0"\n')
        self._answer(monkeypatch, (0, stderr))
        assert probes.ffmpeg_takes_args("ffmpeg", "-c:v libsvtav1") == \
            (False, '[libsvtav1 @ 0x1] Error parsing option "qm-min" '
                    'with value "0"')

    def test_a_clean_encode_comes_back_silent(self, monkeypatch):
        self._answer(monkeypatch, (0, b"frame=    1 fps=5.0 q=0.0\n"))
        assert probes.ffmpeg_takes_args("ffmpeg", "-c:v libsvtav1") == \
            (True, "")

    def _argv(self, monkeypatch, args):
        """The command line ffmpeg_takes_args runs for ``args``."""
        seen = []

        def fake_run(argv, capture=False):
            seen.append(argv)
            return types.SimpleNamespace(returncode=0, stderr=b"")
        monkeypatch.setattr(probes, "_run", fake_run)
        probes.ffmpeg_takes_args("ffmpeg", args)
        return seen[0]

    def test_the_frame_is_ten_bit_like_the_real_encode(self, monkeypatch):
        """A build that refuses 8-bit input (SVT-AV1-Essential's -fast builds)
        is judged on the 10-bit frame every real encode feeds it."""
        argv = self._argv(monkeypatch, "-c:v libsvtav1")
        assert argv[argv.index("-pix_fmt") + 1] == "yuv420p10le"
        argv = self._argv(monkeypatch, "-c:v hevc_nvenc")
        assert argv[argv.index("-pix_fmt") + 1] == "p010le"

    def test_a_pixel_format_the_args_name_is_kept(self, monkeypatch):
        argv = self._argv(monkeypatch, "-c:v libsvtav1 -pix_fmt yuv420p")
        assert argv.count("-pix_fmt") == 1
        assert argv[argv.index("-pix_fmt") + 1] == "yuv420p"

    def test_a_tune_the_build_lacks_is_not_a_complaint(self, monkeypatch):
        """The fallback the run takes anyway is not what the build lacked."""
        self._answer(monkeypatch, (1, b"Unknown option 'uhq'\n"), (0, b""))
        ok, why = probes.ffmpeg_takes_profile(
            "ffmpeg", "-c:v hevc_nvenc -tune uhq -rc vbr")
        assert (ok, why) == (True, "")

    def test_a_build_that_lacks_even_the_fallback_keeps_its_complaint(
            self, monkeypatch):
        self._answer(monkeypatch, (1, b"Unknown option 'uhq'\n"),
                     (1, b"Unknown option 'hq'\n"))
        ok, why = probes.ffmpeg_takes_profile(
            "ffmpeg", "-c:v hevc_nvenc -tune uhq -rc vbr")
        assert (ok, why) == (False, "Unknown option 'hq'")


class TestTheFfmpegWalkLine:
    """The ladder's probe, wrapped for the run: a build it refuses is named
    under -v with the complaint that refused it. The probe still answers
    only true or false - the naming is the wrapper's."""

    def _takes(self, monkeypatch, answer):
        details = []
        monkeypatch.setattr(runlog, "detail", details.append)
        monkeypatch.setattr(probes, "ffmpeg_takes_profile",
                            lambda binary, args: answer)
        return run_module._takes_profile("-c:v libsvtav1"), details

    def test_a_refused_build_is_named_with_its_complaint(self, monkeypatch):
        takes, details = self._takes(monkeypatch, (False, "the complaint"))
        assert takes("/opt/ffmpeg/bin/ffmpeg") is False
        assert details == ["ffmpeg: /opt/ffmpeg/bin/ffmpeg passed over - "
                           "the complaint"]

    def test_a_build_that_passes_is_not_named(self, monkeypatch):
        takes, details = self._takes(monkeypatch, (True, ""))
        assert takes("/usr/bin/ffmpeg") is True
        assert details == []


class TestTheVerbosePreparation:
    """What -v says about a file the preparation settles: the tier its chunk
    count was taken from, the quality level the bias moved it to, and the
    static HDR metadata the source keeps. Said under -v only - a run not
    asked to explain itself says none of it, and takes none of the extra
    probes it would take to say it."""

    HDR = ("G(13250,3450)B(750,3000)R(34000,6000)WP(15635,16450)"
           "L(10000000,1) 1000,100")

    @pytest.fixture
    def prepared(self, monkeypatch, tmp_path):
        """One file through ``prepare`` to the END of it.

        The ``measured`` fixture stops a file at the -t verdict; these cases
        are about what the preparation SAYS about a file it will convert, so
        the verdict lets the file through and every measurement it would
        take is stubbed to a fixed answer.
        """
        def run(dims=("1920", "1080", "progressive", "1:1"), cores=16,
                verbose=True, **settings_kwargs):
            source_dir = tmp_path / "in"
            source_dir.mkdir(exist_ok=True)
            (source_dir / "clip.mkv").write_text("")

            monkeypatch.setattr(run_module.pausecontrol, "wait_while_paused",
                                lambda *a, **k: None)
            monkeypatch.setattr(videosource, "_media_duration",
                                lambda path: 600.0)
            monkeypatch.setattr(videosource, "video_dimensions",
                                lambda path: dims)
            monkeypatch.setattr(videosource, "interlace_counts",
                                lambda path, accel="": (0, 0, 500))
            monkeypatch.setattr(videosource, "dolby_vision_profile",
                                lambda path: ("", ""))
            monkeypatch.setattr(hdr10plus, "stream_has_hdr10plus",
                                lambda path: False)
            monkeypatch.setattr(run_module.scenecuts, "aligned_bounds",
                                lambda source, bounds, accel="", late=0: (
                                    list(bounds), [], [], []))
            monkeypatch.setattr(run_module, "log", lambda *a, **k: None)
            details = []
            monkeypatch.setattr(runlog, "detail", details.append)
            monkeypatch.setattr(runlog, "verbosity",
                                lambda: (runlog.VERBOSE if verbose
                                         else runlog.NORMAL))
            settings = rules.Settings(
                input_dir=str(source_dir), output_dir=str(tmp_path / "out"),
                chunk_root=str(tmp_path / "chunks"), cores=cores,
                **settings_kwargs)
            os.makedirs(settings.output_dir, exist_ok=True)
            plan = run_module.Run(settings).prepare("clip.mkv")
            return plan, details
        return run

    def test_the_chunk_count_names_the_tier_and_the_cores(self, prepared):
        _plan, details = prepared()
        assert ("clip.mkv: 2 chunk(s) - the 1080p tier, scaled to 16 cores"
                in details)

    def test_a_file_the_bias_moved_is_said_with_its_size(self, prepared):
        _plan, details = prepared(dims=("3840", "2160", "progressive", "1:1"))
        assert ("clip.mkv: quality 24 -> 26, biased +2 for the 3840x2160 frame "
                "it is encoded at" in details)

    def test_a_file_the_bias_only_capped_is_said_with_the_ceiling(
            self, prepared, monkeypatch):
        monkeypatch.setattr(rules, "video_profiles",
                            lambda: "testHigh|-c:v libsvtav1 -crf 62 "
                                    "-preset 5")
        _plan, details = prepared(dims=("7680", "4320", "progressive", "1:1"),
                                  video_profile="testHigh")
        assert ("clip.mkv: quality 62 -> 63, biased +2 for the 7680x4320 frame "
                "it is encoded at, stopped at 63, the encoder's maximum"
                in details)

    def test_a_file_the_bias_leaves_alone_says_nothing_about_quality(
            self, prepared):
        _plan, details = prepared()
        assert not any("quality" in line for line in details)

    def test_an_explicit_level_is_not_moved_and_not_named(self, prepared):
        _plan, details = prepared(dims=("3840", "2160", "progressive", "1:1"),
                                  quality_given=True, quality="30")
        assert not any("quality" in line for line in details)

    def test_a_profile_with_no_level_says_nothing_about_quality(
            self, prepared, monkeypatch):
        monkeypatch.setattr(rules, "video_profiles",
                            lambda: "testAbitrate|-c:v libsvtav1 -b:v 3000k")
        _plan, details = prepared(video_profile="testAbitrate")
        assert not any("quality" in line for line in details)

    def test_static_hdr_metadata_is_named_with_its_figures(self, prepared,
                                                           monkeypatch):
        monkeypatch.setattr(videosource, "hdr_master_display",
                            lambda path: self.HDR)
        monkeypatch.setattr(videosource, "video_color_space",
                            lambda path: ("bt2020nc", "pc", "smpte2084"))
        _plan, details = prepared()
        assert ("clip.mkv: the source's static HDR metadata is kept in the "
                "encode - transfer smpte2084, max CLL 1000,100" in details)

    def test_a_source_without_the_metadata_says_nothing_about_hdr(
            self, prepared, monkeypatch):
        looked = []
        monkeypatch.setattr(videosource, "hdr_master_display",
                            lambda path: looked.append(1) or "")
        _plan, details = prepared()
        assert looked
        assert not any("HDR" in line for line in details)

    def test_the_static_hdr_line_is_not_said_at_normal_verbosity(
            self, prepared, monkeypatch):
        """The gate is the call itself: the probes it would take are not
        taken, and the line is not among the ones the preparation says."""
        looked = []
        monkeypatch.setattr(videosource, "hdr_master_display",
                            lambda path: looked.append(1) or "")
        _plan, details = prepared(verbose=False)
        assert not looked
        assert not any("HDR" in line for line in details)

    def test_a_file_carrying_its_rpu_says_nothing_about_static_hdr(
            self, prepared, monkeypatch):
        monkeypatch.setattr(videosource, "dolby_vision_profile",
                            lambda path: ("8", "0"))
        monkeypatch.setattr(hdr, "dolby_vision_mode_for",
                            lambda relative, profile, enhancement, settings:
                            "1")
        looked = []

        def look(path):
            looked.append(1)
            return self.HDR
        monkeypatch.setattr(videosource, "hdr_master_display", look)
        _plan, details = prepared()
        assert not looked
        assert not any("HDR" in line for line in details)


class TestSvtBuildPerFile:
    """Each file's video goes to the SVT-AV1 build that suits it, out of the
    builds the run found able to run the profile."""

    BUILDS = {
        "/opt/hdr/ffmpeg": probes.SvtBuildFacts("hdr", (4, 3, 1)),
        "/opt/essential/ffmpeg": probes.SvtBuildFacts(
            "essential", (4, 3, 1)),
    }

    @pytest.fixture
    def settle(self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_module.ffmpegselect, "selected_ffmpeg",
                            lambda: "/opt/hdr/ffmpeg")
        monkeypatch.setattr(run_module, "log", lambda text: None)

        def settle(transfer, **values):
            monkeypatch.setattr(videosource, "video_color_space",
                                lambda path: ("", "", transfer))
            settings = rules.Settings(
                input_dir=str(tmp_path), output_dir=str(tmp_path / "out"),
                chunk_root=str(tmp_path / "chunks"), encoder="libsvtav1",
                svt_builds=dict(self.BUILDS), **values)
            plan = run_module.Plan("a.mkv", settings)
            run_module.Run(settings)._settle_svt_build(plan)
            return plan.settings
        return settle

    def test_an_sdr_file_goes_to_essential(self, settle):
        settings = settle("bt709")
        assert settings.svt_ffmpeg == "/opt/essential/ffmpeg"
        assert settings.svt_av1_essential and settings.grain_probe_wanted
        assert rules.video_ffmpeg(settings) == "/opt/essential/ffmpeg"

    @pytest.mark.parametrize("grain", ["", "12"])
    def test_a_pq_file_stays_on_the_runs_build(self, settle, grain):
        assert settle("smpte2084", grain_option=grain).svt_ffmpeg == ""

    def test_a_pinned_level_is_kept(self, settle):
        settings = settle("smpte2084", grain_option="12")
        assert settings.svt_av1_hdr and settings.grain_level == "12"

    def test_svt_fork_pins_every_file(self, settle):
        settings = settle("smpte2084", grain_option="12", svt_fork="essential")
        assert settings.svt_ffmpeg == "/opt/essential/ffmpeg"

    def test_a_non_svt_profile_is_left_alone(self, settle):
        settings = settle("smpte2084", video_profile="x265Fast")
        assert settings.svt_ffmpeg == ""


@pytest.mark.pure
class TestTheChunksOfALateVideo:
    """The source's times count from where the container starts, and the
    upscaler's frame numbers from the video's own first frame."""

    def _tokens(self, monkeypatch, tmp_path, **settings_kwargs):
        seen = []
        monkeypatch.setattr(run_module, "log", lambda *a, **k: None)
        monkeypatch.setattr(run_module.console, "current", lambda: types
                            .SimpleNamespace(show=lambda *a, **k: None))
        monkeypatch.setattr(run_module, "_run_chunk_pool",
                            lambda settings, tokens, width: seen.extend(
                                token.start for token in tokens))
        monkeypatch.setattr(encode, "reconcat_video_only",
                            lambda *a, **k: 0)
        settings = rules.Settings(**settings_kwargs)
        run_module.Run(settings)._encode(
            settings, "clip.mkv", str(tmp_path), 20.0,
            ["0", "10.490", "20.000"], "", starts=[0.5, 10.5])
        return seen

    def test_a_seek_is_in_the_sources_times(self, monkeypatch, tmp_path):
        assert self._tokens(monkeypatch, tmp_path) == ["0", "10.490"]

    def test_the_upscaler_counts_from_the_first_frame(self, monkeypatch,
                                                      tmp_path):
        starts = self._tokens(monkeypatch, tmp_path, upscale_size="64x64",
                              upscale_fps="25/1")
        assert [upscale.frame_at(start, "25/1") for start in starts] == [0, 250]

    def test_hardware_chunk_pool_caps_width_at_nvenc_engines(self, monkeypatch,
                                                             tmp_path):
        seen = []
        monkeypatch.setattr(run_module, "log", lambda *a, **k: None)
        monkeypatch.setattr(run_module.console, "current", lambda: types
                            .SimpleNamespace(show=lambda *a, **k: None))
        monkeypatch.setattr(run_module, "_run_chunk_pool",
                            lambda settings, tokens, width: seen.append(
                                (len(tokens), width)))
        monkeypatch.setattr(encode, "reconcat_video_only",
                            lambda *a, **k: 0)
        settings = rules.Settings(hardware_encode=True, nvenc_engines=3)
        bounds = ["0"] + ["%.3f" % (i * 60.0) for i in range(1, 9)] + ["600.000"]
        run_module.Run(settings)._encode(
            settings, "clip.mkv", str(tmp_path), 600.0, bounds, "")
        assert seen == [(9, 3)]
