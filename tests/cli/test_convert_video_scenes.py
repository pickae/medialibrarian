"""convert-video scene by scene: which files it is for, how many encoders share
one, and what each encoder is given. The encodes themselves are in
`test_convert_video_scenes_media.py`."""

from __future__ import annotations

import threading
import types

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_run as run_module
from medialib.cli import convert_video_scenes as scenes
from medialib.cli import convert_video_startup as startup
from medialib.lib import encoderuns

GRAIN = frozenset({"grain"})
AV1 = "-c:v libsvtav1 -crf 24 -svtav1-params tune=0"
GIB = 1024 ** 3


def _run(start, last, end, grain, final=False, before=None):
    return encoderuns.Run(before, start, last, end, (start,), grain, final)


# 25 frames a second, the picture 0.04 s after the sound.
RUNS = [_run(0.04, 21.96, 22.0, 8),
        _run(22.0, 60.96, 61.0, 0, before=21.96),
        _run(61.0, 99.96, 100.0, 31, final=True, before=60.96)]


@pytest.mark.pure
class TestWhatIsRefused:

    def _refusal(self, video_args=AV1, **settings):
        return scenes.refusal(rules.Settings(per_scene=GRAIN, **settings),
                              video_args)

    def test_a_measured_profile_is_not(self):
        assert self._refusal() == ""
        assert self._refusal(grain_option="0") == ""
        assert self._refusal(video_profile="av1Animation", grain_option="0") == ""
        assert self._refusal(auto_video_profile=True,
                             video_profile="av1Animation") == ""

    @pytest.mark.parametrize("video_args, settings, said", [
        ("-c:v libx265", {}, "AV1 software"),
        ("-c:v av1_nvenc", {}, "AV1 software"),
        (AV1, {"grain_option": "12"}, "-g 12"),
        (AV1, {"grain_option": "off"}, "-g off"),
        (AV1, {"upscale_resolution": "1080p"}, "-u"),
        (AV1, {"video_profile": "av1Animation"}, "-g 0"),
    ])
    def test_what_has_no_grain_to_settle_is(self, video_args, settings, said):
        assert said in self._refusal(video_args, **settings)

    @pytest.mark.parametrize("asked", [None, frozenset({"off"})])
    def test_nothing_is_unless_it_was_asked_for(self, asked):
        settings = rules.Settings(per_scene=asked, grain_option="12")
        assert scenes.refusal(settings, "-c:v libx265") == ""


@pytest.mark.pure
class TestAQualityLevelForEach:

    QUALITY = frozenset({"quality"})

    @pytest.mark.parametrize("video_args, settings, said", [
        ("-c:v libx265 -crf 20", {}, "AV1 software"),
        (AV1, {"upscale_resolution": "1080p"}, "-u"),
        ("-c:v libsvtav1 -b:v 4M", {}, "bitrate"),
    ])
    def test_what_is_refused(self, video_args, settings, said):
        refused = scenes.refusal(rules.Settings(per_scene=self.QUALITY, **settings),
                                 video_args)
        assert "-S quality" in refused and said in refused

    def test_a_film_without_grain_can_have_it(self):
        settings = rules.Settings(per_scene=self.QUALITY, grain_option="off")
        assert scenes.refusal(settings, AV1) == ""
        assert scenes.quality_wanted(settings) and not scenes.grain_wanted(settings)

    def test_the_level_stays_inside_the_scale(self):
        assert [rules.quality_level(rules.with_quality(AV1, by))
                for by in (0, -3, 5, 99, -99)] == [24, 21, 29, 63, 1]

    def test_what_is_scored_is_encoded_fast(self):
        args, filters = rules.scoring_args(
            "-c:v libsvtav1 -crf 24 -preset 5 -svtav1-params tune=0 -vf crop=8:8")
        assert "-preset 10 " in args and "lp=2" in args and "-vf" not in args
        assert filters == "crop=8:8"
        assert "-preset 12" in rules.scoring_args(
            "-c:v libsvtav1 -preset 12 -svtav1-params tune=0")[0]

    def test_each_run_has_its_own(self, monkeypatch):
        monkeypatch.setattr(rules, "build_video_args", lambda *_a: AV1)
        monkeypatch.setattr(scenes.videosource, "start_shift", lambda _p: 0.0)
        settings = rules.Settings(scene_quality=True, grain_level="7")
        cuts = scenes.Cuts()
        runs = [run._replace(change=by)
                for run, by in zip(RUNS, (-2, 0, 5), strict=True)]
        made = [chunk.args for chunk, _size in scenes.chunks(
            "film.mkv", "/in/film.mkv", 100.0, runs, settings, cuts)]
        assert made == [AV1.replace("24", str(level)) for level in (22, 24, 29)]
        assert cuts.described(1) == "3 runs, quality 22-29, +1 for size"


@pytest.mark.pure
class TestWhichFilesGetIt:

    @pytest.mark.parametrize("estimated", [{"grain_auto": True},
                                           {"grain_probe_wanted": True}])
    def test_one_whose_grain_is_estimated(self, estimated):
        assert scenes.grain_wanted(rules.Settings(per_scene=GRAIN, **estimated))

    @pytest.mark.parametrize("settings", [
        {}, {"grain_level": "12"}, {"grain_tune": True},
        {"grain_probe_wanted": True, "upscale_resolution": "1080p"}])
    def test_no_other(self, settings):
        assert not scenes.grain_wanted(rules.Settings(per_scene=GRAIN,
                                                      **settings))

    @pytest.mark.parametrize("own", [True, False])
    def test_the_default_goes_by_the_build(self, own, monkeypatch):
        monkeypatch.setattr(rules, "GRAIN_PER_SCENE", {own: True, not own: False})
        for build in (True, False):
            settings = rules.Settings(grain_probe_wanted=True,
                                      svt_av1_auto_grain=build)
            assert scenes.grain_wanted(settings) == (build == own)
            settings.per_scene = frozenset({"off"})
            assert not scenes.grain_wanted(settings)


@pytest.mark.pure
class TestHowManyEncoders:

    def test_the_cores_decide_while_there_is_memory(self):
        plenty = 1000 * GIB
        assert rules.encoder_count_for(1920, 1080, 32, plenty) \
            == rules.chunk_count_for(1920, 1080, 32)
        assert rules.encoder_count_for(3840, 2160, 32, plenty) \
            == rules.SCENE_ENCODERS["2160p"] \
            > rules.chunk_count_for(3840, 2160, 32)
        assert rules.encoder_count_for(3840, 2160, 8, plenty) == 1

    def test_the_memory_does_when_it_is_short(self):
        # 18 GiB each, out of 80 % of what is free.
        assert rules.encoder_count_for(3840, 2160, 32, 46 * GIB) == 2
        assert rules.encoder_count_for(3840, 2160, 32, 44 * GIB) == 1
        assert rules.encoder_count_for(3840, 2160, 32, 1 * GIB) == 1

    def test_memory_that_cannot_be_read_limits_nothing(self):
        assert rules.encoder_count_for(3840, 2160, 32, 0) \
            == rules.SCENE_ENCODERS["2160p"]

    def test_the_low_memory_switch_goes_by_them(self):
        free = 30 * GIB
        assert not rules.svt_av1_low_memory_needed(3840, 2160, 32, free)
        assert rules.svt_av1_low_memory_needed(3840, 2160, 32, free, workers=2)


@pytest.mark.pure
class TestTheGrainOfOneEncode:

    def test_a_level_takes_the_place_of_the_estimate(self):
        settings = rules.Settings(grain_auto=True, svt_av1_auto_grain=True)
        args = rules.with_grain(AV1, 12, settings)
        assert "film-grain=12:film-grain-denoise=1:fgs-seed=-1:tune=0" in args
        assert "film-grain=-1" not in args

    def test_level_0_asks_for_none(self):
        assert rules.with_grain(AV1, 0, rules.Settings()) == AV1


@pytest.mark.pure
class TestTheChunksOfTheRuns:

    @pytest.fixture
    def made(self, monkeypatch):
        looked = []

        def args(base, path, settings):
            looked.append((settings.grain_auto, settings.grain_level))
            return AV1
        monkeypatch.setattr(rules, "build_video_args", args)
        monkeypatch.setattr(scenes.videosource, "start_shift", lambda _p: 0.01)
        cuts = scenes.Cuts()
        settings = rules.Settings(grain_auto=True, grain_level="7",
                                  scene_grain=True)
        chunks = list(scenes.chunks("film.mkv", "/in/film.mkv", 100.02, RUNS,
                                    settings, cuts))
        # The source is asked once, and what every run shares names no grain.
        assert looked == [(False, "0")]
        return chunks, cuts

    def test_they_tile_the_film(self, made):
        chunks, cuts = made
        assert [chunk.start for chunk, _size in chunks] \
            == ["0", "21.990", "60.990"] == cuts.bounds[:-1]
        for (one, _), (two, _) in zip(chunks, chunks[1:], strict=False):
            assert float(one.start) + float(one.span) \
                == pytest.approx(float(two.start))
        assert [chunk.final for chunk, _size in chunks] == [False, False, True]
        assert [chunk.number for chunk, _size in chunks] == [0, 1, 2]
        assert cuts.bounds[-1] == "100.020"

    def test_the_join_is_told_every_first_and_last_frame(self, made):
        _chunks, cuts = made
        assert cuts.starts == [pytest.approx(0.05), 22.0, 61.0]
        assert cuts.lasts == [21.96, 60.96, None]

    def test_each_has_its_own_grain(self, made):
        chunks, cuts = made
        assert ["film-grain=8:" in chunks[0][0].args,
                "film-grain" in chunks[1][0].args,
                "film-grain=31:" in chunks[2][0].args] == [True, False, True]
        assert cuts.described() == "3 runs, grain 0-31"

    def test_the_longest_is_the_largest(self, made):
        chunks, _cuts = made
        assert [size for _chunk, size in chunks] == pytest.approx([21.96, 39, 39])


@pytest.mark.pure
class TestMeasuringBesideTheRest:

    def test_a_run_can_be_read_before_the_next_is_known(self):
        go_on = threading.Event()

        def slowly():
            yield RUNS[0]
            assert go_on.wait(10)
            yield RUNS[1]
        measuring = scenes.Measuring(slowly())
        assert measuring.first() == RUNS[0]
        go_on.set()
        assert list(measuring) == RUNS[:2] == list(measuring)

    def test_a_film_with_none_has_no_first(self):
        assert scenes.Measuring(iter(())).first() is None

    def test_what_went_wrong_reaches_whoever_reads(self):
        def broken():
            yield RUNS[0]
            raise OSError("gone")
        measuring = scenes.Measuring(broken())
        assert measuring.first() == RUNS[0]
        with pytest.raises(OSError, match="gone"):
            list(measuring)


@pytest.mark.pure
class TestTheVideoPass:

    @pytest.fixture
    def plan(self, monkeypatch, tmp_path):
        said: list = []
        monkeypatch.setattr(run_module, "log", said.append)
        monkeypatch.setattr(run_module.console, "current", lambda: types
                            .SimpleNamespace(show=lambda *a, **k: None))
        monkeypatch.setattr(rules, "build_video_args", lambda *_a: AV1)
        monkeypatch.setattr(run_module.videosource, "start_shift",
                            lambda _path: 0.0)
        settings = rules.Settings(input_dir=str(tmp_path), encoders=3,
                                  chunk_root=str(tmp_path / "chunks"),
                                  scene_grain=True, grain_probe_wanted=True)
        plan = run_module.Plan("film.mkv", settings)
        plan.video_duration, plan.said = 100.02, said
        return plan

    def test_the_runs_go_out_and_are_joined(self, plan, monkeypatch):
        queued: dict = {}

        def pool(items, jobs, target, _arguments, **options):
            queued.update(options, jobs=jobs, target=target, items=list(items))
        monkeypatch.setattr(run_module.workerpool, "run", pool)
        joined = []
        monkeypatch.setattr(encode, "reconcat_video_only",
                            lambda *args: joined.append(args) or 0)
        plan.measuring = scenes.Measuring(iter(RUNS))
        assert run_module.Run(plan.settings)._encode_scenes(plan)
        assert (queued["jobs"], queued["prepared"], queued["start_after"]) \
            == (3, True, 1)
        assert queued["target"] is encode.encode_video_chunk
        assert len(queued["items"]) == 3
        assert plan.settings.first_frame == RUNS[0].start
        (_name, bounds, starts, lasts, duration, _settings), = joined
        assert len(bounds) == 4 and len(starts) == len(lasts) == 3
        assert duration == 100.02
        assert any("3 runs, grain 0-31" in line for line in plan.said)

    def test_a_film_that_cannot_be_measured_gets_one_setting(self, plan,
                                                             monkeypatch):
        """A file is never lost to its scenes: it is encoded the other way, and
        the log says so."""
        monkeypatch.setattr(run_module.videograin, "grain_level_for",
                            lambda *_a: "19")
        cut = []
        monkeypatch.setattr(run_module.Run, "_settle_chunks",
                            lambda self, plan: cut.append(plan))
        plan.measuring = scenes.Measuring(iter(()))
        assert not run_module.Run(plan.settings)._encode_scenes(plan)
        assert cut == [plan]
        assert (plan.settings.grain_level, plan.settings.encoders) == ("19", 0)
        assert any("none could be measured" in line for line in plan.said)

    def test_an_interrupt_starts_nothing(self, plan, monkeypatch):
        monkeypatch.setattr(run_module.safety, "abort_requested", lambda: True)
        monkeypatch.setattr(run_module.workerpool, "run", pytest.fail)
        plan.measuring = scenes.Measuring(iter(()))
        assert run_module.Run(plan.settings)._encode_scenes(plan)


@pytest.mark.pure
def test_the_summary_says_what_the_grain_goes_by(monkeypatch):
    said: list = []
    monkeypatch.setattr(startup, "log", said.append)
    for estimate, other in (("grain_auto", "own estimate"),
                            ("grain_probe_wanted", "one level per film")):
        startup._summarise_grain(rules.Settings(
            encoder="libsvtav1", per_scene=GRAIN, **{estimate: True}), "")
        assert "each stretch of scenes" in said[-1] and other in said[-1]


@pytest.mark.pure
def test_a_chunk_says_how_many_there_are_where_it_is_known():
    chunk = rules.Chunk("film.mkv", 4, "0", "1", False)
    assert chunk.label == "film.mkv (chunk 5)"
    assert chunk._replace(total=9).label == "film.mkv (chunk 5 of 9)"
