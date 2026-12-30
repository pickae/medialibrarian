"""Tests for medialib.lib.scenecuts - which picture change a chunk cut moves to.

The frames here are handed straight to the choice, so what is pinned is the
choice itself; what ffmpeg reports about a real picture is
tests/lib/test_scenecuts_media.py.
"""

import types

import pytest

from medialib.lib import scenecuts
from medialib.lib.scenecuts import Frame

pytestmark = pytest.mark.pure

STEP = 1 / 24


def _frames(start, count, cuts=(), blacks=()):
    """``count`` frames at 24 fps from ``start``; the indexes in ``cuts`` score
    as a hard cut and those in ``blacks`` are black."""
    return [Frame(start + index * STEP, 40.0 if index in cuts else 0.5,
                  index in blacks) for index in range(count)]


class TestPickCut:
    def test_nothing_changing_is_no_cut(self):
        assert scenecuts.pick_cut(_frames(90, 480), 100) is None

    def test_a_hard_cut_is_found_with_the_frame_before_it(self):
        frames = _frames(90, 480, cuts={100})
        assert scenecuts.pick_cut(frames, 100) == (
            frames[99].time, frames[100].time, "scene")

    def test_black_is_found(self):
        cut = scenecuts.pick_cut(_frames(90, 480, blacks={300}), 100)
        assert cut.kind == "black"

    def test_the_nearest_change_wins_whatever_it_is(self):
        frames = _frames(90, 480, cuts={20}, blacks={250})
        assert scenecuts.pick_cut(frames, 100) == (
            frames[249].time, frames[250].time, "black")

    def test_a_score_under_the_threshold_is_motion_not_a_cut(self):
        frames = [f._replace(score=scenecuts.SCENE_SCORE - 0.1)
                  for f in _frames(90, 480)]
        assert scenecuts.pick_cut(frames, 100) is None

    def test_the_first_frame_of_the_window_is_never_the_cut(self):
        """It scores against nothing, so a high score there says nothing."""
        assert scenecuts.pick_cut(_frames(90, 480, cuts={0}), 90) is None

    def test_no_frames_is_no_cut(self):
        assert scenecuts.pick_cut([], 100) is None


class TestSeekPoint:
    @pytest.mark.parametrize("rate", [24000 / 1001, 25, 30000 / 1001,
                                      60000 / 1001])
    def test_it_is_a_quarter_of_a_frame_early_once_written(self, rate):
        """Halfway, every frame of the chunk would sit on the edge between two
        ticks of the encoder's clock."""
        for index in range(5000, 5100):
            time = index / rate
            written = float("%.3f" % scenecuts.seek_point(
                time - 1 / rate, time))
            assert 0.2 < (time - written) * rate < 0.3


class TestFirstFrame:
    def test_it_is_when_the_video_starts(self):
        assert scenecuts.first_frame(
            "s", 2.0, frames_of=lambda *a: _frames(0.5, 10)) == 0.5

    def test_nothing_read_is_not_known(self):
        assert scenecuts.first_frame("s", 2.0, frames_of=lambda *a: []) is None


class TestWindowFrames:
    def test_the_times_count_from_the_point_that_was_sought(self, monkeypatch):
        """A cut lies at any fraction of a millisecond and the seek is written
        in whole ones."""
        asked = []

        def run(argv, **_kwargs):
            asked.append(argv[argv.index("-ss") + 1])
            return types.SimpleNamespace(
                stdout=b"frame:0    pts:0       pts_time:0\n")
        monkeypatch.setattr(scenecuts.subprocess, "run", run)
        frames = scenecuts.window_frames("s", 7.33349, 1.0)
        assert asked == ["7.333"]
        assert frames[0].time == 7.333

    def test_a_window_the_hardware_could_not_read_is_read_on_the_cpus(
            self, monkeypatch):
        """An empty span would quietly leave every cut in it unfound, so a
        hardware read that comes back empty is read again on the CPU's."""
        asked = []

        def run(argv, **_kwargs):
            hard = "-hwaccel" in argv
            asked.append(hard)
            if hard:
                return types.SimpleNamespace(stdout=b"")
            return types.SimpleNamespace(
                stdout=b"frame:0    pts:0       pts_time:1\n")

        monkeypatch.setattr(scenecuts.subprocess, "run", run)
        frames = scenecuts.window_frames("s", 2.0, 3.0, "-hwaccel cuda")
        assert asked == [True, False]
        assert len(frames) == 1 and frames[0].time == 3.0

    def test_a_window_that_reads_is_read_once(self, monkeypatch):
        asked = []

        def run(argv, **_kwargs):
            asked.append("-hwaccel" in argv)
            return types.SimpleNamespace(
                stdout=b"frame:0    pts:0       pts_time:0.5\n")

        monkeypatch.setattr(scenecuts.subprocess, "run", run)
        frames = scenecuts.window_frames("s", 2.0, 3.0, "-hwaccel cuda")
        assert asked == [True]
        assert len(frames) == 1

    def test_fallback_keeps_extra_flags_and_software_empty_does_not_retry(
            self, monkeypatch):
        seen = []

        def run(argv, **_kwargs):
            seen.append(list(argv))
            if "-hwaccel" in argv:
                return types.SimpleNamespace(stdout=b"")
            return types.SimpleNamespace(
                stdout=b"frame:0    pts:0       pts_time:1\n")

        monkeypatch.setattr(scenecuts.subprocess, "run", run)
        frames = scenecuts.window_frames("s", 2.0, 3.0, "-hwaccel cuda",
                                         scenecuts._SPAN_FLAGS)
        assert len(frames) == 1
        assert len(seen) == 2
        assert "-hwaccel" in seen[0] and "-threads" in seen[0]
        assert "-hwaccel" not in seen[1] and "-threads" in seen[1]

        seen.clear()
        monkeypatch.setattr(scenecuts.subprocess, "run",
                            lambda argv, **_kw: (seen.append(argv),
                                                 types.SimpleNamespace(stdout=b""))[1])
        assert scenecuts.window_frames("s", 2.0, 3.0, "",
                                       scenecuts._SPAN_FLAGS) == []
        assert len(seen) == 1


class TestAlignedBounds:
    @pytest.fixture
    def probed(self):
        calls = []

        def frames_of(changes):
            def probe(source, start, span, accel):
                calls.append((start, span))
                return [Frame(start + i * STEP, 0.5, False)
                        if start + i * STEP not in changes
                        else Frame(start + i * STEP, 40.0, False)
                        for i in range(int(span * 24) + 1)]
            return probe
        return calls, frames_of

    def test_every_interior_cut_is_searched_around_its_own_target(self, probed):
        calls, frames_of = probed
        scenecuts.aligned_bounds("s", ["0", "1200.000", "2400.000", "3600.000"],
                                 frames_of=frames_of(set()))
        assert calls == [(0.0, 10.0), (1190.0, 20.0), (2390.0, 20.0)]

    def test_the_window_shrinks_to_a_quarter_of_a_short_chunk(self, probed):
        calls, frames_of = probed
        scenecuts.aligned_bounds("s", ["0", "8.000", "16.000"],
                                 frames_of=frames_of(set()))
        assert calls == [(0.0, 8.0), (6.0, 4.0)]

    def test_a_cut_with_nothing_near_goes_to_the_nearest_frame(self, probed):
        _calls, frames_of = probed
        out, kinds, starts, lasts = scenecuts.aligned_bounds(
            "s", ["0", "1200.010", "2400.000"], frames_of=frames_of(set()))
        assert kinds == ["even"]
        assert starts == [0.0, pytest.approx(1200.01, abs=STEP / 2)]
        assert lasts == [pytest.approx(starts[1] - STEP), None]
        assert starts[1] - float(out[1]) == pytest.approx(STEP / 4, abs=0.001)

    def test_the_ends_are_never_moved(self, probed):
        _calls, frames_of = probed
        change = 1190.0 + 100 * STEP
        out, kinds, starts, lasts = scenecuts.aligned_bounds(
            "s", ["0", "1200.000", "2401.250"], frames_of=frames_of({change}))
        assert out[0] == "0" and out[-1] == "2401.250"
        assert kinds == ["scene"]
        assert starts == [0.0, change]
        assert lasts == [pytest.approx(change - STEP), None]
        assert 1190.0 + 99 * STEP < float(out[1]) < change

    def test_a_video_that_starts_late_says_when(self):
        def late(source, start, span, accel):
            return [Frame(start + 0.021 + i * STEP, 0.5, False)
                    for i in range(48)]
        _out, _kinds, starts, _lasts = scenecuts.aligned_bounds(
            "s", ["0", "20.000", "40.000"], frames_of=late)
        assert starts[0] == 0.021

    def test_a_video_that_starts_after_a_cut_starts_the_chunk_it_is_in(self):
        def later(source, start, span, accel):
            return [Frame(25.0, 0.5, False)] if start + span > 25 else []
        _out, _kinds, starts, _lasts = scenecuts.aligned_bounds(
            "s", ["0", "20.000", "40.000", "60.000"], late=25.0,
            frames_of=later)
        assert starts == [None, 25.0, None]

    def test_a_file_encoded_whole_is_not_probed(self, probed):
        calls, frames_of = probed
        assert scenecuts.aligned_bounds("s", [], frames_of=frames_of(set())) == (
            [], [], [], [])
        assert calls == []

    def test_an_unreadable_source_is_cut_where_the_arithmetic_says(self):
        bounds = ["0", "20.000", "40.000"]
        assert scenecuts.aligned_bounds(
            "s", bounds, frames_of=lambda *a: []) == (
                bounds, ["even"], [None, None], [None, None])


class TestParse:
    def test_the_printed_frames_are_read(self):
        text = ("frame:0    pts:0       pts_time:0\n"
                "lavfi.scd.mafd=0.000\nlavfi.scd.score=0.000\n"
                "frame:1    pts:42      pts_time:0.0417\n"
                "lavfi.scd.mafd=31.0\nlavfi.scd.score=36.423\n"
                "lavfi.blackframe.pblack=100\n")
        assert scenecuts._parse(text, 10.0) == [
            Frame(10.0, 0.0, False), Frame(10.0417, 36.423, True)]

    def test_nothing_printed_is_no_frames(self):
        assert scenecuts._parse("", 10.0) == []


class TestDescribe:
    def test_each_kind_is_counted(self):
        assert scenecuts.describe(["scene", "black", "scene"]) == (
            "2 on a scene change, 1 on black")

    def test_an_even_cut_says_so(self):
        assert scenecuts.describe(["even"]) == "1 with no change nearby"

    def test_no_cuts_is_nothing_to_say(self):
        assert scenecuts.describe([]) == ""
