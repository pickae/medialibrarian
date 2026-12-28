"""Tests for medialib.lib.encoderuns - how scenes become blocks and blocks
become runs, with the frames and the grain handed in."""

import concurrent.futures
import itertools
import random

import pytest

from medialib.lib import encoderuns, safety, scenecuts, videograin
from medialib.lib.encoderuns import Block
from medialib.lib.scenecuts import Frame

pytestmark = pytest.mark.pure

FPS = 5


def _film(seconds, cuts=(), black=(), start=0.0):
    """Frames at FPS, a scene beginning at each of ``cuts``."""
    return [Frame(start + at / FPS, 40.0 if start + at / FPS in cuts else 0.5,
                  start + at / FPS in black) for at in range(int(seconds * FPS))]


def _blocks(frames, end, longest=1000.0, named=()):
    return list(encoderuns.blocks(frames, end, longest, named))


def _spans(found):
    return [(one.start, one.end) for one in found]


# --- blocks -------------------------------------------------------------------

def test_scenes_are_collected_until_there_is_enough_of_them():
    found = _blocks(_film(90, cuts=(5.0, 12.0, 26.0, 31.0, 50.0)), 90.0)
    assert _spans(found) == [(0.0, 26.0), (26.0, 50.0), (50.0, 90.0)]
    assert found[0].scenes == (0.0, 5.0, 12.0)
    assert found[1].scenes == (26.0, 31.0)


def test_a_block_knows_the_frames_around_its_start():
    found = _blocks(_film(60, cuts=(30.0,)), 60.0)
    assert (found[0].before, found[0].last) == (None, 29.8)
    assert (found[1].before, found[1].start, found[1].last) == (29.8, 30.0, 59.8)


def test_a_short_end_joins_the_block_before_it():
    found = _blocks(_film(55, cuts=(25.0, 50.0)), 55.0)
    assert _spans(found) == [(0.0, 25.0), (25.0, 55.0)]
    assert found[1].scenes == (25.0, 50.0) and found[1].last == 54.8


def test_a_scene_longer_than_the_longest_run_is_split():
    found = _blocks(_film(100), 100.0, longest=30.0)
    assert all(one.seconds <= 30.0 + 1 / FPS for one in found[:-1])
    # What is left at the end is too short to stand alone.
    assert len(found) == 3 and found[-1].end == 100.0
    # Nothing begins where a scene was only split.
    assert [one.scenes for one in found] == [(0.0,), (), ()]


def test_a_long_scene_is_split_on_black_where_there_is_some():
    found = _blocks(_film(80, black=(10.0, 24.0)), 80.0, longest=40.0)
    assert found[0].end == found[1].start == 24.0


def test_a_scene_change_after_a_split_on_black_is_kept():
    found = _blocks(_film(70, cuts=(35.0, 55.0), black=(24.0,)), 70.0, longest=34.0)
    assert found[1].start == 24.0 and found[1].scenes == (35.0, 55.0)


def test_a_block_begins_at_every_named_time():
    found = _blocks(_film(120, cuts=(30.0,)), 120.0, named=(70.03, 34.0))
    assert _spans(found) == [(0.0, 34.0), (34.0, 70.0), (70.0, 120.0)]
    assert [one.fixed for one in found] == [False, True, True]
    # A scene changes there, whatever the picture does.
    assert found[1].scenes == (34.0,)


def test_two_named_times_close_together_leave_a_short_block():
    found = _blocks(_film(90), 90.0, named=(40.0, 45.0))
    assert _spans(found) == [(0.0, 40.0), (40.0, 45.0), (45.0, 90.0)]


def test_a_time_named_at_or_before_the_first_frame_is_its_start():
    found = _blocks(_film(50, start=1.5), 51.5, named=(0.0, 1.5))
    assert _spans(found) == [(1.5, 51.5)]


def test_a_film_without_frames_has_no_blocks():
    assert _blocks([], 90.0) == []


def test_blocks_always_tile_the_film():
    for seed in range(300):
        rng = random.Random(seed)
        seconds = rng.randrange(1, 400)
        frames = [Frame(at / FPS, rng.choice((0.0,) * 40 + (30.0,)),
                        rng.random() < 0.01) for at in range(seconds * FPS)]
        named = tuple(rng.uniform(0, seconds - 1 / FPS) for _ in range(rng.randrange(4)))
        longest = rng.choice((20.0, 35.0, 90.0))
        found = _blocks(frames, float(seconds), longest, named)
        assert found[0].start == 0.0 and found[-1].end == seconds
        for one, other in itertools.pairwise(found):
            assert one.end == other.start and one.last == other.before
            assert one.seconds >= encoderuns.SHORTEST - 1e-6 or one.fixed \
                or other.fixed
        for one in found:
            assert one.seconds <= longest + encoderuns.SHORTEST + 2 / FPS
        starts = [one.start for one in found]
        for at in named:
            assert min(abs(at - start) for start in starts) <= 0.5 / FPS + 1e-6


# --- grain --------------------------------------------------------------------

def _level(level):
    """A sigma that is measured as ``level``."""
    return videograin.GRAIN_PROBE_MID * 2 ** (
        (level - 20.5) / videograin.GRAIN_PROBE_SLOPE)


def _graded(sigmas, count):
    """The levels of ``count`` blocks of 30 seconds, ``sigmas`` by the block."""
    found = [Block(None, at * 30.0, at * 30.0 + 29, at * 30.0 + 30, ())
             for at in range(count)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        return [one.grain for one in encoderuns.graded(
            found, lambda at: sigmas.get(int(at // 30)), pool, 4)]


def test_every_block_has_the_level_of_its_own_grain():
    assert _graded({0: _level(8), 1: _level(30), 2: _level(12)}, 3) == [8, 30, 12]


def test_the_median_of_the_samples_decides():
    at = iter((_level(10), _level(12), _level(45)))
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        found = list(encoderuns.graded([Block(None, 0.0, 29.0, 30.0, ())],
                                       lambda _at: next(at), pool, 1))
    assert found[0].grain == 12


def test_a_block_that_cannot_be_measured_has_the_level_before_it():
    assert _graded({0: _level(8), 2: _level(30)}, 4) == [8, 8, 30, 30]


def test_what_cannot_be_measured_at_the_start_has_the_first_level_there_is():
    assert _graded({2: _level(14)}, 3) == [14, 14, 14]


def test_a_film_that_cannot_be_measured_has_no_grain():
    assert _graded({}, 3) == [0, 0, 0]


# --- runs ---------------------------------------------------------------------

def _runs(levels, longest=1000.0, fixed=(), seconds=30.0):
    found = [Block(at * seconds - 1 if at else None, at * seconds,
                   (at + 1) * seconds - 1, (at + 1) * seconds, (at * seconds,),
                   at in fixed, level) for at, level in enumerate(levels)]
    return list(encoderuns.merged(found, longest))


def test_neighbours_with_about_the_same_grain_are_one_run():
    found = _runs([10, 12, 11, 20, 21])
    assert [(one.start, one.end, one.grain) for one in found] == [
        (0.0, 90.0, 11), (90.0, 150.0, 21)]
    assert found[0].scenes == (0.0, 30.0, 60.0)
    assert (found[0].before, found[1].before) == (None, 89.0)


def test_grain_that_creeps_up_does_not_become_one_run():
    assert [one.grain for one in _runs([10, 12, 14, 16])] == [11, 15]


def test_a_run_is_never_longer_than_the_longest():
    assert [one.end - one.start for one in _runs([10] * 5, longest=70.0)] \
        == [60.0, 60.0, 30.0]


def test_a_named_time_begins_a_run_whatever_the_grain():
    assert [one.start for one in _runs([10] * 4, fixed=(2,))] == [0.0, 60.0]


def test_the_last_run_says_so():
    assert [one.final for one in _runs([10, 20, 30])] == [False, False, True]


def test_a_run_is_sought_between_its_first_frame_and_the_one_before():
    first, second = _runs([10, 20])
    assert first.seek == 0.0
    assert second.seek == scenecuts.seek_point(29.0, 30.0)


def test_the_longest_run_goes_by_the_film_and_its_encoders():
    assert encoderuns.longest_for(7200.0, 4) == 450.0
    assert encoderuns.longest_for(60.0, 8) == 2 * encoderuns.SHORTEST


# --- the whole of it ----------------------------------------------------------

@pytest.fixture
def decoded(monkeypatch):
    """A film of 600 seconds, its grain changing in the middle."""
    film = _film(600, cuts=tuple(float(at) for at in range(25, 600, 25)))
    monkeypatch.setattr(
        scenecuts.film_frames, "__defaults__",
        (*scenecuts.film_frames.__defaults__[:-1],
         lambda _source, start, span, _accel: [
             frame for frame in film if start <= frame.time <= start + span]))
    monkeypatch.setattr(videograin, "grain_probe_sample",
                        lambda _source, at, *_rest: str(
                            _level(10 if float(at) < 300 else 25)))


def test_a_film_with_two_amounts_of_grain_is_two_kinds_of_run(decoded):
    found = list(encoderuns.runs("film", 600.0, (1920, 1080), 1, lanes=3))
    assert [(one.start, one.end, one.grain) for one in found] == [
        (0.0, 150.0, 10), (150.0, 300.0, 10), (300.0, 450.0, 25),
        (450.0, 600.0, 25)]


def test_an_interrupt_ends_the_runs_without_a_last_one(decoded, monkeypatch):
    found = encoderuns.runs("film", 600.0, (1920, 1080), 1, lanes=1)
    assert next(found).start == 0.0
    monkeypatch.setattr(encoderuns.safety, "abort_requested", lambda: True)
    assert list(found) == []
    assert safety is encoderuns.safety


# --- changes of picture --------------------------------------------------------

def _changes(*scores):
    return [at for at, (_frame, cut) in enumerate(scenecuts.changes(
        Frame(at / FPS, score, False) for at, score in enumerate(scores))) if cut]


def test_a_weak_cut_counts_where_it_stands_out():
    assert _changes(0.1, 0.2, 0.1, 4.0, 0.2, 0.1) == [3]


def test_motion_that_scores_alike_from_frame_to_frame_is_none():
    assert _changes(0.1, 1.5, 3.5, 5.0, 7.0, 6.0, 8.0) == []


def test_a_change_too_small_to_be_a_cut_is_none():
    assert _changes(0.0, 0.0, 0.0, 2.9) == []


# --- every frame of a film ----------------------------------------------------

def _read(film, end, lanes=3, off=0.0):
    """The film read in spans of 10 seconds, every second one a rounding off."""
    asked = []

    def frames_of(_source, start, span, _accel):
        asked.append(start)
        late = off * (len(asked) % 2 == 0)
        return [frame._replace(time=frame.time + late) for frame in film
                if start <= frame.time + late <= start + span]

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return list(scenecuts.film_frames("film", end, pool, lanes, span=10.0,
                                          frames_of=frames_of)), asked


@pytest.mark.parametrize("off", (0.0, 0.001, -0.001))
def test_every_frame_is_read_once_where_spans_meet(off):
    film = _film(43)
    spans, _asked = _read(film, 43.0, off=off)
    frames = [frame.time for span in spans for frame in span]
    assert len(spans) == 5 and len(frames) == len(film)
    assert frames == pytest.approx([frame.time for frame in film], abs=0.002)


def test_a_span_is_read_from_a_little_before_its_start():
    _spans_read, asked = _read(_film(25), 25.0)
    assert asked == [0.0, 9.5, 19.5]


def test_no_more_spans_are_begun_than_lanes_ahead():
    asked = []
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        found = scenecuts.film_frames(
            "film", 1000.0, pool, 2, span=10.0,
            frames_of=lambda _source, start, *_rest: asked.append(start) or [])
        next(found)
        found.close()
    assert len(asked) <= 3


class TestAQualityLevelForEach:

    @staticmethod
    def _block(at, change=0, grain=8):
        return encoderuns.Block(None if at == 0 else at - 0.04, float(at), at + 19.96,
                                at + 20.0, (float(at),), grain=grain, change=change)

    def test_blocks_are_settled_in_film_order(self):
        class Film:
            def __init__(self):
                self.seen = []

            def settle(self, looks, seconds):
                self.seen.append((looks, seconds))
                return len(self.seen)
        film = Film()
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            found = list(encoderuns.levelled(
                [self._block(0), self._block(20)],
                lambda block, at: None if at < 10 else block.start, film, pool, 3))
        assert [block.change for block in found] == [1, 2]
        assert film.seen == [([0.0, 0.0], 20.0), ([20.0] * 3, 20.0)]

    def test_neighbours_join_while_both_settings_are_close(self):
        runs = list(encoderuns.merged([
            self._block(0, -3), self._block(20, -2), self._block(40, 0),
            self._block(60, 0, grain=30), self._block(80, 1, grain=30)], 1000))
        assert [(run.start, run.grain, run.change) for run in runs] == [
            (0.0, 8, -2), (40.0, 8, 0), (60.0, 30, 0)]
