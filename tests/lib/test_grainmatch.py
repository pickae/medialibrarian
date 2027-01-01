"""Tests for medialib.lib.grainmatch - what an encode lost of a film's grain, described."""

import numpy as np
import pytest

from medialib.lib import grainmatch, scenecuts

pytestmark = pytest.mark.pure


def _grain(strength, size=1.0, shape=(512, 512), seed=0):
    """Grain ``strength`` strong, each speck about ``size`` pixels wide."""
    noise = np.random.default_rng(seed).normal(size=shape)
    away = np.fft.fftfreq(shape[0])[:, None] ** 2 + np.fft.fftfreq(shape[1])[None, :] ** 2
    soft = np.fft.ifft2(np.fft.fft2(noise) * np.exp(-2 * (np.pi * (size - 1)) ** 2 * away)).real
    return soft * strength / soft.std()


def _frame(brightness, grain):
    chroma = np.full((256, 256), 512.0)
    return [brightness + grain, chroma, chroma]


def _measured(strength=8.0, size=1.0, kept=0.0, brightness=400.0):
    grain = _grain(strength, size)
    return grainmatch._sums(_frame(brightness, grain), _frame(brightness, kept * grain))


def _a_block(measured, what):
    return measured.light[0, what].sum() / measured.light[0, grainmatch._BLOCKS].sum()


def _drawn(taps, shape=(320, 320)):
    """What AV1's filter makes of noise."""
    grain = np.random.default_rng(3).normal(size=shape)
    for row in range(3, shape[0]):
        for col in range(3, shape[1] - 3):
            grain[row, col] += sum(tap / 128 * grain[row + down, col + right]
                                   for (down, right), tap in zip(grainmatch._FOLLOWED, taps,
                                                                 strict=True))
    return grain[32:, 32:-32]


@pytest.mark.parametrize("size", [1.0, 1.4, 1.8])
def test_the_filter_draws_grain_with_the_texture_of_what_was_lost(size):
    measured = _measured(size=size)
    taps, strong = grainmatch._filter(measured.alike[0])
    assert max(map(abs, taps)) <= 127
    fine = grainmatch._fine(_drawn(taps))[8:-8, 8:-8]
    assert fine.std() == pytest.approx(strong, rel=0.05)
    wanted = measured.alike[0] / measured.alike[0, 0, 0]
    for down, right in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0)):
        found = (fine[down:, right:] * fine[:fine.shape[0] - down,
                                            :fine.shape[1] - right]).mean() / fine.var()
        assert found == pytest.approx(wanted[down, right], abs=0.1)


def test_what_the_encode_kept_is_not_lost():
    whole, half = _measured(), _measured(kept=0.5)
    lost = grainmatch._LOST
    # The flattest blocks are the ones with the least grain, by chance.
    assert _a_block(half, lost) == pytest.approx(0.75 * _a_block(whole, lost), rel=0.15)


def test_a_slope_of_light_is_no_grain():
    slope = np.linspace(200, 600, 512)[None, :] * np.ones((512, 1))
    found = grainmatch._sums(_frame(slope, 0), _frame(slope, 0))
    assert _a_block(found, grainmatch._HAD) < 0.01


@pytest.mark.parametrize("strength", [2.0, 8.0, 30.0])
def test_the_grain_described_is_as_strong_as_what_was_lost(strength):
    measured = _measured(strength)
    grain = grainmatch._described(measured, measured, colour=False)
    assert grain.cb == grain.cr == ()
    at = 400 / 4
    drawn = 128 * np.interp(at, *zip(*grain.luma, strict=True)) / 2 ** grain.shift
    # A plain noise is drawn with next to no filter, so its strength is the drawn one.
    assert drawn == pytest.approx(grainmatch.STRENGTH * strength, rel=0.1)
    assert len(grain.luma) <= 14
    assert all(0 <= x <= 255 and 0 <= y <= 255 for x, y in grain.luma)


def test_no_grain_is_described_where_none_was_lost():
    clean = grainmatch._sums(_frame(400.0, np.zeros((512, 512))),
                             _frame(400.0, np.zeros((512, 512))))
    assert grainmatch._described(clean, clean, colour=True) is None


def test_a_scene_that_was_hardly_measured_gets_the_films_grain():
    film, nothing = _measured(8.0), grainmatch._none()
    assert grainmatch._described(nothing, film, False) == grainmatch._described(
        grainmatch._Sums(film.light * 1e-9, film.alike * 1e-9), film, False)


def test_a_scene_between_two_measured_ones_is_told_by_both():
    one, other = _measured(4.0), _measured(12.0)
    found = grainmatch._of_scenes([0, 100, 200], {10: one, 210: other})
    assert np.array_equal(found[0].light, one.light)
    assert np.allclose(found[1].light, one.light + other.light)
    assert np.array_equal(found[2].light, other.light)


def test_the_points_are_few_and_miss_little():
    curve = 40 + 30 * np.sin(np.arange(64) / 12)
    points = grainmatch._points(curve, 14)
    assert len(points) <= 14 and points[0][0] == 0 and points[-1][0] == 255
    at = np.arange(64) * 4 + 2
    assert np.abs(np.interp(at, *zip(*points, strict=True)) - curve).max() < 2


@pytest.mark.parametrize("keys, count", [([0], 48), ([0, 24], 48), ([0], 5),
                                         (list(range(0, 200000, 24)), 200000)])
def test_the_places_lie_in_the_film(keys, count):
    places = grainmatch._places(keys, count)
    assert places == sorted(set(places)) and 0 < len(places) <= 400
    assert places[0] >= 1 and places[-1] + grainmatch._FRAMES < count


@pytest.mark.parametrize("duration, lanes, expected", [
    # A minute of film leaves the standing share's one span on three threads
    # most of the machine idle: it reads as quarter-minute spans instead,
    # which is what the measurements on real 60 s 2160p films settled on.
    (60.0, 8, 15.0),
    (10.0, 8, 15.0),
    (60.0, 2, 15.0),
    # Below the line where the standing share alone fills the lanes, the
    # shrink still stops at the standing share.
    (470.0, 8, scenecuts.FILM_SPAN),
    (200.0, 8, 50.0),
    # At and beyond that line - measured at 600 s, where every finer span
    # came out level or slower - the standing share stands.
    (600.0, 8, scenecuts.FILM_SPAN),
    (7200.0, 8, scenecuts.FILM_SPAN),
    (3600.0, 32, scenecuts.FILM_SPAN),
])
def test_the_scene_span_fills_the_lanes_without_outlasting_it(duration, lanes,
                                                              expected):
    assert grainmatch._scene_span(duration, lanes) == expected


def test_the_reads_go_on_the_settled_decoder_and_fall_back_to_the_cpus(
        monkeypatch):
    """_read splices the flags a file settled on in ahead of its input, and
    reads again on the CPU's wherever that decoder comes up short - the
    ladder decides preference, never correctness."""
    seen = []

    def short_on_cards(argv, width, height, count):
        seen.append((list(argv), count))
        return [None] * (count if "-hwaccel" not in argv else count - 1)

    monkeypatch.setattr(grainmatch, "_decoded", short_on_cards)
    film = grainmatch._Film("s.mkv", "", "e.mkv", 64, 64, [0.0, 1.0],
                            accel="-hwaccel cuda")
    argv = ["-ss", "0.5", "-i", "e.mkv"]
    assert len(grainmatch._read(argv, film, 3)) == 3
    assert seen[0][0][:6] == ["-ss", "0.5", "-hwaccel", "cuda", "-i", "e.mkv"]
    assert len(seen) == 2 and "-hwaccel" not in seen[1][0]

    seen.clear()

    def whole_reads(argv, width, height, count):
        seen.append((list(argv), count))
        return [None] * count

    monkeypatch.setattr(grainmatch, "_decoded", whole_reads)
    whole = grainmatch._Film("s.mkv", "", "e.mkv", 64, 64, [0.0, 1.0],
                             accel="-hwaccel vaapi")
    assert len(grainmatch._read(argv, whole, 2)) == 2
    assert len(seen) == 1 and "-hwaccel" in seen[0][0]

    seen.clear()
    plain = grainmatch._Film("s.mkv", "", "e.mkv", 64, 64, [0.0, 1.0])
    assert len(grainmatch._read(argv, plain, 2)) == 2
    assert len(seen) == 1 and seen[0][0] == argv


def test_grain_that_differs_from_place_to_place_is_not_taken_for_its_weakest():
    """What an encode keeps of strong grain makes its blocks less flat, so its flattest
    ones are those with the least grain."""
    uneven = np.repeat(np.repeat(np.random.default_rng(5).uniform(6, 14, (16, 16)), 32, 0), 32, 1)
    grain = uneven * _grain(1.0)
    found = grainmatch._sums(_frame(400.0, grain), _frame(400.0, 0.4 * grain))
    assert _a_block(found, grainmatch._HAD) > 0.75 * (grainmatch._fine(grain) ** 2).mean()


def test_detail_that_an_encode_lost_is_no_grain():
    """Where the encode shows more than the source's grain, it is a picture."""
    draw = np.random.default_rng(6)
    detail = np.zeros((512, 512))
    detail[256:] = np.repeat(np.repeat(draw.normal(0, 12, (64, 128)), 4, 0), 4, 1)
    grain = _grain(2.0)
    found = grainmatch._sums(_frame(400.0, 1.5 * detail + grain), _frame(400.0, detail))
    assert _a_block(found, grainmatch._LOST) == pytest.approx(
        (grainmatch._fine(grain) ** 2).mean(), rel=0.2)


def test_merge_premeasured_maps_chunk_times_onto_whole_film_indices():
    """Chunk measurements keyed by source-timeline seconds map onto the
    re-joined film's frame indices and preserve whole-film grain sync."""
    times = [i * 0.04 for i in range(100)]
    flat = np.zeros((512, 512))
    sums_a = grainmatch._sums(_frame(400.0, _grain(1.5)), _frame(400.0, flat))
    sums_b = grainmatch._sums(_frame(400.0, _grain(2.0)), _frame(400.0, flat))
    chunk0 = grainmatch.ChunkMeasurement(
        scene_times=(0.0, 0.80),
        measured=((0.20, sums_a),),
    )
    chunk1 = grainmatch.ChunkMeasurement(
        scene_times=(2.00, 2.80),
        measured=((2.40, sums_b),),
    )
    starts, measured = grainmatch._merge_premeasured(
        (chunk0, chunk1), times, whole_film=False)
    assert starts == [0, 20, 50, 70]
    assert sorted(measured) == [5, 60]
    # -g film collapses all scenes to [0] while keeping every chunk's measures.
    film_starts, film_measured = grainmatch._merge_premeasured(
        (chunk0, chunk1), times, whole_film=True)
    assert film_starts == [0]
    assert sorted(film_measured) == [5, 60]


def test_measure_uses_source_offset_when_reading_chunk(monkeypatch):
    """Measuring a chunk whose PTS starts at 0 seeks into the source at
    source_offset + chunk_time while seeking into the chunk at chunk_time."""
    seeks = []

    def fake_read(argv, film, count, accel=None):
        seeks.append((argv[argv.index("-i") + 1], float(argv[argv.index("-ss") + 1])))
        return []

    monkeypatch.setattr(grainmatch, "_read", fake_read)
    film = grainmatch._Film(
        "source.mkv", "", "0002.mkv", 64, 64, [0.0, 0.04, 0.08, 0.12],
        source_offset=120.0)
    assert grainmatch._measure(film, 2) is None
    assert seeks[0][0] == "source.mkv"
    assert seeks[0][1] == pytest.approx(120.02, abs=1e-3)
    assert seeks[1][0] == "0002.mkv"
    assert seeks[1][1] == pytest.approx(0.06, abs=1e-3)


def test_split_hw_flags_shares_device_for_supported_backends():
    assert grainmatch._split_hw_flags("") == ([], [])
    assert grainmatch._split_hw_flags("-hwaccel cuda") == (
        ["-init_hw_device", "cuda=hw0"],
        ["-hwaccel", "cuda", "-hwaccel_device", "hw0"],
    )
    assert grainmatch._split_hw_flags(
        "-hwaccel vaapi -hwaccel_device /dev/dri/renderD128"
    ) == (
        ["-init_hw_device", "vaapi=hw0:/dev/dri/renderD128"],
        ["-hwaccel", "vaapi", "-hwaccel_device", "hw0"],
    )
    assert grainmatch._split_hw_flags("-hwaccel videotoolbox") == (
        [], ["-hwaccel", "videotoolbox"],
    )


def test_run_batch_retires_failed_hw_rung_and_falls_back_to_cpu(monkeypatch):
    from medialib.lib import decodepool

    seen = []

    def fake_decoded_batch(argv, width, height):
        seen.append(list(argv))
        return [None] * (2 if "-hwaccel" in argv else 4)

    monkeypatch.setattr(grainmatch, "_decoded_batch", fake_decoded_batch)
    pool = decodepool.as_pool("-hwaccel cuda")
    film = grainmatch._Film("s.mkv", "", "e.mkv", 64, 64, [0.0, 0.04], accel=pool)
    got = grainmatch._run_batch(
        lambda flags: (["-hwaccel", "cuda"] if flags else []) + ["-i", "s.mkv"],
        film, 4, pool)
    assert len(got) == 4
    assert len(seen) == 2 and "-hwaccel" in seen[0] and "-hwaccel" not in seen[1]
    assert pool.active_rungs() == ()


def test_decoded_batch_timeout_returns_empty_and_triggers_cpu_fallback(monkeypatch):
    import subprocess

    from medialib.lib import decodepool

    seen = []

    def fake_run(argv, **kwargs):
        seen.append((list(argv), kwargs.get("timeout")))
        if "-hwaccel" in argv:
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 300))
        # 2 frames of 2x2 yuv420p10le: luma=4, u=1, v=1 -> 6 uint16 = 12 bytes/frame
        return subprocess.CompletedProcess(argv, 0, b"\x00" * 24)

    monkeypatch.setattr(grainmatch.subprocess, "run", fake_run)
    pool = decodepool.as_pool("-hwaccel cuda")
    film = grainmatch._Film("s.mkv", "", "e.mkv", 2, 2, [0.0, 0.04], accel=pool)
    got = grainmatch._run_batch(
        lambda flags: (["-hwaccel", "cuda"] if flags else []) + ["-i", "s.mkv"],
        film, 2, pool)
    assert len(got) == 2
    assert len(seen) == 2
    assert seen[0][1] == grainmatch._BATCH_TIMEOUT
    assert "-hwaccel" in seen[0][0] and "-hwaccel" not in seen[1][0]
    assert pool.active_rungs() == ()


def test_measure_batch_uses_ffconcat_for_keyframes_and_falls_back(monkeypatch):
    times = [i * 0.04 for i in range(20)]
    film = grainmatch._Film("s.mkv", "", "e.mkv", 64, 64, times)
    events = []

    monkeypatch.setattr(
        grainmatch, "_read_encode_batch_ffconcat",
        lambda _f, b: events.append(("ffconcat", list(b))) or [[1, 2]] * len(b))
    monkeypatch.setattr(
        grainmatch, "_read_encode_batch_multi",
        lambda _f, b: events.append(("enc_multi", list(b))) or [[1, 2]] * len(b))
    monkeypatch.setattr(
        grainmatch, "_read_source_batch",
        lambda _f, b: events.append(("src_multi", list(b))) or [[1, 2, 3, 4]] * len(b))
    dummy_sums = grainmatch._none()
    monkeypatch.setattr(grainmatch, "_score_pair", lambda _s, _e: dummy_sums)

    # Keyframe-aligned batch -> ffconcat for encode, multi-input for source.
    res = grainmatch._measure_batch(film, [1, 5], frozenset({0, 4}))
    assert [p for p, _ in res] == [1, 5]
    assert events == [("ffconcat", [1, 5]), ("src_multi", [1, 5])]

    # Non-keyframe batch -> multi-input for encode, multi-input for source.
    events.clear()
    grainmatch._measure_batch(film, [1, 6], frozenset({0, 4}))
    assert events == [("enc_multi", [1, 6]), ("src_multi", [1, 6])]

    # Short source batch -> falls back to per-place _measure.
    events.clear()
    monkeypatch.setattr(grainmatch, "_read_source_batch", lambda _f, _b: None)
    monkeypatch.setattr(
        grainmatch, "_measure",
        lambda _f, first: events.append(("single", first)) or dummy_sums)
    res = grainmatch._measure_batch(film, [1, 5], frozenset({0, 4}))
    assert [p for p, _ in res] == [1, 5]
    assert events == [("ffconcat", [1, 5]), ("single", 1), ("single", 5)]


