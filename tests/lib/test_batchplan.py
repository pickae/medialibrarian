"""Tests for the shared upfront batch-regularity and chunking estimator."""

from medialib.lib import batchplan


def test_lpt_schedule_detects_tail_dominated_vs_balanced_batches():
    # 100 identical clips across 3 workers: well-balanced, not dominated by longest.
    balanced = batchplan.lpt_schedule([100.0] * 100, 3)
    assert not balanced.ends_on_longest
    assert balanced.tail_fraction < 0.05

    # One huge movie + several short clips: longest pins one worker past the rest.
    skewed = batchplan.lpt_schedule([1000.0, 50.0, 50.0, 50.0, 50.0, 50.0], 3)
    assert skewed.ends_on_longest
    assert skewed.longest_end > skewed.rest_end


def test_is_regular_batch_distinguishes_uniform_clips_from_mixed_queues():
    # 100 identical short clips on 3 engines -> regular batch (no chunking).
    assert batchplan.is_regular_batch([50_000_000] * 100, 3)
    # 10 nearly identical clips on 3 engines -> regular batch.
    assert batchplan.is_regular_batch([45, 50, 52, 48, 51, 49, 47, 53, 50, 46], 3)
    # Too few files to fill 2x workers -> not a regular batch.
    assert not batchplan.is_regular_batch([50, 50, 50], 3)
    # Mixed queue with one long movie -> not a regular batch.
    assert not batchplan.is_regular_batch([500, 40, 45, 35, 50, 42, 38, 44], 3)
    # Single worker -> never parallelizes whole files.
    assert not batchplan.is_regular_batch([50] * 20, 1)


def test_should_parallelize_whole_files_respects_duration_ceiling():
    uniform = [50_000_000] * 30
    assert batchplan.should_parallelize_whole_files(
        uniform, 3, 180.0, max_duration=batchplan.NVENC_WHOLE_BATCH_MAX_SECONDS)
    # Long uniform movies (>= 20 min) still chunk so per-chunk grain overlaps.
    assert not batchplan.should_parallelize_whole_files(
        uniform, 3, 1500.0, max_duration=batchplan.NVENC_WHOLE_BATCH_MAX_SECONDS)
    # SVT-AV1 only skips chunking for very short clips (< 5 min).
    assert batchplan.should_parallelize_whole_files(
        uniform, 4, 120.0, max_duration=batchplan.SVT_WHOLE_BATCH_MAX_SECONDS)
    assert not batchplan.should_parallelize_whole_files(
        uniform, 4, 420.0, max_duration=batchplan.SVT_WHOLE_BATCH_MAX_SECONDS)


def test_video_chunk_count_tiers():
    assert batchplan.video_chunk_count(1, 3600.0) == 1
    assert batchplan.video_chunk_count(3, 600.0, whole_batch=True) == 1
    # Under 20 min -> 1 chunk per engine.
    assert batchplan.video_chunk_count(3, 600.0) == 3
    assert batchplan.video_chunk_count(2, 900.0) == 2
    # 20+ min -> subdivided up to 3x engines.
    assert batchplan.video_chunk_count(3, 1200.0) == 6
    assert batchplan.video_chunk_count(3, 1800.0) == 9
    assert batchplan.video_chunk_count(3, 7200.0) == 9
