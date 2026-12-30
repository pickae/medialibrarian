"""Tests for medialib.lib.decodepool: multi-rung hardware decode slot allocation."""

import pytest

from medialib.lib import decodepool

pytestmark = pytest.mark.pure

NVDEC = "-hwaccel cuda"
VAAPI = "-hwaccel vaapi -hwaccel_device /dev/dri/renderD128"


def test_rungs_for_deduplicates_and_drops_empty():
    assert decodepool.rungs_for(NVDEC, VAAPI) == (NVDEC, VAAPI)
    assert decodepool.rungs_for(VAAPI, VAAPI) == (VAAPI,)
    assert decodepool.rungs_for("", VAAPI, "") == (VAAPI,)
    assert decodepool.rungs_for("", "") == ()


def test_priority_fill_then_spill_to_secondary_and_round_robin():
    pool = decodepool.as_pool((NVDEC, VAAPI), slots=2)
    assert pool.capacity == 4
    with pool.slot() as s1, pool.slot() as s2, pool.slot() as s3, pool.slot() as s4:
        # First two fill NVDEC, next two spill onto Intel VAAPI.
        assert (s1, s2, s3, s4) == (NVDEC, NVDEC, VAAPI, VAAPI)
        # Overflow round-robins across both active hardware rungs.
        with pool.slot() as s5, pool.slot() as s6:
            assert (s5, s6) == (NVDEC, VAAPI)


def test_disable_retires_unsupported_rung_for_subsequent_reads():
    pool = decodepool.as_pool((NVDEC, VAAPI), slots=1)
    with pool.slot() as s1, pool.slot() as s2:
        assert (s1, s2) == (NVDEC, VAAPI)
        pool.disable(VAAPI)
    assert pool.active_rungs() == (NVDEC,)
    with pool.slot() as s3, pool.slot() as s4:
        assert (s3, s4) == (NVDEC, NVDEC)


def test_empty_pool_yields_cpu_software_flags():
    pool = decodepool.as_pool("")
    assert pool.capacity == 0
    with pool.slot() as flags:
        assert flags == ""
