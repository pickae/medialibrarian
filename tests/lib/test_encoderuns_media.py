"""Tier D for medialib.lib.encoderuns: a generated film whose grain changes, read
and measured by a real ffmpeg."""

import concurrent.futures
import shutil

import pytest

from medialib.lib import encoderuns, scenecuts
from tests import grainfilm
from tests.grainfilm import SCENES, SECONDS, SIZE

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(shutil.which("ffmpeg") is None,
                       reason="tier D needs a real ffmpeg"),
]


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    return grainfilm.build(tmp_path_factory.mktemp("runs") / "film.mkv")


def test_two_amounts_of_grain_are_two_runs(film):
    first, second = encoderuns.runs(film, len(SCENES) * SECONDS, SIZE, 1)
    assert second.start == pytest.approx(2 * SECONDS, abs=0.05)
    assert first.end == second.start and second.final and not first.final
    assert second.grain - first.grain >= 10
    assert len(first.scenes) == len(second.scenes) == 2


def _frames(film, span, lanes):
    with concurrent.futures.ThreadPoolExecutor(lanes) as pool:
        return [frame for one in scenecuts.film_frames(
            film, len(SCENES) * SECONDS, pool, lanes, span=span) for frame in one]


def test_spans_side_by_side_read_what_one_pass_reads(film):
    whole = _frames(film, 1000.0, 1)
    # Spans that end inside a scene, on a scene change and next to one.
    for span in (5.0, 12.012, 11.97):
        parts = _frames(film, span, 4)
        assert len(parts) == len(whole)
        assert [frame.time for frame in parts] == pytest.approx(
            [frame.time for frame in whole], abs=0.0015)
        cuts = [at for at, (_frame, cut) in enumerate(scenecuts.changes(whole))
                if cut]
        assert len(cuts) == len(SCENES) - 1
        assert [at for at, (_frame, cut) in enumerate(scenecuts.changes(parts))
                if cut] == cuts
