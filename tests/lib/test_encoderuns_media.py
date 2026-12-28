"""Tier D for medialib.lib.encoderuns: a generated film whose grain changes, read
and measured by a real ffmpeg."""

import concurrent.futures
import shutil
import subprocess

import pytest

from medialib.lib import encoderuns, scenecuts

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(shutil.which("ffmpeg") is None,
                       reason="tier D needs a real ffmpeg"),
]

SIZE = (640, 360)
# Two scenes with little noise and two with much, 12 seconds each.
SCENES = (("testsrc2", "0x505050", 3), ("smptehdbars", "0xa0a0a0", 3),
          ("testsrc2", "0x505050", 20), ("smptehdbars", "0xa0a0a0", 20))
SECONDS = 12


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path = tmp_path_factory.mktemp("runs") / "film.mkv"
    argv = ["ffmpeg", "-hide_banner", "-v", "error", "-y"]
    for picture, _grey, _noise in SCENES:
        argv += ["-f", "lavfi", "-i", "%s=s=%dx%d:r=24000/1001:d=%d"
                 % (picture, *SIZE, SECONDS)]
    # A flat area over most of it, or the pattern itself is what is measured.
    chain = "".join(
        "[%d]drawbox=y=80:h=240:c=%s:t=fill,noise=alls=%d:allf=t[v%d];"
        % (at, grey, noise, at) for at, (_picture, grey, noise) in enumerate(SCENES))
    subprocess.run(
        [*argv, "-filter_complex", chain + "".join(
            "[v%d]" % at for at in range(len(SCENES)))
         + "concat=n=%d,format=yuv420p" % len(SCENES),
         "-c:v", "libx264", "-preset", "ultrafast", "-qp", "8", str(path)],
        check=True, capture_output=True, stdin=subprocess.DEVNULL)
    return str(path)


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
