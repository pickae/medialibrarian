"""convert-video -D: which files are deinterlaced, in which field order, and what
comes out of a real one."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_run as run_module
from medialib.cli import convert_video_source as videosource
from medialib.cli import convert_video_startup as startup
from medialib.lib import videograin

BWDIF = "bwdif=mode=send_frame:parity=%s:deint=all"


@pytest.mark.pure
class TestTheFieldOrder:
    @pytest.mark.parametrize("counts, wanted, order", [
        ((400, 10, 90), "auto", "tff"), ((10, 400, 90), "auto", "bff"),
        ((400, 10, 90), "bff", "bff"),
        # Film spread over 30 frames a second, and film as it is.
        ((200, 0, 300), "auto", ""), ((200, 0, 300), "tff", ""),
        ((0, 0, 500), "tff", ""),
        # What could not be measured is done only where the order is named.
        (None, "auto", ""), ((0, 0, 0), "auto", ""), (None, "bff", "bff")])
    def test_by_what_was_measured(self, counts, wanted, order):
        assert videosource.field_order_of(counts, wanted) == order

    def test_a_word_that_is_none(self):
        settings = rules.Settings(video_profile="av1BluRay", deinterlace_wanted="yes")
        assert "auto, tff or bff" in startup._validate(
            settings, rules.profile_args(rules.video_profiles(), "av1BluRay"), "", "")


@pytest.mark.pure
class TestTheFilters:
    def test_before_the_crop(self):
        """A crop by an odd line would turn the fields around."""
        assert rules.video_filter_args(1920, 1080, "720p", "1920:800:0:141",
                                       deinterlace="tff") == (
            " -vf %s,crop=1920:800:0:141,scale=1280:534" % (BWDIF % "tff"))
        assert rules.video_filter_args(1920, 1080, "", deinterlace="") == ""

    def test_the_grain_is_measured_of_whole_frames(self):
        assert "[0:v:0]%s,format=" % (BWDIF % "bff") in videograin._filter_graph(
            8, 8, rules.deinterlace_filter("bff"))
        assert "[0:v:0]format=" in videograin._filter_graph(8, 8)


@pytest.mark.pure
class TestWhatIsSaid:
    def _settled(self, monkeypatch, counts, wanted="auto"):
        told = []
        monkeypatch.setattr(run_module, "log", told.append)
        monkeypatch.setattr(videosource, "interlace_counts", lambda *_a: counts)
        settings = rules.Settings(deinterlace_wanted=wanted, chunk_root="chunks")
        plan = run_module.Plan("show.mkv", settings)
        run_module.Run(settings)._settle_deinterlacing(plan)
        return settings.deinterlace, " ".join(told)

    @pytest.mark.parametrize("counts, order, words", [
        ((400, 0, 100), "tff", "Deinterlacing, top field first: show.mkv"),
        ((200, 0, 300), "", "more likely telecined film"),
        (None, "", "could not be measured"), ((0, 0, 500), "", "")])
    def test_of_each_kind(self, monkeypatch, counts, order, words):
        found, said = self._settled(monkeypatch, counts)
        assert found == order and words in said and bool(words) == bool(said)


def _has_svt() -> bool:
    return bool(shutil.which("ffmpeg")) and b"libsvtav1" in subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True).stdout


@pytest.mark.media
@pytest.mark.skipif(not _has_svt(), reason="needs ffmpeg with libsvtav1")
class TestARealFile:
    """A ball that moves at 50 pictures a second, woven into 25 frames."""

    SOURCE = ["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=50:duration=6,"
              # Without the lines of one row that look like a comb.
              "gblur=sigma=1.5"]

    @pytest.fixture(scope="class")
    def folder(self, tmp_path_factory):
        base = tmp_path_factory.mktemp("fields")
        (base / "in").mkdir()

        def made(path, filters, *options):
            subprocess.run(["ffmpeg", "-v", "error", "-y", *self.SOURCE, "-vf", filters,
                            "-c:v", "libx264", "-qp", "0", *options, str(path)],
                           check=True, stdin=subprocess.DEVNULL)
        made(base / "in" / "woven.mkv", "tinterlace=interleave_top",
             "-flags", "+ildct+ilme", "-x264opts", "tff=1")
        made(base / "in" / "film.mkv", "select=not(mod(n\\,2)),setpts=N/25/TB", "-r", "25")
        return base

    def _converted(self, folder, *options):
        out = folder / ("out" + "".join(options))
        done = subprocess.run(
            [sys.executable, "-m", "medialib.cli.convert_video_run", "-p", "av1Fast",
             "-Q", "12", "-g", "off", *options, str(folder / "in"), str(out)],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(rules.__file__))))
        assert done.returncode == 0, done.stderr
        return out, done.stderr

    def _likeness(self, folder, path):
        """PSNR to the first of every two pictures."""
        said = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", str(path), "-i",
             str(folder / "in" / "film.mkv"), "-lavfi",
             "[0:v]settb=1/1000,setpts=N,format=yuv420p[a];"
             "[1:v]settb=1/1000,setpts=N,format=yuv420p[b];[a][b]psnr",
             "-f", "null", "-"], capture_output=True, text=True).stderr
        frames = re.findall(r"frame=\s*(\d+)", said)[-1]
        found = re.search(r"average:([\d.]+)", said)
        assert found
        return int(frames), float(found[1])

    def test_whole_frames_and_as_many(self, folder):
        combed, _said = self._converted(folder)
        whole, said = self._converted(folder, "-D", "auto", "-j", "32")
        assert "Deinterlacing, top field first: woven.mkv" in said
        assert "field first: film.mkv" not in said and "Chunking" in said
        before = self._likeness(folder, combed / "woven.mkv")
        after = self._likeness(folder, whole / "woven.mkv")
        assert before[0] == after[0] == 150
        assert after[1] > before[1] + 3
