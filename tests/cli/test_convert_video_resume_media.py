"""convert-video stopped with its encodes saved, and started again, on real encoders."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

from medialib.cli import convert_video_probes as probes
from medialib.lib import encoderesume, pausecontrol, runcontext
from tests import grainfilm

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(shutil.which("ffmpeg") is None
                       or shutil.which("ffprobe") is None,
                       reason="tier D needs a real ffmpeg and ffprobe"),
]

# What a run is told of the state the keys are kept in.
STATE = ("PAUSE_DIR", "PAUSE_JOBS", "PAUSE_FLAG", "PAUSE_ACCUM", "SAVE_FLAG")

ENCODERS = {
    "svt": "-c:v libsvtav1 -crf 45 -preset 7 -svtav1-params tune=0:keyint=48",
    "x265": "-c:v libx265 -crf 30 -preset medium -x265-params log-level=error",
    "nvenc": "-c:v hevc_nvenc -preset p7 -cq 35",
}


# An ffmpeg that reads the film at a few times its speed for an encode, for there to be
# a moment to stop it at however fast the machine is.
SLOW = """#!/usr/bin/env bash
args=()
for one in "$@"; do
    [[ "$one" == "-i" && " $* " == *" -progress "* ]] && args+=(-readrate 3)
    args+=("$one")
done
exec %s "${args[@]}"
"""


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    folder = tmp_path_factory.mktemp("film")
    path = folder / "Some Film.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i",
                    grainfilm.build(folder / "plain.mkv"), "-f", "lavfi", "-t", "48",
                    "-i", "sine", "-c:v", "copy", "-c:a", "flac", str(path)],
                   check=True, stdin=subprocess.DEVNULL)
    return path


class Runs:
    """Runs of the command on one film, each stopped once some of it is encoded."""

    def __init__(self, root, film, encoder):
        self.root, self.pauses = root, 0
        # Few encoders, since each finishes some seconds of film when it is stopped.
        self.options = ["-e", "2"] if "nvenc" in encoder else ["-j", "8"]
        if "svtav1" in encoder:
            self.options += ["-g", "0"]
        (root / "in").mkdir()
        shutil.copy(film, root / "in")
        config = root / "config" / "medialib"
        config.mkdir(parents=True)
        (config / "video-profiles").write_text("quick|%s\n" % encoder)
        stub = root / "bin" / "ffmpeg"
        stub.parent.mkdir()
        stub.write_text(SLOW % shutil.which("ffmpeg"))
        stub.chmod(0o755)
        self.output = root / "out" / "Some Film.mkv"
        self.folder = encoderesume.folder_for(str(self.output))

    def start(self, *options, stop_after=None, monkeypatch=None):
        """One run, saved once it has encoded ``stop_after`` more seconds of the film:
        its exit status and what it said."""
        self.pauses += 1
        state = self.root / ("pause%d" % self.pauses)
        state.mkdir()
        for name in STATE:
            runcontext.forget(name)
        monkeypatch.setattr(pausecontrol, "_stty_save", lambda: "")
        pausecontrol.init(str(state))
        env = dict(os.environ, ramScratchBase=str(self.root), HOME=str(self.root),
                   XDG_CONFIG_HOME=str(self.root / "config"),
                   **{name: pausecontrol._env(name) for name in STATE})
        if stop_after is not None:
            env["PATH"] = "%s:%s" % (self.root / "bin", env["PATH"])
        with open(state / "said", "w") as said:
            run = subprocess.Popen(
                [sys.executable, "-m", "medialib.cli.convert_video_run", "-p", "quick",
                 *self.options, *options,
                 str(self.root / "in"), str(self.root / "out")],
                env=env, stdout=said, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__)))))
        try:
            while stop_after is not None and run.poll() is None:
                if self._encoded() >= stop_after:
                    pausecontrol.save_jobs(int(time.time()))
                    break
                time.sleep(0.02)
            status = run.wait(180)
        finally:
            run.kill()
        return status, (state / "said").read_text()

    def _encoded(self) -> float:
        most = 0.0
        for path in self.root.rglob("prog.*"):
            times = [line for line in path.read_text().splitlines()
                     if line.startswith("out_time_us=") and line[12:].isdigit()]
            most += int(times[-1][12:]) / 1e6 if times else 0.0
        return most


def _frames(path):
    text = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pts_time", "-of", "csv=p=0", str(path)], check=True,
        capture_output=True, text=True).stdout
    return [float(line.strip(",")) for line in text.split()]


def _worst_picture(film, output) -> float:
    """The PSNR of the frame that looks least like the source's of the same number."""
    text = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(film), "-i", str(output), "-lavfi",
         "[0:v]setpts=N,scale=160:90,format=yuv420p[a];[1:v]setpts=N,scale=160:90,"
         "format=yuv420p[b];[a][b]psnr=stats_file=-", "-f", "null", "-"], check=True,
        capture_output=True, text=True).stdout
    return min(float(line.split("psnr_y:")[1].split()[0])
               for line in text.splitlines() if "psnr_y:" in line)


@pytest.fixture
def runs(request, film, tmp_path):
    encoder = ENCODERS[getattr(request, "param", "svt")]
    if not probes.ffmpeg_takes_profile("ffmpeg", encoder)[0]:
        pytest.skip("this ffmpeg or machine has no such encoder")
    yield Runs(tmp_path, film, encoder)
    for name in STATE:
        runcontext.forget(name)


@pytest.mark.parametrize("runs", ENCODERS, indirect=True)
def test_a_film_stopped_three_times_has_every_frame(runs, film, monkeypatch):
    for _ in range(3):
        status, said = runs.start(stop_after=4, monkeypatch=monkeypatch)
        assert status == 130 and "Saved Some Film.mkv" in said, said
        assert not runs.output.exists() and os.path.isdir(runs.folder)
    status, said = runs.start(monkeypatch=monkeypatch)
    assert status == 0, said
    assert _frames(runs.output) == pytest.approx(_frames(film), abs=0.002)
    assert _worst_picture(film, runs.output) > 25
    assert not os.path.exists(runs.folder)


def test_the_runs_of_its_scenes_go_on_too(runs, film, monkeypatch):
    status, said = runs.start("-S", "grain", stop_after=10, monkeypatch=monkeypatch)
    assert status == 130 and "Saved" in said, said
    status, said = runs.start("-S", "grain", monkeypatch=monkeypatch)
    assert status == 0 and "Resuming Some Film.mkv" in said, said
    assert _frames(runs.output) == pytest.approx(_frames(film), abs=0.002)


def test_another_option_or_source_passes_it_over(runs, monkeypatch):
    assert runs.start(stop_after=8, monkeypatch=monkeypatch)[0] == 130
    kept = sorted(os.listdir(runs.folder))

    status, said = runs.start("-Q", "50", monkeypatch=monkeypatch)
    assert status == 0 and "another -Q" in said and not runs.output.exists()

    os.utime(runs.root / "in" / "Some Film.mkv", (1, 1))
    status, said = runs.start(monkeypatch=monkeypatch)
    assert status == 0 and "the source has changed" in said
    assert not runs.output.exists() and sorted(os.listdir(runs.folder)) == kept

    status, said = runs.start("-R", "output", monkeypatch=monkeypatch)
    assert status == 0 and "Resuming" not in said, said
    assert runs.output.exists() and not os.path.exists(runs.folder)
