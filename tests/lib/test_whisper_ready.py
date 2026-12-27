"""WhisperX's environment, built once and whole - medialib.lib.whisper.ready_whisperx.

pipx is stood in for by a script that behaves as ``pipx run`` does: a folder
that is there is taken for finished, whatever is in it.
"""

import subprocess
import sys
import threading

import pytest

from medialib import helpers
from medialib.lib import whisper

pytestmark = pytest.mark.fs

_PIPX = """#!/bin/sh
echo "$*" >> "{calls}"
case "$*" in *--no-cache*) rm -rf "{venv}" ;; esac
if [ ! -d "{venv}" ]; then
    mkdir "{venv}"
    sleep 0.3
    [ -e "{offline}" ] || : > "{venv}/whisperx"
fi
[ -e "{venv}/whisperx" ]
"""


@pytest.fixture
def pipx(tmp_path, monkeypatch):
    stub = tmp_path / "pipx"
    stub.write_text(_PIPX.format(calls=tmp_path / "calls",
                                 venv=tmp_path / "venv",
                                 offline=tmp_path / "offline"))
    stub.chmod(0o755)
    monkeypatch.setattr(whisper, "WHISPERX_COMMAND",
                        (str(stub), "run", "helper.py"))
    monkeypatch.setattr(whisper, "_WHISPERX_READY", False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


def _calls(pipx):
    return (pipx / "calls").read_text().splitlines()


def test_it_is_built_once_and_asked_about_once(pipx):
    assert whisper.ready_whisperx(print)
    assert whisper.ready_whisperx(print)
    assert _calls(pipx) == ["run helper.py --installed"]


def test_one_left_half_built_is_built_anew(pipx):
    (pipx / "venv").mkdir()
    assert whisper.ready_whisperx(print)
    assert _calls(pipx) == ["run helper.py --installed",
                            "run --no-cache helper.py --installed"]


def test_a_second_run_waits_for_the_build(pipx, monkeypatch):
    """Without the lock the second one finds the folder half built and tears
    down what the first is building."""
    answers = []
    # Each thread stands in for a worker process: neither knows of the other.
    monkeypatch.setattr(whisper, "_WHISPERX_READY", False)
    threads = [threading.Thread(
        target=lambda: answers.append(whisper.ready_whisperx(print)))
        for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == [True, True]
    assert not any("--no-cache" in call for call in _calls(pipx))


def test_a_build_that_fails_is_tried_again_later(pipx):
    (pipx / "offline").touch()
    assert not whisper.ready_whisperx(print)
    (pipx / "offline").unlink()
    assert whisper.ready_whisperx(print)


def test_a_long_build_is_announced(pipx, monkeypatch):
    monkeypatch.setattr(whisper, "_INSTALLING_SECONDS", 0.05)
    said = []
    assert whisper.ready_whisperx(said.append)
    assert said == ["pipx is installing WhisperX, a few GB, into its cache ..."]


def test_the_helper_says_when_whisperx_is_not_there():
    done = subprocess.run([sys.executable, "-I",
                           helpers.path_of("whisperx_transcribe.py"),
                           "--installed"])
    assert done.returncode == 1
