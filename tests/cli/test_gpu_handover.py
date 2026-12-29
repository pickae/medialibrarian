"""The GPU between a language model and whisper, over a whole run: a command as
a process, with its workers, and a model server that holds most of the card.

What is pinned is the outcome, whatever state the server is in when the run
starts - not running, up and empty, holding its model, or answering somebody
else: every transcript is the large model's on the GPU, no whisper run ever
finds the model on the card, and a model the run put there is gone when the run
is.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import pytest

from tests import modelstandin

pytestmark = pytest.mark.stubbed


@pytest.fixture
def machine(sandbox, tmp_path):
    """A run of transcribe-audio that tells its speakers apart and has the
    model name them: whisper, then the model, file after file."""
    sandbox.card = tmp_path / "card"
    sandbox.card.write_text("")
    whispers = tmp_path / "whisper.calls"
    whispers.write_text("")
    sandbox.with_tool("ffmpeg", 'out="${!#}"; [[ "$out" == "-" ]] || : > "$out"')
    modelstandin.card_tools(sandbox, sandbox.card, whispers)
    source = tmp_path / "in"
    source.mkdir()
    for name in ("one.mp3", "two.mp3", "three.mp3"):
        (source / name).touch()

    def run(url, serve=""):
        env = {name: value for name, value in os.environ.items()
               if name not in ("ABORT_FLAG", "ABORT_FLAG_OWNER")}
        env |= {"llmUrl": url + "/v1", "llmModel": modelstandin.MODEL,
                "llmTraits": "local,tools", "llmServe": serve,
                "huggingFaceToken": "hf_x"}
        done = sandbox.run("transcribe-audio", "-d", "-A", source,
                           tmp_path / "out", env=env, timeout=120)
        said = done.stdout + done.stderr
        assert done.returncode == 0, said
        assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
            "one.txt", "three.txt", "two.txt"]
        runs = whispers.read_text().splitlines()
        # The trial of the model, and the files in groups after it.
        assert len(runs) >= 3 and set(runs) == {"cuda large-v3"}, said
        return said
    return run


@pytest.fixture
def switcher(machine, sandbox):
    made = []

    def make(holds=None):
        made.append(modelstandin.Switcher(holds, sandbox.card).start())
        return made[-1]
    yield make
    for one in made:
        one.close()


@pytest.mark.parametrize("holds", [None, modelstandin.MODEL])
def test_a_server_that_is_up(machine, switcher, holds):
    server = switcher(holds)
    machine(server.url)
    assert server.loads >= 1
    assert server.current is None


def test_a_server_somebody_else_is_using(machine, switcher):
    server = switcher(modelstandin.MODEL)
    server.busy = 2
    said = machine(server.url)
    assert "Waiting for another program's requests" in said
    assert server.current is None


def test_another_command_is_using_the_model(machine, switcher):
    server = switcher()
    env = {name: value for name, value in os.environ.items()
           if name not in ("ABORT_FLAG", "ABORT_FLAG_OWNER")}
    ask = ("urllib.request.urlopen(sys.argv[1] + '/v1/chat/completions', "
           "b'{\"model\": \"%s\"}').read()" % modelstandin.MODEL)
    other = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time, urllib.request\n"
         "from medialib.lib import gpu, modelserver\n"
         "modelserver.note_asked(sys.argv[1]); " + ask + "\n"
         "print('asked', flush=True)\n"
         # In use until the run has come for the card, and seen that it is.
         "until = time.monotonic() + 60\n"
         "while not gpu.records(modelserver._WANTING) "
         "and time.monotonic() < until:\n"
         "    time.sleep(0.1)\n"
         "time.sleep(4)\n"
         # Whoever took the model away would have it load again here.
         + ask, server.url], env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline() == "asked\n"
        said = machine(server.url)
        assert "to end before whisper takes the GPU" in said
        assert other.wait(timeout=10) == 0
    finally:
        with other:
            other.kill()
    # Once for that command, which let it go as it ended, and once or more
    # for the run's own requests after whisper.
    assert server.loads == server.unloads
    assert server.current is None


def test_a_server_the_run_starts(machine, sandbox):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    machine("http://127.0.0.1:%d" % port, serve="%s %s %d %s" % (
        sys.executable, modelstandin.__file__, port, sandbox.card))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)):
                return
        time.sleep(0.1)
    pytest.fail("the run left the server it started running")
