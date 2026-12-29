"""Tests for medialib.lib.modelserver - a model server started when needed.

A small HTTP server written by the test stands in for a model server: started
by the command a case gives, it answers ``/v1/models`` and nothing else - as
vLLM, it cannot say what it holds. ``nvidia-smi`` is a
stub saying how much of the GPU is free. What is pinned: a server found
running is used and left; one not running is started only with room for it,
used once it answers, and stopped once idle or at the end; with no room, it
is not to be had.
"""

import functools
import os
import socket
import subprocess
import sys
import threading
import time
import types

import pytest

from medialib.lib import gpu as turns
from medialib.lib import modelserver
from tests.modelstandin import Switcher

pytestmark = pytest.mark.stubbed

# The stand-in model server: answers /v1/models on the port it is given, after
# the delay it is given; "never" stays silent instead.
_SERVE = r"""
import http.server, json, sys, time
port, delay = int(sys.argv[1]), sys.argv[2]
if delay == "never":
    time.sleep(3600)
time.sleep(float(delay))
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path != "/v1/models":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        payload = json.dumps({"data": [{"id": "vision-35b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


# The stand-ins listen in a block of ports that is this process's alone, below
# the kernel's ephemeral range: a port taken from bind(0) and let go is free
# for another process to draw too until the stand-in binds it, and then one
# process's test stops the server another's is using. The block is held by a
# socket bound to its first port for as long as the process lives, so a second
# run of the suite on the machine takes other blocks. The xdist worker's number
# is only where the search starts.
_FIRST_PORT, _BLOCK, _BLOCKS = 10000, 200, 110
_WORKER = int(os.environ.get("PYTEST_XDIST_WORKER", "gw0").lstrip("gw") or 0)


@functools.cache
def _ports() -> tuple:
    """The socket that holds this process's block, and the block's ports."""
    for step in range(_BLOCKS):
        first = _FIRST_PORT + _BLOCK * ((_WORKER + step) % _BLOCKS)
        guard = socket.socket()
        try:
            guard.bind(("127.0.0.1", first))
        except OSError:
            guard.close()
            continue
        return guard, iter(range(first + 1, first + _BLOCK))
    raise RuntimeError("every block of ports is taken")


def _port() -> int:
    for port in _ports()[1]:
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("this process has used up its ports")


@pytest.fixture()
def gpu(tmp_path, monkeypatch):
    """A PATH with an nvidia-smi that says ``free[0]`` MiB are free."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    free = [30000]
    smi = bin_dir / "nvidia-smi"

    def say(mib):
        free[0] = mib
        smi.write_text("#!/bin/sh\necho %d\n" % mib)
        os.chmod(str(smi), 0o755)
    say(30000)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep
                       + os.environ.get("PATH", ""))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(modelserver, "_POLL", 0.1)
    return say


@pytest.fixture()
def serve(tmp_path):
    script = tmp_path / "serve.py"
    script.write_text(_SERVE)

    def command(port, delay="0"):
        return "%s -I %s %d %s" % (sys.executable, script, port, delay)
    return command


def _server(url, command="", need=20000, idle=300.0):
    return modelserver.Server(url, command, need, idle)


class TestAServerFoundRunning:
    def test_is_used_and_left_running(self, gpu, serve):
        port = _port()
        running = subprocess.Popen(serve(port).split())
        try:
            url = "http://127.0.0.1:%d/v1" % port
            for _ in range(50):
                if modelserver.answering(url):
                    break
                time.sleep(0.1)
            server = _server(url, command="false")
            assert server.acquire(print)
            server.release()
            server.stop()
            assert not server.started_here
            assert running.poll() is None
        finally:
            running.kill()
            running.wait()


class TestAServerNotRunning:
    def test_is_started_with_room_on_the_gpu_and_used(self, gpu, serve):
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port, "0.3"))
        lines = []
        try:
            assert server.acquire(lines.append)
            assert server.started_here
            assert modelserver.served_model(server.url) == ["vision-35b"]
            assert lines[0].startswith("  Starting the model server for ")
        finally:
            server.stop()
        assert not modelserver.answering(server.url)

    def test_is_stopped_once_idle(self, gpu, serve):
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port),
                         idle=0.2)
        assert server.acquire(print)
        server.release()
        for _ in range(100):
            if not modelserver.answering(server.url):
                break
            time.sleep(0.1)
        assert not modelserver.answering(server.url)
        assert not server.started_here

    def test_is_not_stopped_while_in_use(self, gpu, serve):
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port),
                         idle=0.2)
        try:
            assert server.acquire(print)
            assert server.acquire(print)
            server.release()
            time.sleep(0.6)
            assert modelserver.answering(server.url)
        finally:
            server.stop()

    def test_with_the_gpu_taken_it_is_not_started(self, gpu, serve):
        gpu(3500)
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port))
        assert not server.acquire(print)
        assert not server.started_here

    def test_without_a_command_it_is_not_to_be_had(self, gpu):
        assert not _server("http://127.0.0.1:%d" % _port()).acquire(print)

    def test_one_that_never_answers_is_given_up_and_stopped(
            self, gpu, serve, monkeypatch):
        monkeypatch.setenv("llmServerStartSeconds", "0.5")
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port, "never"))
        lines = []
        assert not server.acquire(lines.append)
        assert not server.started_here
        assert lines[-1].startswith("  WARNING: the model server for ")

    def test_two_started_at_once_both_use_the_one_that_came_up(
            self, gpu, serve):
        # Two that ask at the same moment: one starts the server, and the other
        # waits for it. Two servers that listen on one address at the same
        # instant can both be refused it.
        port = _port()
        url = "http://127.0.0.1:%d" % port
        first, second = (_server(url, serve(port, "0.3")) for _ in range(2))
        got: dict = {}
        lines: list = []
        threads = [threading.Thread(target=lambda s=s: got.__setitem__(
            s, s.acquire(lines.append))) for s in (first, second)]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert got == {first: True, second: True}, lines
            assert first.started_here != second.started_here
            assert len([line for line in lines if line.startswith(
                "  Starting the model server for ")]) == 1
        finally:
            first.stop()
            second.stop()
        assert not modelserver.answering(url)

    def test_one_whose_start_by_another_fails_is_started_here(
            self, gpu, serve, tmp_path):
        # The other's start ends without a server, once this one waits for it:
        # this one then makes its own.
        url = "http://127.0.0.1:%d" % (port := _port())
        waited_for = tmp_path / "waited-for"
        other = _server(url, "sh -c 'until [ -e \"%s\" ]; do sleep 0.05; done'"
                        % waited_for)
        waiting = _server(url, serve(port))
        lines: list = []

        def log(line):
            lines.append(line)
            waited_for.touch()
        starting = threading.Thread(target=other.acquire, args=(print,))
        try:
            starting.start()
            while not other.started_here:
                time.sleep(0.01)
            assert waiting.acquire(log)
            assert waiting.started_here
            assert "is being started by another process" in lines[0]
        finally:
            waited_for.touch()
            starting.join()
            other.stop()
            waiting.stop()

    def test_one_that_ends_with_nothing_at_its_address_is_given_up_at_once(
            self, gpu, monkeypatch):
        monkeypatch.setenv("llmServerStartSeconds", "30")
        server = _server("http://127.0.0.1:%d" % _port(), "false")
        began = time.monotonic()
        assert not server.acquire(print)
        assert time.monotonic() - began < 5

    def test_the_run_s_end_stops_what_it_started(self, gpu, serve):
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port))
        assert server.acquire(print)
        modelserver.stop_all()
        assert not modelserver.answering(server.url)


class TestARunHoldingItsServers:
    """A run that fans out to workers holds its servers in its own process:
    a worker neither starts nor stops one, and the run's end stops only what
    it started."""

    @pytest.fixture(autouse=True)
    def fresh_run(self):
        from medialib.lib import runcontext
        runcontext.forget(modelserver.OWNER_VARIABLE)
        yield
        runcontext.forget(modelserver.OWNER_VARIABLE)

    def test_a_server_not_running_is_started_held_and_stopped_at_the_end(
            self, gpu, serve):
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port), idle=0.1)
        with modelserver.held_for_run([server], print) as held:
            assert held == [server]
            time.sleep(0.4)
            assert modelserver.answering(server.url)
        assert not modelserver.answering(server.url)
        assert not server.started_here

    def test_a_server_found_running_is_left_running(self, gpu, serve):
        port = _port()
        running = subprocess.Popen(serve(port).split())
        try:
            url = "http://127.0.0.1:%d/v1" % port
            for _ in range(50):
                if modelserver.answering(url):
                    break
                time.sleep(0.1)
            with modelserver.held_for_run([_server(url, "false")], print):
                pass
            assert running.poll() is None
            assert modelserver.answering(url)
        finally:
            running.kill()
            running.wait()

    def test_a_worker_neither_starts_nor_stops_a_server(
            self, gpu, serve, monkeypatch):
        from medialib.lib import runcontext
        parent = subprocess_sleeper()
        try:
            runcontext.settle(modelserver.OWNER_VARIABLE, str(parent.pid))
            monkeypatch.setenv("llmServerStartSeconds", "0.5")
            port = _port()
            worker = _server("http://127.0.0.1:%d" % port, serve(port))
            assert not worker.acquire(print)
            assert not worker.started_here
        finally:
            parent.kill()
            parent.wait()

    def test_a_worker_waits_for_the_run_to_bring_its_server_back(
            self, gpu, serve):
        from medialib.lib import runcontext
        port = _port()
        url = "http://127.0.0.1:%d" % port
        parent = subprocess_sleeper()
        coming = subprocess.Popen(serve(port, "0.5").split())
        try:
            runcontext.settle(modelserver.OWNER_VARIABLE, str(parent.pid))
            worker = _server(url, "false")
            assert worker.acquire(print)
            worker.release()
            assert not worker.started_here
        finally:
            for process in (parent, coming):
                process.kill()
                process.wait()
        assert not modelserver.answering(url)

    def test_a_worker_gives_up_waiting_at_its_deadline(self, gpu):
        from medialib.lib import runcontext
        parent = subprocess_sleeper()
        try:
            runcontext.settle(modelserver.OWNER_VARIABLE, str(parent.pid))
            started = time.monotonic()
            assert not _server("http://127.0.0.1:%d" % _port()).acquire(
                print, until=started + 0.3)
            assert time.monotonic() - started < 5
        finally:
            parent.kill()
            parent.wait()

    def test_a_server_that_went_down_is_started_again(self, gpu, serve):
        import signal
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port))
        lines: list = []
        with modelserver.held_for_run([server], lines.append, watch=0.1):
            assert server._process is not None
            os.killpg(server._process.pid, signal.SIGKILL)
            server._process.wait()
            for _ in range(100):
                time.sleep(0.1)
                if server._process is not None \
                        and server._process.poll() is None \
                        and modelserver.answering(server.url):
                    break
            assert modelserver.answering(server.url)
        assert any("restarting" in line for line in lines)
        assert not modelserver.answering(server.url)

    def test_inside_a_run_that_holds_them_nothing_more_is_held(self, gpu, serve):
        from medialib.lib import runcontext
        parent = subprocess_sleeper()
        try:
            runcontext.settle(modelserver.OWNER_VARIABLE, str(parent.pid))
            port = _port()
            server = _server("http://127.0.0.1:%d" % port, serve(port))
            with modelserver.held_for_run([server], print) as held:
                assert held == []
                assert not server.started_here
            assert runcontext.get(modelserver.OWNER_VARIABLE) == str(parent.pid)
        finally:
            parent.kill()
            parent.wait()


def subprocess_sleeper():
    """A live process standing in for the run that holds the servers."""
    import subprocess
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def _until(check, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


@pytest.fixture
def switcher():
    made = []

    def make(holds=None):
        made.append(Switcher(holds, port=_port()).start())
        return made[-1]
    yield make
    for one in made:
        one.close()


@pytest.fixture
def a_run(monkeypatch, tmp_path):
    """This process owns a run, as a command that was started does."""
    from medialib.lib import runcontext
    for name in ("ABORT_FLAG", "ABORT_FLAG_OWNER"):
        monkeypatch.delenv(name, raising=False)
    runcontext.forget(modelserver.OWNER_VARIABLE)
    runcontext.settle("ABORT_FLAG", str(tmp_path / "abortRequested"))
    runcontext.settle("ABORT_FLAG_OWNER", str(os.getpid()))
    yield runcontext
    runcontext.forget(modelserver.OWNER_VARIABLE)


def _clear(monkeypatch, *urls):
    """The card cleared for whisper, with model servers at ``urls`` set up."""
    monkeypatch.setattr(modelserver, "_addresses", lambda: list(urls))
    lines: list = []
    with turns.claim(turns.WHISPER):
        modelserver.clear_card(lines.append)
    return lines


class TestClearedForWhisper:
    """Every model leaves the card for whisper, whoever loaded it."""

    def test_only_in_whispers_turn(self):
        with pytest.raises(RuntimeError):
            modelserver.clear_card(print)

    def test_a_model_the_run_did_not_load_is_let_go_of(
            self, gpu, switcher, monkeypatch):
        server = switcher(holds="vision-35b")
        lines = _clear(monkeypatch, server.url)
        assert server.current is None
        assert lines == ["Unloading vision-35b from %s, so whisper has the GPU"
                         % server.url]

    def test_an_empty_switcher_is_not_asked(self, gpu, switcher, monkeypatch):
        server = switcher()
        assert _clear(monkeypatch, server.url) == []
        assert server.unloads == 0

    def test_another_programs_request_is_waited_for(self, gpu, switcher,
                                                    monkeypatch):
        server = switcher(holds="vision-35b")
        server.busy = 2
        lines = _clear(monkeypatch, server.url)
        assert server.current is None
        assert any("Waiting for another program" in line for line in lines)

    def test_but_not_for_ever(self, gpu, switcher, monkeypatch):
        monkeypatch.setattr(modelserver, "BUSY_SECONDS", 0.2)
        server = switcher(holds="vision-35b")
        server.busy = 10 ** 6
        lines = _clear(monkeypatch, server.url)
        assert server.current == "vision-35b"
        assert lines[-1].startswith("WARNING:")

    def test_it_stays_where_both_are_said_to_fit(self, gpu, switcher,
                                                 monkeypatch):
        monkeypatch.setenv("llmVramGB", "12")
        server = switcher(holds="vision-35b")
        monkeypatch.setattr(modelserver, "_addresses", lambda: [server.url])
        with turns.claim(turns.WHISPER):
            modelserver.clear_card(print, 10000)
            assert server.current == "vision-35b"
            modelserver.clear_card(print, 40000)
        assert server.current is None

    def test_the_servers_are_the_ones_the_settings_name(self, monkeypatch):
        from medialib.lib import llmclient, llmroster
        models = [llmclient.Llm(api="openai", model="m", url=url, local=True,
                                fallbacks=fallbacks)
                  for url, fallbacks in (
                      ("http://localhost:8082/v1", ("http://127.0.0.1:8080/v1",)),
                      ("http://nas.lan:8080/v1", ()))]
        monkeypatch.setattr(
            llmroster, "load",
            lambda *a, **k: types.SimpleNamespace(models=models))
        assert modelserver._addresses() == ["http://localhost:8082",
                                            "http://127.0.0.1:8080"]

    def test_one_that_cannot_let_go_is_stopped_and_comes_back_when_asked(
            self, gpu, serve, monkeypatch):
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port))
        try:
            assert server.acquire(print)
            server.release()
            started = time.monotonic()
            _clear(monkeypatch)
            assert time.monotonic() - started < 10
            assert not modelserver.answering(server.url)
            assert modelserver.was_evicted(server.url)
            assert server.bring_up(print)
            assert modelserver.answering(server.url)
            assert not modelserver.was_evicted(server.url)
        finally:
            server.stop()

    def test_one_held_for_the_run_stays_down_until_a_worker_wants_it(
            self, gpu, serve, monkeypatch):
        port = _port()
        server = _server("http://127.0.0.1:%d" % port, serve(port))
        with modelserver.held_for_run([server], print, watch=0.1):
            _clear(monkeypatch)
            time.sleep(0.5)
            assert not modelserver.answering(server.url)
            # A worker has no command to start it with, only the address.
            asked = subprocess.run(
                [sys.executable, "-c",
                 "import sys; from medialib.lib import modelserver;"
                 "sys.exit(not modelserver.Server(sys.argv[1]).bring_up(print))",
                 server.url], timeout=60, check=False)
            assert asked.returncode == 0
            assert modelserver.answering(server.url)
        assert not modelserver.answering(server.url)

    def test_one_no_run_started_is_left(self, gpu, serve, monkeypatch):
        port = _port()
        running = subprocess.Popen(serve(port).split())
        try:
            url = "http://127.0.0.1:%d" % port
            assert _until(lambda: modelserver.answering(url))
            _clear(monkeypatch, url)
            assert running.poll() is None
        finally:
            running.kill()
            running.wait()


class TestWhatAServerIs:
    def test_a_switcher_too_busy_to_say_is_asked_again(self, gpu, switcher,
                                                       monkeypatch):
        """Taken for another server it would never be unloaded."""
        server = switcher(holds="vision-35b")
        real = modelserver._json_at
        misses = [None]
        monkeypatch.setattr(
            modelserver, "_json_at",
            lambda *a, **k: misses.pop() if misses else real(*a, **k))
        assert modelserver.kind(server.url) is None
        assert modelserver.kind(server.url) == "switcher"

    def test_one_that_does_not_answer_once_is_not_empty(self, gpu, switcher,
                                                        monkeypatch):
        server = switcher(holds="vision-35b")
        assert modelserver.kind(server.url) == "switcher"
        real = modelserver._json_at
        misses = [None] * 2
        monkeypatch.setattr(
            modelserver, "_json_at",
            lambda *a, **k: misses.pop() if misses else real(*a, **k))
        assert modelserver.holding(server.url) == ["vision-35b"]

    def test_another_server_is_neither(self, gpu, serve):
        port = _port()
        running = subprocess.Popen(serve(port).split())
        try:
            url = "http://127.0.0.1:%d" % port
            assert modelserver.kind(url) is None
            assert _until(lambda: modelserver.answering(url))
            assert modelserver.kind(url) == ""
            assert modelserver.holding(url) is None
        finally:
            running.kill()
            running.wait()


@pytest.fixture
def command():
    """Another medialib command, as a process of its own: it uses the model at
    a server, says so, and stays until it is ended."""
    started = []

    def start(url, then="", answered=True):
        env = {name: value for name, value in os.environ.items()
               if name not in ("ABORT_FLAG", "ABORT_FLAG_OWNER")}
        process = subprocess.Popen(
            [sys.executable, "-c",
             "import sys, time, urllib.request\n"
             "from medialib.lib import gpu, modelserver\n"
             "sys.argv[0] = 'ingest-papers'\n"
             "modelserver.note_asked(sys.argv[1], 'vision-35b')\n"
             + ("" if answered else "print('asked', flush=True)\n") +
             "urllib.request.urlopen(sys.argv[1] + '/v1/chat/completions',"
             " b'{\"model\": \"vision-35b\"}').read()\n"
             + then + "\nprint('asked', flush=True)\nsys.stdin.read()", url],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True)
        started.append(process)
        assert process.stdout.readline() == "asked\n"
        return process
    yield start
    for process in started:
        with process:
            process.kill()


class TestAnotherCommandsModel:
    """Whisper waits for another command that uses the model, and never takes
    it away."""

    @pytest.fixture
    def turn(self, gpu, a_run, monkeypatch):
        """Whisper's turn, taken in a thread: what it said, and whether it
        came."""
        monkeypatch.setattr(modelserver, "_POLL", 0.1)

        def take(server):
            monkeypatch.setattr(modelserver, "_addresses", lambda: [server.url])
            lines, came = [], threading.Event()

            def whisper():
                with modelserver.card_turn(turns.WHISPER, None, lines.append):
                    came.set()
            threading.Thread(target=whisper, daemon=True).start()
            return lines, came
        return take

    @pytest.mark.parametrize("holds", [None, "vision-35b"])
    def test_it_is_waited_for(self, switcher, command, turn, holds):
        server = switcher(holds)
        other = command(server.url)
        lines, came = turn(server)
        assert not came.wait(1.5)
        assert (server.current, server.unloads) == ("vision-35b", 0)
        assert lines == ["Waiting for ingest-papers to end before whisper "
                         "takes the GPU: it is using the model there"]
        # It can go on asking meanwhile.
        with turns.claim(turns.MODEL):
            pass
        other.stdin.close()
        assert came.wait(20)
        assert server.current is None

    def test_one_that_wants_the_card_for_whisper_too_is_not(
            self, switcher, command, turn):
        server = switcher()
        command(server.url, "gpu.keep_record(modelserver._WANTING + '1', "
                "{**modelserver._of_run(''), 'pid': gpu.os.getpid(), "
                "'stamp': gpu.process_stamp(gpu.os.getpid())})")
        _lines, came = turn(server)
        assert came.wait(10)
        assert server.current is None

    def test_the_runs_own_is_not(self, switcher, turn):
        server = switcher()
        modelserver.note_asked(server.url)
        server.current = "vision-35b"
        _lines, came = turn(server)
        assert came.wait(10)

    def test_what_it_let_go_of_is_waited_for(self, gpu, monkeypatch):
        """The memory shows a moment after the model is gone: whisper measured
        before that takes the card for full."""
        monkeypatch.setattr(modelserver, "_POLL", 0.01)
        monkeypatch.setattr(modelserver, "_addresses", lambda: [])
        using = iter([["ingest-papers"]])
        monkeypatch.setattr(modelserver, "_used_by_others",
                            lambda: next(using, []))
        gone = time.monotonic() + 0.5
        monkeypatch.setattr(turns, "free_mib", lambda: (
            1100 if time.monotonic() < gone else 31000))
        with modelserver.card_turn(turns.WHISPER, 9000, lambda line: None):
            assert turns.free_mib() == 31000

    def test_an_interrupted_run_stops_waiting(self, switcher, command, turn,
                                              monkeypatch):
        server = switcher()
        command(server.url)
        monkeypatch.setattr(modelserver, "_addresses", lambda: [server.url])
        monkeypatch.setattr(modelserver.runcontext, "interrupted",
                            lambda: True)
        with pytest.raises(turns.TurnAborted), \
                modelserver.card_turn(turns.WHISPER, None, lambda line: None):
            pass
        assert server.current == "vision-35b"


class TestTheRunsEnd:
    """What the run started is stopped and what its requests loaded is let go
    of, by the process that owns the run."""

    def test_a_model_the_runs_request_loaded_is_let_go_of(
            self, gpu, switcher, a_run):
        server = switcher()
        modelserver.note_asked(server.url)
        server.current = "vision-35b"
        modelserver.note_asked(server.url)
        modelserver.finish_run()
        assert server.current is None
        modelserver.finish_run()
        assert server.unloads == 1

    def test_one_that_was_there_before_is_left(self, gpu, switcher, a_run):
        server = switcher(holds="vision-35b")
        modelserver.note_asked(server.url)
        modelserver.finish_run()
        assert server.current == "vision-35b"

    def test_a_worker_s_request_is_the_runs(self, gpu, switcher, a_run):
        server = switcher()
        worker = os.environ | {"ABORT_FLAG_OWNER": str(os.getpid())}
        subprocess.run(
            [sys.executable, "-c",
             "import sys; from medialib.lib import modelserver;"
             "modelserver.note_asked(sys.argv[1])", server.url],
            env=worker, timeout=60, check=True)
        server.current = "vision-35b"
        modelserver.finish_run()
        assert server.current is None

    def test_one_another_run_still_uses_is_left_to_that_run(
            self, gpu, switcher, a_run):
        server = switcher()
        modelserver.note_asked(server.url)
        server.current = "vision-35b"
        other = subprocess.Popen([sys.executable, "-c",
                                  "import time; time.sleep(60)"])
        try:
            a_run.settle("ABORT_FLAG_OWNER", str(other.pid))
            modelserver.note_asked(server.url)
            a_run.settle("ABORT_FLAG_OWNER", str(os.getpid()))
            modelserver.finish_run()
            assert server.current == "vision-35b"
        finally:
            other.kill()
            other.wait()
        # That run was killed: the next one to end lets go of what it left.
        modelserver.finish_run()
        assert server.current is None

    @pytest.fixture
    def worker_server(self, gpu, serve, a_run):
        port = _port()
        url = "http://127.0.0.1:%d" % port
        started = subprocess.Popen(serve(port).split(), start_new_session=True)
        assert _until(lambda: modelserver.answering(url))
        modelserver._note_started(url, started.pid)
        yield started
        if started.poll() is None:
            started.kill()
            started.wait()

    def test_the_owner_stops_a_server_a_worker_started(self, worker_server):
        modelserver.finish_run()
        worker_server.wait(timeout=10)
        assert modelserver._started_servers() == {}

    def test_a_command_run_inside_leaves_it(self, worker_server, a_run):
        a_run.settle("ABORT_FLAG_OWNER", str(os.getppid()))
        modelserver.finish_run()
        time.sleep(0.5)
        assert worker_server.poll() is None

    def test_a_process_that_ends_lets_go_by_itself(self, gpu, switcher):
        server = switcher()
        env = {name: value for name, value in os.environ.items()
               if name not in ("ABORT_FLAG", "ABORT_FLAG_OWNER")}
        done = subprocess.run(
            [sys.executable, "-c",
             "import sys, urllib.request; from medialib.lib import modelserver;"
             "modelserver.note_asked(sys.argv[1]);"
             "urllib.request.urlopen(sys.argv[1] + '/v1/chat/completions',"
             "                       b'{\"model\": \"vision-35b\"}').read()",
             server.url], env=env, timeout=60, check=True,
            capture_output=True, text=True)
        assert (server.current, server.unloads) == (None, 1)
        assert "this run loaded it" in done.stderr


    def test_a_killed_command_lets_go_too(self, gpu, switcher, command):
        server = switcher()
        other = command(server.url)
        other.kill()
        other.wait()
        assert _until(lambda: server.current is None, 20)
        assert _until(lambda: not turns.records("loaded.")
                      and not turns.records("watching."))

    @pytest.mark.parametrize("watched", [True, False])
    def test_one_killed_while_its_model_loads(
            self, gpu, switcher, command, monkeypatch, watched):
        """No server names a model it is still loading. Where the next run is
        there first, it waits for that load before whisper starts."""
        server = switcher()
        server.load_seconds = 4
        other = command(server.url, answered=False)
        assert _until(lambda: server.loads == 1)
        other.kill()
        other.wait()
        assert server.current is None
        if watched:
            assert _until(lambda: server.unloads == 1, 20)
        else:
            lines = _clear(monkeypatch, server.url)
            assert lines[0] == "Unloading what an ended run left on the GPU"
        assert (server.loads, server.unloads, server.current) == (1, 1, None)

    def test_and_so_does_the_last_of_several(self, gpu, switcher, command):
        server = switcher()
        first, last = command(server.url), command(server.url)
        first.stdin.close()
        first.wait()
        assert server.current == "vision-35b"
        last.kill()
        last.wait()
        assert _until(lambda: server.current is None, 20)

    def test_a_request_that_outlives_the_run_only_delays_it(
            self, gpu, switcher, command):
        server = switcher()
        other = command(server.url)
        server.busy = 2
        other.stdin.close()
        other.wait()
        assert server.current == "vision-35b"
        assert _until(lambda: server.current is None, 20)


class TestTheAddress:
    @pytest.mark.parametrize("url", ["127.0.0.1:8082",
                                     "http://127.0.0.1:8082/v1",
                                     "http://127.0.0.1:8082/v1/chat/completions/"])
    def test_any_spelling_is_the_server(self, url):
        assert modelserver.root(url) == "http://127.0.0.1:8082"

    def test_a_silent_one_lists_nothing(self):
        assert modelserver.served_model("http://127.0.0.1:%d" % _port()) \
            is None

    def test_one_cut_off_mid_reply_is_not_answering(self):
        # Headers promising a body, then the connection closed: a server
        # stopped or restarted while it replies.
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def cut_off():
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(b"HTTP/1.1 200 OK\r\n"
                                   b"Content-Length: 32\r\n\r\n")
        replier = threading.Thread(target=cut_off, daemon=True)
        replier.start()
        try:
            assert not modelserver.answering(
                "http://127.0.0.1:%d" % listener.getsockname()[1])
        finally:
            replier.join(5)
            listener.close()


class TestFitsBeside:
    """Whether a job and the run's models work at once rather than taking
    turns, said from the settings ahead of a run."""

    @pytest.fixture(autouse=True)
    def card(self, monkeypatch):
        monkeypatch.setattr(turns, "card_mib", lambda: 32 * 1024)

    def test_a_model_on_another_machine_takes_no_turns(self, monkeypatch):
        monkeypatch.delenv(turns.MODEL_GB_VARIABLE, raising=False)
        assert modelserver.fits_beside(["http://10.9.8.7:8080/v1"], 6144)

    def test_a_local_model_of_unknown_size_takes_turns(self, monkeypatch):
        monkeypatch.delenv(turns.MODEL_GB_VARIABLE, raising=False)
        assert not modelserver.fits_beside(["http://127.0.0.1:8080"], 6144)

    def test_a_local_model_that_leaves_room_takes_no_turns(self,
                                                            monkeypatch):
        monkeypatch.setenv(turns.MODEL_GB_VARIABLE, "20")
        assert modelserver.fits_beside(["http://localhost:8080"], 6144)

    def test_a_local_model_that_leaves_too_little_takes_turns(self,
                                                              monkeypatch):
        monkeypatch.setenv(turns.MODEL_GB_VARIABLE, "26")
        assert not modelserver.fits_beside(["http://localhost:8080"], 6144)

    def test_a_job_of_unknown_size_takes_turns(self, monkeypatch):
        monkeypatch.setenv(turns.MODEL_GB_VARIABLE, "4")
        assert not modelserver.fits_beside(["http://localhost:8080"], None)

    def test_no_model_at_all_takes_no_turns(self):
        assert modelserver.fits_beside([], 6144)
