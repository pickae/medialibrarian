"""The chapter model's settings and its OpenAI-protocol request, with curl
replaced by a function that records what it was handed."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from medialib.lib import llmclient, llmproviders, llmrequest, runcontext

pytestmark = pytest.mark.pure

_LOCAL = {"llmUrl": "http://localhost:11434/v1/", "llmModel": "m"}


class TestSettings:
    def test_a_local_server_needs_its_address_and_model(self):
        llm = llmclient.from_environment(_LOCAL)
        assert (llm.api, llm.url, llm.model) == ("openai", "http://localhost:11434/v1", "m")
        assert llm.context_tokens == llmclient.DEFAULT_CONTEXT_TOKENS
        assert llm.jobs == llmclient.DEFAULT_JOBS

    def test_and_is_refused_without_an_address(self):
        with pytest.raises(llmclient.LlmError, match="llmUrl"):
            llmclient.from_environment({"llmModel": "m"})

    def test_a_local_server_may_leave_the_model_to_what_it_lists(self):
        llm = llmclient.from_environment({"llmUrl": _LOCAL["llmUrl"]})
        assert llm.model == ""

    def test_a_hosted_api_is_refused_without_a_model(self):
        with pytest.raises(llmclient.LlmError, match="llmModel"):
            llmclient.from_environment({"llmUrl": "https://8.8.8.8/v1"})

    def test_several_addresses_are_a_ladder_the_first_preferred(self):
        llm = llmclient.from_environment(dict(
            _LOCAL, llmUrl=" http://localhost:8081/v1/ , http://localhost:8080/v1",
            llmServe="serve-it --port 8081", llmServeMib="20000"))
        assert (llm.url, llm.fallbacks) == ("http://localhost:8081/v1",
                                           ("http://localhost:8080/v1",))
        assert (llm.serve, llm.serve_mib) == ("serve-it --port 8081", 20000)
        assert "started when needed" in llm.describe()
        assert "else http://localhost:8080/v1" in llm.describe()

    def test_claude_takes_one_address_and_no_command(self):
        for extra in ({"llmUrl": "https://a/v1,https://b/v1"},
                      {"llmServe": "serve-it"}):
            with pytest.raises(llmclient.LlmError):
                llmclient.from_environment(dict(extra, llmApi="anthropic"))

    def test_claude_needs_neither(self):
        llm = llmclient.from_environment({"llmApi": "Anthropic"})
        assert (llm.api, llm.url, llm.model) == ("anthropic", "",
                                                 llmclient.DEFAULT_ANTHROPIC_MODEL)

    def test_an_unknown_protocol_is_refused(self):
        with pytest.raises(llmclient.LlmError, match="llmApi"):
            llmclient.from_environment({"llmApi": "gemini"})

    @pytest.mark.parametrize("value", ["0", "lots", "-3"])
    def test_a_window_that_is_not_a_count_is_refused(self, value):
        with pytest.raises(llmclient.LlmError, match="llmContext"):
            llmclient.from_environment(dict(_LOCAL, llmContext=value))


class TestLocalOrHosted:
    @pytest.mark.parametrize("url", [
        "http://localhost:11434/v1", "http://127.0.0.1:8080/v1", "http://[::1]:8080/v1",
        "http://192.168.1.20:11434/v1", "http://10.0.0.5/v1", "http://100.101.5.7/v1",
        "http://gpubox:8080/v1", "http://gpubox.local/v1", "http://nas.lan/v1",
        "http://box.tail1234.ts.net/v1", "http://model.test/v1"])
    def test_a_server_on_this_machine_or_network_is_local(self, url):
        assert llmclient.is_local(url)

    def test_no_address_is_the_hosted_api(self):
        assert not llmclient.is_local("")

    def test_a_public_address_is_hosted(self):
        assert not llmclient.is_local("https://8.8.8.8/v1")

    def test_a_name_is_hosted_when_it_resolves_to_public_addresses(self, monkeypatch):
        monkeypatch.setattr(llmclient.socket, "getaddrinfo", lambda host, port: [
            (2, 1, 6, "", ("104.18.6.192", 0)), (10, 1, 6, "", ("2606:4700::1", 0, 0, 0))])
        assert not llmclient.is_local("https://api.openai.com/v1")

    def test_and_local_when_it_resolves_to_this_network(self, monkeypatch):
        monkeypatch.setattr(llmclient.socket, "getaddrinfo", lambda host, port: [
            (2, 1, 6, "", ("192.168.1.20", 0))])
        assert llmclient.is_local("http://llm.example.com/v1")

    def test_and_local_when_it_does_not_resolve(self, monkeypatch):
        def fail(host, port):
            raise OSError("no such host")

        monkeypatch.setattr(llmclient.socket, "getaddrinfo", fail)
        assert llmclient.is_local("http://llm.example.com/v1")

    def test_a_local_model_is_held_to_two_requests(self):
        llm = llmclient.from_environment(_LOCAL)
        assert llm.local and llm.jobs == llmclient.DEFAULT_JOBS

    def test_a_hosted_one_to_none(self):
        llm = llmclient.from_environment({"llmApi": "anthropic"})
        assert not llm.local and llm.jobs == 0

    def test_unless_the_setting_says_so(self):
        llm = llmclient.from_environment({"llmApi": "anthropic",
                                           "llmJobs": "4"})
        assert not llm.local and llm.jobs == 4

    @pytest.mark.parametrize("jobs, most", [(2, 2), (0, 6)])
    def test_requests_in_flight_never_pass_the_limit(self, monkeypatch, jobs, most):
        lock = threading.Lock()
        flying = [0, 0]
        release = threading.Barrier(most)

        def post(llm, system, prompt, tried):
            with lock:
                flying[0] += 1
                flying[1] = max(flying)
            release.wait(timeout=5)
            with lock:
                flying[0] -= 1
            return "x", None

        monkeypatch.setattr(llmproviders, "_post_openai", post)
        llm = llmclient.Llm("openai", "http://x/v1", "m", jobs=jobs)
        with ThreadPoolExecutor(max_workers=6) as pool:
            assert list(pool.map(lambda _: llm.ask("s", "u"), range(6))) == ["x"] * 6
        assert flying[1] == most


class TestLongestJson:
    @pytest.mark.parametrize("text,value", [
        ('{"a": 1}', {"a": 1}),
        ('Here you go:\n```json\n{"a": [1, 2]}\n```\nDone.', {"a": [1, 2]}),
        ('Not {this} but [1, 2]', [1, 2]),
        ('No show art, so `"show": []`.\n```json\n{"show": [], "n": 1}\n```',
         {"show": [], "n": 1}),
        ("nothing at all", None),
        (r'{"why": "the show\'s own art", "keep": {"n": 1}}',
         {"why": "the show's own art", "keep": {"n": 1}}),
        (r'{"why": "a \\ and a \u00e9 stay"}', {"why": "a \\ and a é stay"}),
    ])
    def test_found_wherever_it_is(self, text, value):
        assert llmclient.longest_json(text) == value


class TestTheRequest:
    @pytest.fixture
    def curl(self, monkeypatch):
        seen: dict = {}

        def answer(argv, input, capture_output):
            seen["argv"] = argv
            seen["config"] = input.decode("utf-8")
            body_file = [line for line in seen["config"].splitlines()
                         if line.startswith("data-binary")][0].split('"@', 1)[1][:-1]
            with open(body_file, encoding="utf-8") as handle:
                seen["body"] = json.load(handle)
            stdout = seen.get("stdout", json.dumps({"choices": [{"message": {
                "content": "<think>hmm</think>\n{\"ok\": true}"}}]}) + "\n200")
            return subprocess.CompletedProcess(argv, seen.get("rc", 0),
                                               stdout.encode(), b"refused")

        monkeypatch.setattr(llmproviders.subprocess, "run", answer)
        monkeypatch.setattr(llmclient, "RETRY_WAIT_SECONDS", 0)
        return seen

    def test_the_messages_go_to_the_chat_endpoint(self, curl):
        llm = llmclient.from_environment(dict(_LOCAL, llmKey="sk-secret"))
        assert llm.ask("sys", "user") == '{"ok": true}'
        assert 'url = "http://localhost:11434/v1/chat/completions"' in curl["config"]
        assert curl["body"] == {"model": "m", "max_tokens": 32000 - 2, "messages": [
            {"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]}

    def test_the_tokens_written_are_counted_when_the_server_reports_them(self, curl):
        tally = llmclient.Tally()
        llm = llmclient.from_environment(_LOCAL)
        curl["stdout"] = json.dumps({"choices": [{"message": {"content": "x"}}],
                                     "usage": {"completion_tokens": 42}}) + "\n200"
        llm.ask("s", "u", tally)
        del curl["stdout"]
        llm.ask("s", "u", tally)
        assert (tally.requests, tally.counted, tally.tokens) == (2, 1, 42)
        assert tally.seconds >= tally.counted_seconds >= 0

    def test_the_key_is_on_stdin_and_never_on_the_argv(self, curl):
        llmclient.from_environment(dict(_LOCAL, llmKey="sk-secret")).ask("s", "u")
        assert curl["argv"] == ["curl", "--config", "-"]
        assert 'header = "Authorization: Bearer sk-secret"' in curl["config"]

    def test_no_key_no_header(self, curl):
        llmclient.from_environment(_LOCAL).ask("s", "u")
        assert "Authorization" not in curl["config"]

    def test_an_http_error_names_the_servers_message(self, curl):
        curl["stdout"] = json.dumps({"error": {"message": "context too long"}}) + "\n400"
        with pytest.raises(llmclient.LlmError, match="HTTP 400: context too long"):
            llmclient.from_environment(_LOCAL).ask("s", "u")

    def test_the_limit_is_what_the_window_leaves_up_to_a_ceiling(self, curl):
        llm = llmclient.from_environment(dict(_LOCAL, llmContext="1000000"))
        llm.ask("s", "x" * 30000)
        assert curl["body"]["max_tokens"] == llmproviders.MAX_OUTPUT_TOKENS
        llm = llmclient.from_environment(dict(_LOCAL, llmContext="20000"))
        llm.ask("s", "x" * 60000)
        assert curl["body"]["max_tokens"] == llmproviders.MIN_OUTPUT_TOKENS

    def test_a_refused_limit_name_moves_on_to_the_next_and_stays_there(
            self, curl, monkeypatch):
        bodies = []
        refusals = iter([json.dumps({"error": {"message":
                         "Unsupported parameter: 'max_tokens'"}}) + "\n400",
                         json.dumps({"error": {"message":
                         "Unrecognized request argument: max_completion_tokens"}})
                         + "\n400"])
        original = llmproviders.subprocess.run

        def answer(argv, input, capture_output):
            curl.pop("stdout", None)
            refusal = next(refusals, None)
            if refusal:
                curl["stdout"] = refusal
            done = original(argv, input=input, capture_output=capture_output)
            bodies.append(dict(curl["body"]))
            return done

        monkeypatch.setattr(llmproviders.subprocess, "run", answer)
        llm = llmclient.from_environment(_LOCAL)
        assert llm.ask("s", "u") == '{"ok": true}'
        assert ["max_tokens" in b for b in bodies] == [True, False, False]
        assert ["max_completion_tokens" in b for b in bodies] == [False, True, False]
        llm.ask("s", "u")
        assert set(bodies[-1]) == {"model", "messages"}

    def test_an_option_is_merged_and_a_limit_given_there_wins(self, curl):
        llmclient.from_environment(dict(
            _LOCAL, llmOptions='{"reasoning_effort": "low", "max_tokens": 900}')
        ).ask("s", "u")
        assert curl["body"]["reasoning_effort"] == "low"
        assert curl["body"]["max_tokens"] == 900

    def test_a_thorough_model_reasons_over_what_the_options_say(self, curl):
        llm = llmclient.from_environment(dict(
            _LOCAL, llmOptions='{"reasoning_effort": "none", "top_k": 20}'))
        llm.following("Name the speakers.").ask("system", "prompt")
        assert curl["body"]["reasoning_effort"] == llmclient.THOROUGH_EFFORT
        assert curl["body"]["top_k"] == 20
        llm.ask("system", "prompt")
        assert curl["body"]["reasoning_effort"] == "none"

    def test_a_curl_failure_is_retried_then_reported(self, curl, monkeypatch):
        calls = []
        original = llmproviders._ask_openai

        def counted(*args):
            calls.append(1)
            return original(*args)

        monkeypatch.setattr(llmproviders, "_ask_openai", counted)
        curl["rc"] = 28
        with pytest.raises(llmclient.LlmError, match="refused"):
            llmclient.from_environment(_LOCAL).ask("s", "u")
        assert len(calls) == llmclient.retry_count() + 1

    def _counted(self, monkeypatch) -> list:
        calls: list = []
        original = llmproviders._ask_openai

        def counted(*args):
            calls.append(1)
            return original(*args)

        monkeypatch.setattr(llmproviders, "_ask_openai", counted)
        return calls

    def test_a_refused_connection_is_not_sent_again(self, curl, monkeypatch):
        calls = self._counted(monkeypatch)
        curl["rc"] = 7
        with pytest.raises(llmclient.LlmError, match="refused"):
            llmclient.from_environment(_LOCAL).ask("s", "u")
        assert len(calls) == 1

    def test_a_local_server_with_a_full_queue_is_not_asked_again(
            self, curl, monkeypatch):
        calls = self._counted(monkeypatch)
        curl["stdout"] = '{"error": {"message": "queue is full"}}\n429'
        with pytest.raises(llmclient.LlmError, match="429: queue is full"):
            llmclient.from_environment(_LOCAL).ask("s", "u")
        assert len(calls) == 1

    def _queue_full(self, monkeypatch, times: int) -> list:
        calls: list = []
        original = llmproviders._ask_openai

        def full_then_answered(*args, **kwargs):
            calls.append(1)
            if len(calls) <= times:
                raise llmclient._QueueFullError("429: queue is full")
            return original(*args, **kwargs)

        monkeypatch.setattr(llmproviders, "_ask_openai", full_then_answered)
        return calls

    def test_a_full_queue_is_waited_out_where_the_caller_would_wait(
            self, curl, monkeypatch):
        calls = self._queue_full(monkeypatch, 3)
        # The waits are not retries: none is left, and the answer still comes.
        answer = llmclient.from_environment(_LOCAL).ask(
            "s", "u", retries=0, queue_waits=3)
        assert answer == '{"ok": true}'
        assert len(calls) == 4

    def test_a_queue_still_full_after_the_waits_is_given_up(
            self, curl, monkeypatch):
        calls = self._queue_full(monkeypatch, 10)
        with pytest.raises(llmclient.LlmError, match="queue is full"):
            llmclient.from_environment(_LOCAL).ask("s", "u", queue_waits=2)
        assert len(calls) == 3

    def test_nothing_is_asked_once_the_run_is_interrupted(
            self, curl, monkeypatch):
        # A thread still finishing its step after Ctrl+C must not load the
        # model again on a server the run's exit has just stopped.
        from medialib.lib import runcontext
        calls = self._counted(monkeypatch)
        runcontext.note_interrupted()
        with pytest.raises(llmclient.RunInterruptedError):
            llmclient.from_environment(_LOCAL).ask("s", "u")
        assert calls == []

    def test_a_hosted_apis_rate_limit_is_waited_out(self, curl, monkeypatch):
        calls = self._counted(monkeypatch)
        curl["stdout"] = '{"error": {"message": "slow down"}}\n429'
        with pytest.raises(llmclient.LlmError, match="429"):
            llmclient.Llm(api="openai", url="https://api.example.com/v1",
                          model="m", local=False).ask("s", "u")
        assert len(calls) == llmclient.retry_count() + 1

    def test_a_request_is_given_what_is_left_of_the_time_limit(self, curl):
        with llmclient.time_limit(42):
            llmclient.from_environment(_LOCAL).ask("s", "u")
        assert "max-time = 4" in curl["config"]
        assert "max-time = 41" in curl["config"] or "max-time = 42" in curl["config"]
        llmclient.from_environment(_LOCAL).ask("s", "u")
        assert "max-time = %d" % llmrequest.request_seconds() in curl["config"]

    def test_nothing_is_sent_once_the_time_limit_is_spent(
            self, curl, monkeypatch):
        calls = self._counted(monkeypatch)
        clock = [1000.0]
        monkeypatch.setattr(llmclient.time, "monotonic", lambda: clock[0])
        with llmclient.time_limit(10):
            clock[0] += 11
            with pytest.raises(llmclient.OutOfTimeError):
                llmclient.from_environment(_LOCAL).ask("s", "u")
        assert calls == []

    def test_retries_stop_when_the_time_limit_is_spent(self, curl, monkeypatch):
        calls = self._counted(monkeypatch)
        monkeypatch.setattr(llmclient, "RETRY_WAIT_SECONDS", 60)
        curl["rc"] = 28
        with llmclient.time_limit(30), pytest.raises(llmclient.OutOfTimeError):
            llmclient.from_environment(_LOCAL).ask("s", "u")
        assert len(calls) == 1


class TestTimeLimit:
    def test_an_inner_limit_never_outlasts_the_outer_one(self):
        with llmclient.time_limit(5):
            outer = llmclient._deadline()
            with llmclient.time_limit(500):
                assert llmclient._deadline() == outer
            with llmclient.time_limit(1):
                assert llmclient._deadline() is not None
                assert outer is not None and llmclient._deadline() < outer
        assert llmclient._deadline() is None

    def test_zero_is_no_limit(self):
        with llmclient.time_limit(0):
            assert llmclient._deadline() is None
            assert llmrequest._request_seconds() == llmrequest.request_seconds()


@pytest.mark.skipif(not llmclient._CAN_LOCK, reason="no fcntl on this platform")
class TestRunWideSlots:
    """Slots kept in files hold every process of the run to the model's jobs,
    not each one."""

    def test_a_slot_held_elsewhere_is_not_taken_again(self, tmp_path, monkeypatch):
        monkeypatch.setenv(llmclient.SLOTS_VARIABLE, str(tmp_path))
        llm = llmclient.from_environment(dict(_LOCAL, llmJobs="1"))
        other = llmclient.from_environment(dict(_LOCAL, llmJobs="1"))
        with llm._slot(), llmclient.time_limit(0.3), \
                    pytest.raises(llmclient.OutOfTimeError, match="waiting"), other._slot():
            pass
        with other._slot():
            pass

    def test_another_process_holding_every_slot_is_waited_for(
            self, tmp_path, monkeypatch):
        monkeypatch.setenv(llmclient.SLOTS_VARIABLE, str(tmp_path))
        llm = llmclient.from_environment(dict(_LOCAL, llmJobs="2"))
        with llm._slot():
            path = llm._slot().paths[1]
        holder = subprocess.Popen(
            [sys.executable, "-c",
             "import fcntl, sys, time\n"
             "h = open(sys.argv[1], 'a'); fcntl.flock(h, fcntl.LOCK_EX)\n"
             "print('held', flush=True); time.sleep(30)", path],
            stdout=subprocess.PIPE, text=True)
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "held"
            with llm._slot(), llmclient.time_limit(0.3), \
                        pytest.raises(llmclient.OutOfTimeError), llm._slot():
                pass
        finally:
            holder.kill()
            holder.wait()

    def test_models_at_one_server_share_its_slots(self, tmp_path, monkeypatch):
        monkeypatch.setenv(llmclient.SLOTS_VARIABLE, str(tmp_path))
        llm = llmclient.from_environment(dict(_LOCAL, llmJobs="3"))
        assert llm._slot().paths == llm.following("Look.")._slot().paths
        elsewhere = llmclient.from_environment(dict(_LOCAL, llmModel="n"))
        assert elsewhere._slot().paths != llm._slot().paths

    def test_without_the_run_s_folder_a_process_keeps_its_own(self, monkeypatch):
        monkeypatch.delenv(llmclient.SLOTS_VARIABLE, raising=False)
        llm = llmclient.from_environment(dict(_LOCAL, llmJobs="1"))
        assert not isinstance(llm._slot(), llmclient._RunSlot)


class TestOptions:
    def test_they_go_into_every_request(self, monkeypatch):
        seen = {}

        def post(llm, system, prompt, tried):
            seen["options"] = llm.options
            return "x", None

        monkeypatch.setattr(llmproviders, "_post_openai", post)
        llm = llmclient.from_environment(dict(
            _LOCAL, llmOptions='{"reasoning_effort": "none"}'))
        llm.ask("s", "u")
        assert seen["options"] == {"reasoning_effort": "none"}

    @pytest.mark.parametrize("value,error", [
        ("{nope", "not JSON"), ("[1]", "JSON object")])
    def test_and_must_be_a_json_object(self, value, error):
        with pytest.raises(llmclient.LlmError, match=error):
            llmclient.from_environment(dict(_LOCAL, llmOptions=value))

    def test_and_are_for_the_openai_protocol_only(self):
        with pytest.raises(llmclient.LlmError, match="openai protocol only"):
            llmclient.from_environment({"llmApi": "anthropic",
                                         "llmOptions": '{"a": 1}'})



class TestFollowing:
    def test_blank_instructions_change_nothing(self):
        llm = llmclient.from_environment(_LOCAL)
        assert llm.following("  \n ") is llm

    def test_the_copy_shares_the_runs_request_limit(self):
        llm = llmclient.from_environment(_LOCAL)
        assert llm._slots is not None
        assert llm.following("Name them.")._slots is llm._slots

    def test_only_claude_may_search(self):
        local = llmclient.from_environment(_LOCAL).following(" Name them. ")
        claude = llmclient.from_environment({"llmApi": "anthropic"}).following("x")
        assert local.instructions == "Name them."
        assert (local.effort, local.search) == (llmclient.THOROUGH_EFFORT, False)
        assert (claude.effort, claude.search) == (llmclient.THOROUGH_EFFORT, True)
        assert "medium effort" in local.describe()
        assert "web search" in claude.describe()
        assert "effort" not in llmclient.from_environment(_LOCAL).describe()


class _Block:
    def __init__(self, type, text=""):
        self.type, self.text = type, text


class _Message:
    def __init__(self, stop_reason, *blocks, output_tokens=None, input_tokens=None):
        self.stop_reason, self.content = stop_reason, list(blocks)
        if output_tokens is not None or input_tokens is not None:
            self.usage = types.SimpleNamespace(
                output_tokens=output_tokens, input_tokens=input_tokens)


class TestClaude:
    @pytest.fixture
    def claude(self, monkeypatch):
        """A stand-in for the anthropic package: each request is recorded and
        answered with the next of ``replies``."""
        seen: dict = {"requests": [], "replies": []}

        class Stream:
            def __init__(self, **request):
                seen["requests"].append(request)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return seen["replies"].pop(0)

        class Messages:
            def stream(self, **request):
                return Stream(**request)

        class Client:
            def __init__(self, **options):
                self.beta = types.SimpleNamespace(messages=Messages())

        module = types.ModuleType("anthropic")
        module.Anthropic = Client
        module.APIStatusError = type("APIStatusError", (Exception,), {})
        module.APIConnectionError = type("APIConnectionError", (Exception,), {})
        monkeypatch.setitem(sys.modules, "anthropic", module)
        return seen

    def test_plain_requests_neither_search_nor_raise_the_effort(self, claude):
        claude["replies"].append(_Message("end_turn", _Block("text", "{}")))
        llmclient.from_environment({"llmApi": "anthropic"}).ask("s", "p")
        request = claude["requests"][0]
        assert "tools" not in request
        assert request["output_config"] == {"effort": "medium"}

    def test_a_thorough_request_searches_and_a_paused_turn_is_resumed(self, claude):
        searched = _Block("server_tool_use")
        claude["replies"] += [_Message("pause_turn", _Block("text", "Looking. "), searched),
                              _Message("end_turn", _Block("text", '{"a": 1}'))]
        llm = llmclient.from_environment({"llmApi": "anthropic"}).following("x")
        assert llm.ask("s", "p") == '{"a": 1}'
        first, second = claude["requests"]
        assert first["tools"][0]["type"] == "web_search_20260209"
        assert second["messages"][0] == {"role": "user", "content": "p"}
        assert second["messages"][1]["role"] == "assistant"
        assert second["messages"][1]["content"][1] is searched

    def test_the_tokens_of_a_resumed_turn_add_up(self, claude):
        claude["replies"] += [_Message("pause_turn", _Block("text", "."), output_tokens=30),
                              _Message("end_turn", _Block("text", "{}"), output_tokens=12)]
        tally = llmclient.Tally()
        llmclient.from_environment({"llmApi": "anthropic"}).ask("s", "p", tally)
        assert (tally.requests, tally.tokens) == (1, 42)

    @pytest.mark.parametrize("status,asked", [(401, 1), (400, 1), (429, 3),
                                              (529, 3)])
    def test_a_refusal_asking_again_cannot_cure_is_not_asked_again(
            self, claude, monkeypatch, status, asked):
        import anthropic
        monkeypatch.setattr(llmclient.time, "sleep", lambda _seconds: None)

        class Refused(list):
            """Replies that are every one the same refusal."""

            def pop(self, _at=0):
                error = anthropic.APIStatusError()
                error.status_code, error.message = status, "no"
                raise error

        claude["replies"] = Refused()
        llm = llmclient.from_environment({"llmApi": "anthropic"})
        with pytest.raises(llmclient.LlmError, match=str(status)):
            llm.ask("s", "p", retries=2)
        assert len(claude["requests"]) == asked


class TestSeeingPictures:
    """Which models are shown pictures, and how a picture is sent."""

    def _llm(self, **settings):
        return llmclient.from_environment(settings)

    def test_a_picture_is_sent_as_its_kind(self, tmp_path):
        png = tmp_path / "a.png"
        png.write_bytes(b"\x89PNG....")
        assert llmclient._picture(str(png)) == ("image/png", "iVBORy4uLi4=")
        avif = tmp_path / "a.avif"
        avif.write_bytes(b"\0\0\0\x1cftypavif")
        with pytest.raises(llmclient.LlmError, match="not a JPEG"):
            llmclient._picture(str(avif))

    def test_pictures_are_not_sent_through_a_harness(self):
        llm = self._llm(llmApi="anthropic")
        llm.harness = llmclient.llmharness.Harness.OPENCODE
        with pytest.raises(llmclient.LlmError, match="not sent through"):
            llm.ask("S", "P", images=["x.jpg"])
        with pytest.raises(llmclient.LlmError, match="not sent through"):
            llm.ask_pictures("S", "B", "A", ["x.jpg"])

    def test_numbered_pictures_openai_payload_and_options(self, monkeypatch, tmp_path):
        one = tmp_path / "one.png"
        two = tmp_path / "two.png"
        one.write_bytes(b"\x89PNGone")
        two.write_bytes(b"\x89PNGtwo")
        sent = {}

        def fake_run(cmd, input=b"", capture_output=False):
            config = input.decode("utf-8")
            body_line = next(line for line in config.splitlines()
                             if line.startswith("data-binary = "))
            body_path = json.loads(body_line.split(" = ", 1)[1])[1:]
            with open(body_path, encoding="utf-8") as handle:
                sent.update(json.loads(handle.read()))
            reply = json.dumps({
                "choices": [{"message": {"content": '["A", "B"]'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 11},
            }) + "\n200"
            return types.SimpleNamespace(returncode=0,
                                         stdout=reply.encode("utf-8"),
                                         stderr=b"")

        monkeypatch.setattr(llmproviders.subprocess, "run", fake_run)
        llm = self._llm(llmUrl="http://localhost:8082/v1", llmModel="vision-12b",
                        llmOptions='{"top_k": 1}')
        tally = llmclient.Tally()
        answer = llm.ask(
            "", "Read two images.", tally, images=[str(one), str(two)],
            numbered=True, options={"temperature": 0}, max_tokens=400)
        assert answer == '["A", "B"]'
        assert len(sent["messages"]) == 1
        assert sent["messages"][0]["role"] == "user"
        content = sent["messages"][0]["content"]
        assert [p["text"] for p in content if p["type"] == "text"] == [
            "Read two images.", "Image 1:", "Image 2:"]
        assert [p["type"] for p in content] == [
            "text", "text", "image_url", "text", "image_url"]
        assert sent["top_k"] == 1
        assert sent["temperature"] == 0
        assert sent["max_tokens"] == 400
        assert (tally.requests, tally.read, tally.tokens) == (1, 120, 11)

    def test_numbered_pictures_anthropic_payload(self, monkeypatch, tmp_path):
        one = tmp_path / "one.png"
        two = tmp_path / "two.png"
        one.write_bytes(b"\x89PNGone")
        two.write_bytes(b"\x89PNGtwo")
        seen = []

        class Stream:
            def __init__(self, **request):
                seen.append(request)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return _Message("end_turn", _Block("text", '["A", "B"]'),
                                input_tokens=90, output_tokens=9)

        module = types.ModuleType("anthropic")
        module.Anthropic = lambda **opts: types.SimpleNamespace(
            beta=types.SimpleNamespace(
                messages=types.SimpleNamespace(stream=lambda **req: Stream(**req))))
        module.APIStatusError = type("APIStatusError", (Exception,), {})
        module.APIConnectionError = type("APIConnectionError", (Exception,), {})
        monkeypatch.setitem(sys.modules, "anthropic", module)

        tally = llmclient.Tally()
        llm = self._llm(llmApi="anthropic")
        answer = llm.ask(
            "", "Read two images.", tally, images=[str(one), str(two)],
            numbered=True, max_tokens=400)
        assert answer == '["A", "B"]'
        assert seen[0]["max_tokens"] == 400
        content = seen[0]["messages"][0]["content"]
        assert [p["text"] for p in content if p["type"] == "text"] == [
            "Read two images.", "Image 1:", "Image 2:"]
        assert [p["type"] for p in content] == [
            "text", "text", "image", "text", "image"]
        assert (tally.requests, tally.read, tally.tokens) == (1, 90, 9)

    def test_ask_pictures_batches_reasks_and_falls_back_one_by_one(
            self, monkeypatch, tmp_path):
        pics = []
        for name in ("a", "b", "c"):
            p = tmp_path / (name + ".png")
            p.write_bytes(b"\x89PNG" + name.encode())
            pics.append(str(p))

        llm = self._llm(llmUrl="http://localhost:8082/v1", llmModel="vision")
        calls = []

        def fake_ask(system, prompt, tally=None, images=(), **kwargs):
            calls.append((prompt, tuple(images), kwargs))
            if len(images) > 1:
                return '["one", "two", "short"]'
            return "full\ntwo lines"

        monkeypatch.setattr(llm, "ask", fake_ask)
        out = llm.ask_pictures(
            "", "BATCH", "ALONE", pics, max_tokens_each=200,
            allow_empty=True, reask=lambda i, t: t == "short")
        assert out == ["one", "two", "full\ntwo lines"]
        assert len(calls) == 2
        assert calls[0][0] == "BATCH" and calls[0][2]["max_tokens"] == 600
        assert calls[1][0] == "ALONE" and calls[1][1] == (pics[2],)

        # Short / invalid array falls back to asking each picture alone.
        calls.clear()

        def bad_batch(system, prompt, tally=None, images=(), **kwargs):
            calls.append(tuple(images))
            if len(images) > 1:
                return '["only one"]'
            return "text:" + os.path.basename(images[0])

        monkeypatch.setattr(llm, "ask", bad_batch)
        out = llm.ask_pictures("", "BATCH", "ALONE", pics, allow_empty=True)
        assert out == ["text:a.png", "text:b.png", "text:c.png"]
        assert len(calls) == 4

    def test_json_objects_come_back_as_their_own_json(self):
        out = llmclient.json_objects(
            '```json\n[{"verdict": "ad"}, {"verdict": "keep", "n": 2}]\n```', 2)
        assert out is not None
        assert [json.loads(item) for item in out] == [
            {"verdict": "ad"}, {"verdict": "keep", "n": 2}]
        assert llmclient.json_objects('[{"a": 1}]', 2) is None
        assert llmclient.json_objects('["a", "b"]', 2) is None
        assert llmclient.json_strings('[{"a": 1}]', 1) is None

    def test_ask_pictures_takes_objects_and_falls_back(self, monkeypatch):
        llm = llmclient.build({"url": "http://localhost:1/v1", "model": "m"}, "m")
        pics = ["a.png", "b.png"]
        answers = iter(['[{"v": "a"}, {"v": "b"}]', '["a", "b"]',
                        '{"v": "alone a"}', '{"v": "alone b"}'])
        monkeypatch.setattr(llm, "ask", lambda *a, **k: next(answers))
        out = llm.ask_pictures("", "BATCH", "ALONE", pics, objects=True)
        assert [json.loads(item) for item in out] == [{"v": "a"}, {"v": "b"}]
        # An array of strings is no answer in objects: each asked alone.
        out = llm.ask_pictures("", "BATCH", "ALONE", pics, objects=True)
        assert out == ['{"v": "alone a"}', '{"v": "alone b"}']

    def test_json_strings_and_stray_thinking_tag(self):
        assert llmclient.json_strings(
            '```json\n["Bon\\ jour.", "Two\\\\nlines"]\n```', 2) \
            == ["Bon jour.", "Two\\nlines"]
        assert llmclient.json_strings('["only one"]', 2) is None
        assert llmclient.json_strings("not json", 1) is None
        assert llmclient._strip_thinking("Hmm.</think>- Oui ?\n- Non.") \
            == "- Oui ?\n- Non."


def test_a_pickled_model_gets_request_slots_of_its_own():
    """Handed to a worker process as part of the run it is started from."""
    llm = llmclient.Llm(api="openai", url="http://127.0.0.1:1", model="m",
                        jobs=2)
    copy = pickle.loads(pickle.dumps(llm))
    assert copy == llm
    assert copy._slots is not None and copy._slots is not llm._slots
    assert copy._slots.acquire(blocking=False)
    assert copy._slots.acquire(blocking=False)
    assert not copy._slots.acquire(blocking=False)


def test_where_files_cannot_be_locked_a_process_keeps_its_own_slots(
        tmp_path, monkeypatch):
    monkeypatch.setenv(llmclient.SLOTS_VARIABLE, str(tmp_path))
    monkeypatch.setattr(llmclient, "_CAN_LOCK", False)
    llm = llmclient.from_environment(dict(_LOCAL, llmJobs="1"))
    assert not isinstance(llm._slot(), llmclient._RunSlot)
    with llm._slot():
        pass


@pytest.mark.parametrize("effort, sent", [
    ("", "medium"), ("none", "low"), ("minimal", "low"), ("low", "low"),
    ("high", "high")])
def test_claude_is_asked_at_its_nearest_effort(effort, sent):
    llm = llmclient.Llm("anthropic", "", "claude-opus-5-5", local=False)
    assert llmproviders._anthropic_effort(llm.at_effort(effort).effort) == sent


@pytest.mark.parametrize("efforts, wanted, sent", [
    (None, "low", "low"),                          # says none: sent as it is
    (("none", "low", "high"), "medium", "high"),   # the least above
    (("none", "low"), "high", "low"),              # else its most
    (("low", "medium"), "none", "low"),
])
def test_a_task_s_effort_is_sent_as_the_nearest_the_model_takes(efforts, wanted, sent):
    said = {"efforts": efforts} if efforts else {}
    llm = llmclient.Llm("openai", "http://127.0.0.1:8080/v1", "m", said=said)
    assert llm.at_effort(wanted).effort == sent


def _lanes_model(jobs: int, **changes) -> llmclient.Llm:
    return replace(llmclient.Llm(url="http://localhost:9/v1", model="m",
                                 name="m", api="openai", jobs=jobs), **changes)


class TestLanes:
    @pytest.fixture(autouse=True)
    def _alone(self, monkeypatch):
        monkeypatch.delenv(runcontext.SHARERS_VARIABLE, raising=False)
        runcontext.forget(runcontext.SHARERS_VARIABLE)
        yield
        runcontext.forget(runcontext.SHARERS_VARIABLE)

    def test_a_model_s_jobs_are_its_lanes(self):
        assert _lanes_model(5).lanes() == 5

    def test_a_hosted_model_without_a_limit_gets_the_hosted_number(self):
        assert _lanes_model(0).lanes() == llmclient.HOSTED_LANES

    def test_one_through_a_harness_told_of_subagents(self):
        harness = llmclient.llmharness.Harness.OPENCODE
        told = _lanes_model(5, harness=harness, shared=(4, "the episodes"))
        assert told.lanes() == 1
        # Told of none, it takes its jobs like any other.
        assert _lanes_model(5, harness=harness).lanes() == 5
        # Each request counts as one lane and one per subagent.
        assert _lanes_model(16, harness=harness, shared=(3, "the runs")).lanes() == 4

    def test_divided_among_the_worker_processes_beside_it(self):
        runcontext.pool_of(3)
        assert _lanes_model(8).lanes() == 2
        # A pool inside that pool divides again, never below one.
        runcontext.pool_of(2)
        assert _lanes_model(8).lanes() == 1

    def test_divided_among_the_threads_it_was_started_among(self):
        seen = []

        def ask(item):
            seen.append(_lanes_model(8).lanes())
            return item

        assert llmclient.at_once([1, 2, 3, 4], ask, 4) == [1, 2, 3, 4]
        assert seen == [2, 2, 2, 2]
        # Back on the caller's thread, the whole of them again.
        assert _lanes_model(8).lanes() == 8


class TestSubagentSlots:
    """A request told of subagents holds a slot for each, of those free."""

    harness = llmclient.llmharness.Harness.OPENCODE

    @pytest.fixture(autouse=True)
    def _alone(self, monkeypatch):
        monkeypatch.delenv(runcontext.SHARERS_VARIABLE, raising=False)
        monkeypatch.delenv(llmclient.SLOTS_VARIABLE, raising=False)
        runcontext.forget(runcontext.SHARERS_VARIABLE)
        yield
        runcontext.forget(runcontext.SHARERS_VARIABLE)

    def _told(self, monkeypatch, jobs: int, subagents: int):
        asked = []
        monkeypatch.setattr(llmclient.llmharness, "ask_counted",
                            lambda harness, model, system, *a, **k:
                            asked.append(system) or llmclient.llmharness.Answer("ok"))
        llm = _lanes_model(jobs, harness=self.harness, harness_model="p/m",
                           shared=(subagents, "the episodes"))
        return llm, asked

    def test_told_of_as_many_as_there_are_slots_free(self, monkeypatch):
        llm, asked = self._told(monkeypatch, 16, 8)
        llm.ask("S", "P")
        assert "up to 8 subagents" in asked[-1]
        # Every slot is given back after.
        assert [llm._slots.acquire(blocking=False) for _ in range(16)] == [True] * 16

    def test_fewer_where_other_requests_hold_slots(self, monkeypatch):
        llm, asked = self._told(monkeypatch, 6, 8)
        assert llm._slots is not None
        llm._slots.acquire()
        llm._slots.acquire()
        llm.ask("S", "P")
        # Six slots, two held elsewhere, one for the request itself.
        assert "up to 3 subagents" in asked[-1]
        llm._slots.acquire()
        llm.ask("S", "P")
        assert "up to 2 subagents" in asked[-1]
        llm._slots.acquire()
        llm.ask("S", "P")
        # One to spare is not worth telling of.
        assert "subagent" not in asked[-1]

    def test_within_the_step_s_share(self, monkeypatch):
        runcontext.pool_of(2)
        llm, asked = self._told(monkeypatch, 16, 8)
        llm.ask("S", "P")
        assert "up to 7 subagents" in asked[-1]

    def test_a_model_without_a_limit_is_told_of_them_all(self, monkeypatch):
        llm, asked = self._told(monkeypatch, 0, 8)
        llm.ask("S", "P")
        assert "up to 8 subagents" in asked[-1]

    @pytest.mark.skipif(not llmclient._CAN_LOCK, reason="no fcntl on this platform")
    def test_slots_kept_in_files_count_them_too(self, tmp_path, monkeypatch):
        monkeypatch.setenv(llmclient.SLOTS_VARIABLE, str(tmp_path))
        llm, asked = self._told(monkeypatch, 5, 8)
        other = replace(llm, shared=(0, ""))
        with other._slot(), llm._slots_for(8) as subagents:
            # Five slots, one held elsewhere, one for the request.
            assert subagents == 3
            with llmclient.time_limit(0.3), \
                    pytest.raises(llmclient.OutOfTimeError), other._slot():
                pass
        # All of them given back.
        with llm._slots_for(8) as subagents:
            assert subagents == 4


class TestAtOnce:
    def test_answers_in_order_and_at_once(self):
        both = threading.Barrier(2, timeout=5)

        def ask(batch):
            both.wait()
            return sum(batch)

        assert llmclient.at_once([[1, 2], [3]], ask, 2) == [3, 3]

    def test_one_lane_asks_one_after_the_other(self):
        seen: list[int] = []
        assert llmclient.at_once(
            [[1], [2]], lambda b: seen.append(b[0]) or b[0], 1) == [1, 2]
        assert seen == [1, 2]

    @pytest.mark.parametrize("lanes", [1, 2])
    def test_the_time_limit_holds_however_many_go_at_once(self, lanes):
        with llmclient.time_limit(60):
            until = llmclient._deadline()
            assert llmclient.at_once(
                [1, 2], lambda _item: llmclient._deadline(), lanes) \
                == [until, until]
        assert llmclient.at_once(
            [1, 2], lambda _item: llmclient._deadline(), lanes) == [None, None]


class TestAGroupOfPictures:
    """What a group is asked again as when its request fails."""

    def _llm(self, monkeypatch, *outcomes):
        llm = llmclient.from_environment(
            {"llmUrl": "http://localhost:8082/v1", "llmModel": "vision"})
        left = list(outcomes)
        asked: list = []

        def ask(_system, _prompt, _tally=None, *, images=(), **_settings):
            asked.append(len(images))
            outcome = left.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(llm, "ask", ask)
        return llm, asked

    def test_a_server_that_cannot_be_asked_is_not_asked_picture_by_picture(
            self, monkeypatch):
        llm, asked = self._llm(monkeypatch,
                               llmrequest._UnavailableError("refused"))
        with pytest.raises(llmclient.LlmError, match="refused"):
            llm.ask_pictures("S", "B", "A", ["1.jpg", "2.jpg", "3.jpg"])
        assert asked == [3]

    def test_the_pictures_answered_before_it_went_are_kept(self, monkeypatch):
        llm, asked = self._llm(monkeypatch, "not an array", "one",
                               llmrequest._UnavailableError("refused"))
        assert llm.ask_pictures("S", "B", "A", ["1.jpg", "2.jpg", "3.jpg"]) \
            == ["one", None, None]
        assert asked == [3, 1, 1]

    def test_a_group_too_much_for_the_model_is_asked_one_by_one(
            self, monkeypatch):
        llm, asked = self._llm(monkeypatch, llmclient.LlmError("too long"),
                               "one", "two")
        assert llm.ask_pictures("S", "B", "A", ["1.jpg", "2.jpg"]) \
            == ["one", "two"]
        assert asked == [2, 1, 1]


class TestHarnessTimeout:
    """A harness session that ran out of time is not started over."""

    def _asked(self, monkeypatch, error: Exception) -> list:
        calls: list = []

        def session(*_a, **_k):
            calls.append(1)
            raise error

        monkeypatch.setattr(llmclient.llmharness, "ask_counted", session)
        monkeypatch.setattr(llmclient, "RETRY_WAIT_SECONDS", 0)
        llm = _lanes_model(1, harness=llmclient.llmharness.Harness.OPENCODE,
                           harness_model="p/m")
        with pytest.raises(llmclient.LlmError, match="broke|within"):
            llm.ask("S", "P")
        return calls

    def test_a_timed_out_session_is_asked_once(self, monkeypatch):
        calls = self._asked(monkeypatch, llmclient.llmharness.HarnessTimeout(
            "opencode did not answer within 900 seconds"))
        assert len(calls) == 1

    def test_another_failure_is_still_asked_again(self, monkeypatch):
        calls = self._asked(monkeypatch,
                            llmclient.llmharness.HarnessError("it broke"))
        assert len(calls) == llmclient.retry_count() + 1


class TestItsTurnOnTheGpu:
    """One request to a model on this machine's card is one turn on it."""

    @pytest.fixture
    def asked(self, monkeypatch):
        from medialib.lib import gpu, modelserver
        seen: list = []
        monkeypatch.setattr(
            llmclient.Llm, "_ask_once",
            lambda self, *a, **k: seen.append(gpu.held(gpu.MODEL)) or ("yes", 1))
        monkeypatch.setattr(modelserver, "note_asked",
                            lambda url, model: seen.append(url))
        return seen

    def test_a_request_holds_it_and_lets_it_go(self, asked):
        from medialib.lib import gpu
        llm = llmclient.Llm(api="openai", url="http://localhost:1/v1", model="m")
        assert llm.ask("s", "p") == "yes"
        assert asked == ["http://localhost:1/v1", True]
        assert not gpu.held(gpu.MODEL)

    @pytest.mark.parametrize("url", ["https://8.8.8.8/v1",
                                     "http://192.168.1.20:11434/v1"])
    def test_a_model_on_another_machine_takes_none(self, asked, url):
        llmclient.Llm(api="openai", url=url, model="m").ask("s", "p")
        assert asked == [False]

    def test_waiting_for_it_is_not_the_steps_time(self, asked, monkeypatch):
        from medialib.lib import gpu
        monkeypatch.setattr(gpu, "_card", [32000])
        monkeypatch.setattr(gpu, "POLL_SECONDS", 0.01)
        holding = threading.Event()

        def whisper():
            with gpu.claim(gpu.WHISPER):
                holding.set()
                time.sleep(0.6)
        thread = threading.Thread(target=whisper)
        thread.start()
        holding.wait(5)
        with llmrequest.time_limit(5):
            before = llmrequest._deadline()
            llmclient.Llm(api="openai", url="http://localhost:1/v1",
                          model="m").ask("s", "p")
            assert llmrequest._deadline() - before > 0.3
        thread.join()

    def test_an_interrupted_wait_is_the_runs_end(self, asked, monkeypatch):
        from medialib.lib import gpu
        monkeypatch.setattr(gpu, "_card", [32000])
        monkeypatch.setattr(gpu, "_may_start", lambda *a: False)
        runcontext.note_interrupted()
        with pytest.raises(llmrequest.RunInterruptedError):
            llmclient.Llm(api="openai", url="http://localhost:1/v1",
                          model="m").ask("s", "p")
        assert asked == []

    def test_a_server_stopped_for_whisper_is_brought_back_first(
            self, asked, monkeypatch):
        from medialib.lib import gpu, modelserver
        url = "http://localhost:1/v1"
        gpu.keep_record("evicted." + modelserver._digest(modelserver.root(url)),
                        {"wanted": False})

        def bring_up(server, log, until=None):
            assert not gpu.held(gpu.MODEL)
            asked.append("brought up")
            modelserver._back_up(server.url)
            return True
        monkeypatch.setattr(modelserver.Server, "bring_up", bring_up)
        llmclient.Llm(api="openai", url=url, model="m").ask("s", "p")
        assert asked == ["brought up", url, True]
