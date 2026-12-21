# ruff: noqa: E501
"""Tests for asking a model through an agent harness - medialib.lib.llmharness.

A stub ``opencode`` stands in for the real one: ``run`` records its argument
list and the task file it was given and answers in opencode's JSON events;
``session delete`` records the id it is asked to delete. What is pinned: the
request reaches the harness whole, the last message's text is the answer, the
session is deleted whether the answer came, failed or timed out, and a model
must be named before a harness is used.
"""

import json
import os

import pytest

from medialib.lib import llmclient, llmharness, webqueue

pytestmark = pytest.mark.stubbed

_STUB = r"""#!/bin/sh
log="$STUB_LOG"
if [ "$1" = session ] && [ "$2" = export ]; then
  echo "export $3" >> "$log"
  [ -n "$STUB_NO_EXPORT" ] && exit 1
  echo "{\"info\": {\"id\": \"$3\"}, \"key\": \"$ANTHROPIC_API_KEY\"}"
  exit 0
fi
if [ "$1" = session ]; then
  echo "delete $3" >> "$log"
  exit "${STUB_DELETE_STATUS:-0}"
fi
echo "run $*" >> "$log"
[ -f opencode.json ] && cp opencode.json "$STUB_LOG.config"
args="$*"

while [ $# -gt 0 ]; do
  [ "$1" = --file ] && cp "$2" "$STUB_LOG.task"
  shift
done
case "$STUB_MODE" in
  fail) echo '{"type":"step_start","sessionID":"ses_1"}'; echo boom >&2; exit 3;;
  hang) echo '{"type":"step_start","sessionID":"ses_1"}'; sleep 30;;
  empty) echo '{"type":"step_start","sessionID":"ses_1"}'; exit 0;;
  refused) echo '{"type":"step_start","sessionID":"ses_1"}'
    echo '{"type":"error","sessionID":"ses_1","error":{"type":"provider.transport","message":"ECONNREFUSED: Unable to connect."}}'
    exit 1;;
  full) echo '{"type":"step_start","sessionID":"ses_1"}'
    echo '{"type":"error","sessionID":"ses_1","error":{"type":"provider.rate-limit","message":"inference request queue is full","status":429}}'
    exit 1;;
  novariant) case "$args" in *"#"*)
      echo '{"type":"error","sessionID":"ses_0","error":{"type":"provider.no-route","message":"Variant unavailable for ninfer/qwen: none"}}'
      exit 1;; esac;;
  broken) echo '{"type":"step_start","sessionID":"ses_1"}'
    echo '{"type":"error","sessionID":"ses_1","error":{"type":"tool","message":"the tool broke"}}'
    exit 1;;
esac
echo '{"type":"text","sessionID":"ses_1","part":{"messageID":"m1","type":"text","text":"let me search"}}'
echo '{"type":"tool_use","sessionID":"ses_1","part":{"messageID":"m1","type":"tool","tool":"webfetch","state":{"status":"completed","input":{"url":"https://www.films.example/page"}}}}'
echo '{"type":"step_finish","sessionID":"ses_1","part":{"messageID":"m1","type":"step-finish","tokens":{"input":100,"output":20,"reasoning":5,"cache":{"read":50,"write":0}}}}'
echo '{"type":"text","sessionID":"ses_1","part":{"messageID":"m2","type":"text","text":"{\"chapters\": "}}'
echo '{"type":"text","sessionID":"ses_1","part":{"messageID":"m2","type":"text","text":"[]}"}}'
echo '{"type":"step_finish","sessionID":"ses_1","part":{"messageID":"m2","type":"step-finish","tokens":{"input":30,"output":10,"reasoning":0,"cache":{"read":150,"write":0}}}}'
"""


@pytest.fixture()
def opencode(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "opencode"
    stub.write_text(_STUB)
    os.chmod(str(stub), 0o755)
    log = tmp_path / "log"
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("STUB_LOG", str(log))
    monkeypatch.delenv("STUB_MODE", raising=False)
    monkeypatch.delenv("STUB_DELETE_STATUS", raising=False)
    monkeypatch.delenv("STUB_NO_EXPORT", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    class Stub:
        def lines(self):
            return log.read_text().splitlines() if log.exists() else []

        def task(self):
            return open(str(log) + ".task", encoding="utf-8").read()
    return Stub()


def _ask(timeout=20, model="ninfer/qwen", effort=""):
    return llmharness.ask(llmharness.Harness.OPENCODE, model, "SYSTEM",
                          "PROMPT", timeout, effort=effort)


def _model_asked(line):
    argv = line.split()
    return argv[argv.index("--model") + 1]


class TestAsking:
    def test_the_last_message_is_the_answer_and_the_session_is_deleted(self, opencode):
        assert _ask() == '{"chapters": []}'
        run, export, delete = opencode.lines()
        assert "--model ninfer/qwen" in run and "--archived" in run
        assert (export, delete) == ("export ses_1", "delete ses_1")

    def test_the_task_file_is_given_by_absolute_path(self, opencode):
        # opencode's background service resolves a relative one against its own
        # directory, and finds nothing.
        _ask()
        argv = opencode.lines()[0].split()
        assert argv[argv.index("--file") + 1].startswith("/")

    def test_the_whole_request_is_in_the_task_file(self, opencode):
        _ask()
        assert "SYSTEM" in opencode.task() and "PROMPT" in opencode.task()

    def test_the_session_may_only_search_and_fetch_the_web(self, opencode,
                                                            tmp_path):
        # Given a shell, a lookup searches the disk and unpacks the file it was
        # told about instead of looking it up.
        _ask()
        config = json.loads((tmp_path / "log.config").read_text())
        assert config["permission"] == {"*": "deny", "websearch": "allow",
                                        "webfetch": "allow"}

    def test_the_session_runs_as_its_own_web_only_agent(self, opencode,
                                                       tmp_path):
        # opencode adds every config file's rules, the user's global one
        # included, to every agent, and an agent's own rules after them: only
        # rules naming this agent come last, so a user's agent rules cannot
        # give it a shell.
        _ask()
        argv = opencode.lines()[0].split()
        assert argv[argv.index("--agent") + 1] == llmharness.LOOKUP_AGENT
        agents = json.loads((tmp_path / "log.config").read_text())["agent"]
        assert list(agents) == [llmharness.LOOKUP_AGENT]
        assert agents[llmharness.LOOKUP_AGENT]["permission"] == {
            "*": "deny", "websearch": "allow", "webfetch": "allow"}

    def test_a_step_limit_is_the_models_for_this_session(self, opencode,
                                                         tmp_path):
        llmharness.ask(llmharness.Harness.OPENCODE, "router/lab/qwen",
                       "SYSTEM", "PROMPT", 20, effort="low", step_tokens=5000)
        config = json.loads((tmp_path / "log.config").read_text())
        assert config["provider"] == {"router": {"models": {
            "lab/qwen": {"limit": {"output": 5000}}}}}

    def test_without_one_the_harness_keeps_its_own(self, opencode, tmp_path):
        _ask()
        config = json.loads((tmp_path / "log.config").read_text())
        assert "provider" not in config

    @pytest.mark.parametrize("url,context,expected", [
        ("http://localhost:8080/v1", "200000", llmharness.STEP_TOKENS),
        ("http://localhost:8080/v1", "32000", 8000),
        # A hosted API may refuse a limit above its model's own.
        ("https://8.8.8.8/v1", "200000", 0),
    ])
    def test_only_a_local_model_is_limited(self, url, context, expected):
        llm = llmclient.from_environment({
            "llmUrl": url, "llmModel": "qwen", "llmContext": context,
            "llmHarness": "opencode", "llmHarnessModel": "ninfer/qwen"})
        assert llm._step_tokens() == expected

    def test_a_site_left_alone_is_closed_to_a_session(self, opencode,
                                                      tmp_path):
        webqueue.complained("https://a.example/page", 500)
        webqueue.complained(llmharness.SEARCH_SITE, 500)
        _ask()
        config = json.loads((tmp_path / "log.config").read_text())
        rules = config["agent"][llmharness.LOOKUP_AGENT]["permission"]
        assert rules == config["permission"]
        assert rules["websearch"] == "deny"
        assert list(rules["webfetch"].items())[0] == ("*", "allow")
        assert rules["webfetch"]["*://a.example/*"] == "deny"
        assert rules["webfetch"]["*://www.a.example/*"] == "deny"
        assert "Closed now: a.example." in opencode.task()
        assert "The web search is closed now" in opencode.task()

    def test_every_session_is_told_to_leave_a_complaining_site(self, opencode):
        _ask()
        assert llmharness.WEB_MANNERS in opencode.task()
        assert "Closed now" not in opencode.task()

    def test_a_complaint_closes_the_site_to_the_running_session(self,
                                                                tmp_path):
        session = llmharness._Session(str(tmp_path), False, "ninfer/qwen", 0)

        def tool(name, given, error=""):
            state = {"status": "error" if error else "completed",
                     "input": given, "error": error}
            session.hear(json.dumps({"type": "tool_use", "part": {
                "tool": name, "state": state}}).encode())
            return json.loads((tmp_path / "opencode.json").read_text()
                              )["permission"]

        page = {"url": "https://www.a.example/x"}
        assert tool("webfetch", page) == llmharness._WEB_ONLY
        rules = tool("webfetch", page, "StatusCode: non 2xx status code "
                                       "(429 GET https://www.a.example/x)")
        assert rules["webfetch"]["*://a.example/*"] == "deny"
        assert rules["websearch"] == "allow"
        rules = tool("websearch", {"query": "x"},
                     "Web search rate limited (HTTP 429)")
        assert rules["websearch"] == "deny"
        rested = webqueue.resting()
        # A page that is not there is no complaint, nor is the session's own
        # refusal, which no site was asked for.
        tool("webfetch", {"url": "https://b.example/"},
             "StatusCode: non 2xx status code (404 GET https://b.example/)")
        tool("webfetch", page, "Permission denied: webfetch")
        assert set(webqueue.resting()) == set(rested) \
            == {"a.example", llmharness.SEARCH_SITE}

    def test_told_of_subagents_it_may_start_only_the_web_only_helper(
            self, opencode, tmp_path):
        # opencode starts a subagent through its task tool, which "*": "deny"
        # denies: a model told of subagents could not start one.
        llmharness.ask(llmharness.Harness.OPENCODE, "ninfer/qwen", "SYSTEM",
                       "PROMPT", 20, subagents=True)
        agents = json.loads((tmp_path / "log.config").read_text())["agent"]
        lookup = agents[llmharness.LOOKUP_AGENT]["permission"]
        # The last rule that matches wins, so the allow comes after the deny.
        assert list(lookup) == ["*", "websearch", "webfetch", "task"]
        assert lookup["task"] == {"*": "deny", llmharness.LOOKUP_HELPER: "allow"}
        helper = agents[llmharness.LOOKUP_HELPER]
        assert helper["mode"] == "subagent"
        assert helper["permission"] == {"*": "deny", "websearch": "allow",
                                        "webfetch": "allow"}

    def test_a_page_the_model_fetched_is_recorded_in_the_request_queue(
            self, opencode):
        # Told nothing of the queue, the model still leaves its fetches there,
        # so the code's next request to the site waits out the gap.
        _ask()
        assert webqueue.Pacer(5.0).ready_in("https://films.example/") > 4.0
        assert webqueue.Pacer(5.0).ready_in("https://other.example/") == 0.0

    def test_no_directory_is_left_behind(self, opencode, tmp_path):
        _ask()
        assert not [entry for entry in os.listdir(tmp_path)
                    if entry.startswith("llmharness.")]

    def test_a_failure_still_deletes_the_session(self, opencode, monkeypatch):
        monkeypatch.setenv("STUB_MODE", "fail")
        with pytest.raises(llmharness.HarnessError, match="boom"):
            _ask()
        assert opencode.lines()[-1] == "delete ses_1"

    def test_a_timeout_still_deletes_the_session(self, opencode, monkeypatch):
        monkeypatch.setenv("STUB_MODE", "hang")
        with pytest.raises(llmharness.HarnessTimeout, match="did not answer"):
            _ask(timeout=1)
        assert opencode.lines()[-1] == "delete ses_1"

    @pytest.mark.parametrize("mode,said", [("refused", "ECONNREFUSED"),
                                           ("full", "queue is full")])
    def test_a_server_that_refused_the_session_is_named_unavailable(
            self, opencode, monkeypatch, mode, said):
        monkeypatch.setenv("STUB_MODE", mode)
        with pytest.raises(llmharness.HarnessUnavailable, match=said):
            _ask()
        assert opencode.lines()[-1] == "delete ses_1"

    def test_any_other_error_the_session_names_is_said(self, opencode, monkeypatch):
        monkeypatch.setenv("STUB_MODE", "broken")
        with pytest.raises(llmharness.HarnessError, match="the tool broke") as raised:
            _ask()
        assert not isinstance(raised.value, llmharness.HarnessUnavailable)

    def test_no_text_is_no_answer(self, opencode, monkeypatch):
        monkeypatch.setenv("STUB_MODE", "empty")
        with pytest.raises(llmharness.HarnessError, match="no text"):
            _ask()

    def test_a_delete_that_fails_is_said_not_raised(self, opencode, monkeypatch,
                                                    capsys):
        monkeypatch.setenv("STUB_DELETE_STATUS", "1")
        assert _ask()
        assert "Could not delete" in capsys.readouterr().err


class TestEffort:
    """The task's effort reaches the model as the harness's variant of it."""

    def test_the_effort_is_the_models_variant(self, opencode):
        _ask(effort="high")
        assert _model_asked(opencode.lines()[0]) == "ninfer/qwen#high"

    def test_no_effort_asks_the_model_as_it_is(self, opencode):
        _ask()
        assert _model_asked(opencode.lines()[0]) == "ninfer/qwen"

    def test_a_variant_the_user_named_is_kept(self, opencode):
        _ask(model="ninfer/qwen#fast", effort="high")
        assert _model_asked(opencode.lines()[0]) == "ninfer/qwen#fast"

    def test_a_missing_variant_is_asked_at_the_default_and_said_once(
            self, opencode, monkeypatch, capsys):
        monkeypatch.setenv("STUB_MODE", "novariant")
        monkeypatch.setattr(llmharness, "_MISSING", set())
        assert _ask(effort="none") == '{"chapters": []}'
        assert _ask(effort="none") == '{"chapters": []}'
        runs = [line for line in opencode.lines() if line.startswith("run ")]
        assert [_model_asked(run) for run in runs] == [
            "ninfer/qwen#none", "ninfer/qwen"] * 2
        said = capsys.readouterr().err
        assert said.count("no 'none' variant") == 1
        assert '"variants": {"none": {"reasoningEffort": "none"}}' in said
        # The failed session is cleared away like any other.
        assert "delete ses_0" in opencode.lines()

    def test_a_missing_variant_with_no_effort_asked_is_an_error(
            self, opencode, monkeypatch):
        monkeypatch.setenv("STUB_MODE", "novariant")
        with pytest.raises(llmharness.HarnessError, match="Variant unavailable"):
            _ask(model="ninfer/qwen#none")


class TestTheSetting:
    def test_names_are_parsed_in_order(self):
        assert llmharness.parse(" OpenCode, ,opencode") == (llmharness.Harness.OPENCODE,)
        assert llmharness.parse("") == ()

    def test_an_unknown_name_is_refused(self):
        with pytest.raises(llmharness.HarnessError, match="takes opencode"):
            llmharness.parse("emacs")

    def test_a_model_is_required(self):
        with pytest.raises(llmclient.LlmError, match="llmHarnessModel"):
            llmclient.from_environment({
                "llmUrl": "http://localhost:8080/v1",
                "llmHarness": "opencode"})


class TestThroughTheModel:
    def _llm(self):
        return llmclient.from_environment({
            "llmUrl": "http://localhost:8080/v1",
            "llmHarness": "opencode",
            "llmHarnessModel": "ninfer/qwen"})

    def test_instructions_go_through_the_harness(self, opencode):
        llm = self._llm()
        following = llm.following("check the names online")
        assert following.harness is llmharness.Harness.OPENCODE
        assert following.ask("s", "p") == '{"chapters": []}'
        assert "through opencode" in following.describe()

    def test_a_model_told_of_subagents_may_start_them(self, opencode, tmp_path):
        llm = llmclient.from_environment({
            "llmUrl": "http://localhost:8080/v1",
            "llmHarness": "opencode",
            "llmHarnessModel": "ninfer/qwen",
            # Each subagent holds one of the model's jobs, so there must be
            # lanes to spare for the request to be told of any.
            "llmJobs": "8",
            "llmSubagents": "4"}).following("check").sharing(8, "the episodes")
        llm.ask("s", "p")
        assert llmharness.LOOKUP_HELPER in opencode.task()
        agents = json.loads((tmp_path / "log.config").read_text())["agent"]
        assert llmharness.LOOKUP_HELPER in agents

    def test_a_model_told_nothing_of_subagents_may_not(self, opencode, tmp_path):
        self._llm().following("check").ask("s", "p")
        agents = json.loads((tmp_path / "log.config").read_text())["agent"]
        assert "task" not in agents[llmharness.LOOKUP_AGENT]["permission"]

    def test_the_tasks_effort_is_sent_and_said(self, opencode):
        llm = self._llm().following("check the names online").at_effort("low")
        llm.ask("s", "p")
        assert _model_asked(opencode.lines()[0]) == "ninfer/qwen#low"
        assert "reasoning at low effort" in llm.describe()
        assert "asking ninfer/qwen#low" in llm.describe()

    def test_a_variant_in_the_setting_is_said_instead_of_the_effort(self, opencode):
        llm = llmclient.from_environment({
            "llmUrl": "http://localhost:8080/v1",
            "llmHarness": "opencode",
            "llmHarnessModel": "ninfer/qwen#fast"}).following("check")
        assert "reasoning at" not in llm.describe()
        assert "asking ninfer/qwen#fast" in llm.describe()

    def test_without_instructions_the_server_is_asked_alone(self, opencode):
        assert self._llm().following("  ").harness is None

    def test_claude_searches_by_itself(self, opencode):
        llm = llmclient.from_environment({
            "llmApi": "anthropic", "llmHarness": "opencode",
            "llmHarnessModel": "x"})
        assert llm.following("check").harness is None

    def test_json_in_the_answer_is_readable(self, opencode):
        assert llmclient.longest_json(_ask()) == {"chapters": []}
        assert json.loads(_ask()) == {"chapters": []}

    def test_the_sessions_tokens_are_counted(self, opencode):
        tally = llmclient.Tally()
        self._llm().following("check").ask("s", "p", tally)
        assert (tally.counted, tally.tokens, tally.read) == (1, 35, 330)


def _events(*steps):
    return "\n".join(json.dumps({"type": "step_finish", "part": {"tokens": tokens}})
                     for tokens in steps).encode()


class TestTokens:
    def test_every_steps_writing_and_reasoning_is_added_up(self):
        output = _events(
            {"input": 100, "output": 20, "reasoning": 5, "cache": {"read": 50, "write": 7}},
            {"input": 30, "output": 10, "reasoning": 0, "cache": {"read": 150, "write": 0}})
        assert llmharness._opencode_tokens(output) == (35, 337)

    def test_a_session_whose_steps_say_nothing_is_uncounted(self):
        output = b'{"type":"text","part":{"text":"hi"}}\nnot json\n'
        assert llmharness._opencode_tokens(output) == (None, None)

    def test_a_step_without_a_cache_still_counts(self):
        assert llmharness._opencode_tokens(_events({"input": 4, "output": 2})) == (2, 4)

    def test_the_answer_carries_its_counts(self, opencode):
        answer = llmharness.ask_counted(llmharness.Harness.OPENCODE, "ninfer/qwen",
                                        "SYSTEM", "PROMPT", 20)
        assert answer == ('{"chapters": []}', 35, 330)


class TestTheLog:
    def test_the_session_is_kept_in_the_runs_folder_before_it_is_deleted(
            self, opencode):
        _ask()
        assert opencode.lines()[-2:] == ["export ses_1", "delete ses_1"]
        folder = llmharness.session_dir()
        assert os.path.dirname(folder).endswith(os.path.join("logs", "llm"))
        (name,) = os.listdir(folder)
        assert name.endswith("-opencode-ses_1.json")
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            assert json.load(handle)["info"]["id"] == "ses_1"

    def test_the_folder_is_named_like_the_runs_other_logs(self, opencode):
        from medialib.lib import errorlog
        stem = os.path.splitext(os.path.basename(errorlog.current_file()))[0]
        assert os.path.basename(llmharness.session_dir()) == stem

    def test_secrets_are_starred_out(self, opencode, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-0123456789abcdef0123")
        _ask()
        folder = llmharness.session_dir()
        (name,) = os.listdir(folder)
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            assert "sk-ant-0123456789abcdef0123" not in handle.read()

    def test_an_export_that_fails_still_deletes_the_session(self, opencode,
                                                            monkeypatch):
        monkeypatch.setenv("STUB_NO_EXPORT", "1")
        assert _ask()
        assert opencode.lines()[-1] == "delete ses_1"
        assert not os.path.isdir(llmharness.session_dir())


class TestSearching:
    """A model asked to look something up: Claude searches itself, a server
    behind the openai protocol only through a harness."""

    def test_claude_searches(self):
        llm = llmclient.from_environment({"llmApi": "anthropic"})
        found = llm.searching("cover")
        assert found is not None and found.search and found.purpose == "cover"
        assert found.effort == llmclient.THOROUGH_EFFORT

    def test_a_server_without_a_harness_cannot(self):
        llm = llmclient.from_environment({"llmUrl": "http://localhost:8080/v1"})
        assert llm.searching("cover") is None

    def test_a_server_with_a_harness_searches_through_it(self, opencode):
        llm = llmclient.from_environment({
            "llmUrl": "http://localhost:8080/v1",
            "llmHarness": "opencode", "llmHarnessModel": "ninfer/qwen"})
        found = llm.searching("cover")
        assert found is not None and found.harness is llmharness.Harness.OPENCODE
        found.ask("SYSTEM", "PROMPT")
        assert "--title medialib cover request" in opencode.lines()[0]
