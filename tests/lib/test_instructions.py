"""Tests for medialib.lib.instructions - the user's own instructions (-P), from
the command line to the request.

What is pinned here: the text reaches the run, its workers and its child
commands as it was typed; a task is given it only where its entry says what it
may steer; and the help pages and docs/models.md say what the code does.
"""

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from medialib import commands
from medialib.lib import (
    clioptions,
    instructions,
    llmroster,
    runcontext,
    workerpool,
)

ROOT = Path(commands.__file__).resolve().parent.parent
TASKS = list(llmroster.TASKS.values())

# Everything a prompt built with % or .format would trip over.
ODD = 'Name\n\n100% of "them" {title} %s \'é\' — 東京'

# The commands that take -P, by the module that declares it.
TAKES = ("generate_chapters", "convert_audio", "convert_video", "ytdlp",
         "ingest_movies", "ingest_series", "convert_comics", "concat_audio",
         "convert_and_concat", "transcribe_audio", "find_covers",
         "read_library", "ocr_documents", "ingest_books", "ingest_papers")


def _spec(module):
    found = __import__("medialib.cli." + module, fromlist=["spec"])
    return found.spec(module.replace("_", "-"))


def _settle(*argv):
    result = clioptions.parse(_spec("generate_chapters"), list(argv))
    clioptions.settle_verbosity(result)
    return result


@pytest.mark.pure
class TestTheText:
    def test_it_is_settled_for_the_run_as_it_was_typed(self):
        _settle("-P", "  %s\n" % ODD, "in", "out")
        assert instructions.given() == ODD
        assert os.environ[runcontext.INSTRUCTIONS_VARIABLE] == ODD

    def test_a_parent_s_text_stands_where_none_is_typed(self, monkeypatch):
        monkeypatch.setenv(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        _settle("in", "out")
        assert instructions.given() == ODD

    def test_and_gives_way_where_one_is(self, monkeypatch):
        monkeypatch.setenv(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        _settle("-P", "", "in", "out")
        assert instructions.given() == ""

    def test_there_is_none_by_default(self):
        _settle("in", "out")
        assert instructions.given() == ""

    @pytest.mark.parametrize("module", TAKES)
    def test_every_command_takes_it_by_one_name(self, module):
        assert (dict(clioptions.var_pairs(_spec(module)))["P"]
                == "instructions")


def _worker(answer: str) -> None:
    Path(answer).write_text(
        instructions.section(llmroster.CHAPTERS_INSTRUCTED) + "|"
        + instructions.section(llmroster.COMIC_PAGE_CHECK), encoding="utf-8")


@pytest.mark.fs
class TestHandedDown:
    """Told apart by a task that takes the text and one that does not."""

    def test_to_a_worker_started_before_it_was_settled(self, tmp_path):
        workerpool.start_worker(_worker, (str(tmp_path / "early"),),
                                "early").join()
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        workerpool.start_worker(_worker, (str(tmp_path / "late"),),
                                "late").join()
        assert (tmp_path / "early").read_text(encoding="utf-8") == "|"
        taken, not_taken = (tmp_path / "late").read_text(
            encoding="utf-8").rsplit("|", 1)
        assert ODD in taken and not_taken == ""

    def test_to_a_child_command(self, tmp_path):
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        subprocess.run(
            [sys.executable, "-c", "import sys\n"
             "from tests.lib.test_instructions import _worker\n"
             "_worker(sys.argv[1])", str(tmp_path / "child")],
            check=True, cwd=ROOT)
        taken, not_taken = (tmp_path / "child").read_text(
            encoding="utf-8").rsplit("|", 1)
        assert ODD in taken and not_taken == ""


@pytest.mark.pure
class TestTheParagraph:
    @pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
    def test_only_a_task_that_says_what_they_steer_is_given_them(self, task):
        assert instructions.section(task) == ""
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        said = instructions.section(task)
        if task.instructed:
            assert ODD in said and task.instructed in said
        else:
            assert said == ""

    def test_it_follows_a_finished_prompt(self):
        task = llmroster.CONTENTS_SEARCH
        assert instructions.after("100% {of} it", task) == "100% {of} it"
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        assert (instructions.after("100% {of} it", task)
                == "100% {of} it\n\n" + instructions.section(task))

    def test_one_request_that_does_two_things_is_told_of_both(self):
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        said = instructions.after("Look.", llmroster.COMIC_CHAPTERS, "Mind this.",
                                  (llmroster.COMIC_ADS,))
        assert "%s and %s" % (llmroster.COMIC_CHAPTERS.instructed,
                              llmroster.COMIC_ADS.instructed) in said
        assert said.startswith("Look.") and said.endswith("Mind this.")

    def test_the_start_of_a_run_says_what_they_are_used_for(self):
        said = []
        tasks = [llmroster.CHAPTERS, llmroster.CHAPTERS_INSTRUCTED,
                 llmroster.COMIC_PAGE_CHECK]
        instructions.announce(tasks, said.append)
        assert said == []
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
        instructions.announce([llmroster.COMIC_PAGE_CHECK], said.append)
        assert said == []
        instructions.announce(tasks, said.append)
        assert said == ["Instructions (-P) are used for: "
                        + llmroster.CHAPTERS.instructed]


@pytest.mark.pure
class TestTheRefusal:
    def test_it_names_what_is_missing(self, capsys):
        spec = _spec("generate_chapters")
        result = clioptions.parse(spec, ["-P", "x", "in", "out"])
        assert clioptions.refuse_instructions(spec, result, False, "needs -A")
        assert "-P (your own instructions for the model) needs -A.\n" in \
            capsys.readouterr().err

    def test_nothing_is_refused_where_they_are_used_or_not_typed(
            self, capsys, monkeypatch):
        spec = _spec("generate_chapters")
        typed = clioptions.parse(spec, ["-P", "x", "in", "out"])
        assert not clioptions.refuse_instructions(spec, typed, True, "")
        monkeypatch.setenv(runcontext.INSTRUCTIONS_VARIABLE, "a parent's")
        plain = clioptions.parse(spec, ["in", "out"])
        assert not clioptions.refuse_instructions(spec, plain, False, "")
        assert capsys.readouterr().err == ""


@pytest.mark.fs
@pytest.mark.parametrize("module", ["concat_audio", "convert_and_concat",
                                    "find_covers", "read_library"])
def test_a_command_refuses_them_without_a_model(module, tmp_path, capsys):
    command = importlib.import_module("medialib.cli." + module)
    out = tmp_path / "out"
    assert command.main(["-P", "x", str(tmp_path), str(out)]) == 1
    assert "needs -A" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.fs
@pytest.mark.parametrize("typed", [["-A"], ["-d"], []])
def test_naming_speakers_needs_a_model_and_speakers(typed, tmp_path, capsys,
                                                    monkeypatch):
    command = importlib.import_module("medialib.cli.transcribe_audio")
    monkeypatch.setattr(command.whisper, "diarize_token", lambda: "a token")
    out = tmp_path / "out"
    assert command.main([*typed, "-P", "x", str(tmp_path), str(out)]) == 1
    assert "needs -A and -d" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.pure
class TestWhatIsWritten:
    def test_the_table_of_tasks_has_what_they_steer(self):
        page = (ROOT / "docs" / "models.md").read_text(encoding="utf-8")
        table = page.split("\n## Tasks\n\n", 1)[1].split("\n\n", 1)[0]
        rows = [[cell.strip() for cell in line.strip("|").split(" | ")]
                for line in table.splitlines()]
        assert rows[0][-1] == "`-P` steers"
        written = {re.match(r"`([^`]+)`", row[0]).group(1): row[-1]
                   for row in rows[2:]}
        assert written == {task.name: task.instructed or "-"
                           for task in TASKS}

    @pytest.mark.parametrize("module", TAKES)
    def test_a_command_s_page_leads_to_what_they_do(self, module):
        page = ROOT / "docs" / "commands" / (module.replace("_", "-") + ".md")
        assert "(../models.md#your-own-instructions--p)" in page.read_text(
            encoding="utf-8")

    @pytest.mark.parametrize("module", TAKES)
    def test_the_help_says_what_they_are_for(self, module):
        lines = clioptions.render_options(_spec(module)).split("-P, --prompt")
        help_text = " ".join(lines[1].split("\n  -")[0].split())
        assert {"transcribe_audio": "speakers", "find_covers": "cover",
                "read_library": "cover", "ocr_documents": "which pages are ads",
                "ingest_books": "which pictures are ads",
                "ingest_papers": "collections"}.get(module, "hapter") in help_text
        assert "every request" not in help_text
        assert ("with -a" in help_text.lower()) == (module != "generate_chapters")
