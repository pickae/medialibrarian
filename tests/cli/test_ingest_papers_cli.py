"""`ingest-papers` as a command: its refusals, and one phase end to end."""

from __future__ import annotations

import os

import pytest

from tests.zoterofixture import Zotero

pytestmark = pytest.mark.stubbed


@pytest.fixture
def library(sandbox, tmp_path):
    for tool in ("pdfinfo", "pdftotext", "pdfimages"):
        sandbox.with_tool(tool, "exit 0")
    zotero = Zotero(tmp_path / "Zotero")
    zotero.add("AAAA2222", title="Slow Tides", date="July 2016")
    return zotero


def _run(sandbox, library, *argv):
    return sandbox.run("ingest-papers", *argv,
                       env={**os.environ, "zoteroDataDir": str(library.folder)})


def test_a_phase_is_only_printed_until_it_is_told_to_write(sandbox, library):
    done = _run(sandbox, library, "-O", "dates")
    assert done.returncode == 0, done.stderr
    assert '"Slow Tides": July 2016 -> 2016-07' in done.stderr
    assert "dates: 1 change(s) to make" in done.stderr
    assert library.ask("SELECT synced FROM items") == [(1,)]

    done = _run(sandbox, library, "-O", "dates", "-w")
    assert done.returncode == 0, done.stderr
    assert "dates: 1 change(s) made" in done.stderr
    assert library.ask("SELECT synced FROM items") == [(0,)]
    assert "dates: 0 change(s)" in _run(sandbox, library, "-O", "dates").stderr


@pytest.mark.parametrize("argv,says", [
    (("-O", "tides"), "not \"tides\""), (("-w", "in"), "-w goes with -O"),
    (("-p", "-O", "dates"), "-p goes without -O"),
    (("-P", "x", "in"), "needs -A"),
    (("-A", "-P", "x", "-O", "dates"), "folders or ocr among the phases")])
def test_options_that_do_not_go_together(sandbox, library, argv, says):
    done = _run(sandbox, library, *argv)
    assert done.returncode == 1 and says in done.stdout + done.stderr


def test_no_library_is_said(sandbox, library):
    done = sandbox.run("ingest-papers", "-O", "dates",
                       env={**os.environ,
                            "zoteroDataDir": str(library.folder / "none")})
    assert done.returncode == 1
    assert "zoteroDataDir" in done.stdout + done.stderr


def test_the_online_phases_need_the_setting(sandbox, library):
    done = _run(sandbox, library, "-O", "metadata")
    assert done.returncode == 1
    assert "paperLookup" in done.stdout + done.stderr


def test_a_pattern_that_names_no_file_stops_the_run(sandbox, library):
    done = sandbox.run("ingest-papers", "-O", "names", "-w",
                       env={**os.environ, "paperFileName": "{titel}",
                            "zoteroDataDir": str(library.folder)})
    assert done.returncode == 1
    assert "paperFileName" in done.stderr and "{titel}" in done.stderr
