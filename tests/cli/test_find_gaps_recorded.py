"""`find-gaps` against the reports recorded in `tests/data/gaps`: a library with
every kind of run in it, and a podcast whose files carry a date and an episode
number, with four episodes taken out. The names are invented."""

from __future__ import annotations

import os

import pytest

from tests import blackbox, treefiles

pytestmark = pytest.mark.fs

_FIXTURES = blackbox.DATA / "gaps"


@pytest.mark.parametrize("name", ["library", "podcast"])
def test_the_report_is_the_recorded_one(name, sandbox, tmp_path):
    root = tmp_path / treefiles.reconstruct(_FIXTURES / ("%s before.tree" % name),
                                            tmp_path)
    env = dict(os.environ, CLI_SCRIPT_DIR=str(tmp_path / "script"))
    done = sandbox.run("find-gaps", str(root), env=env)
    assert done.returncode == 0, done.stderr
    report = tmp_path / "script" / "logs" / "find-gaps" / ("find-gaps-%s.tree" % name)
    assert report.read_text(encoding="utf-8").replace(str(root), name) \
        == (_FIXTURES / ("%s.gaps" % name)).read_text(encoding="utf-8")
