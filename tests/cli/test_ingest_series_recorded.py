"""`ingest-series -O layout` on folders shaped like real ones.

Each case under `tests/data/seriesLayout` is a layout found in a library or a
download, its names invented, and the layout the command leaves
(`tests/treefiles.py` has the format). Compared as paths and not as a rendering,
since `tree` sorts by the host's collation."""

from __future__ import annotations

import pytest

from medialib.cli import ingest_series_run
from medialib.lib import tooldeps
from tests import blackbox, treefiles

pytestmark = pytest.mark.fs

_FIXTURES = blackbox.DATA / "seriesLayout"
_CASES = sorted(path.name.removesuffix(" before.tree")
                for path in _FIXTURES.glob("* before.tree"))

# Counts and dates that no rule can turn into a season and an episode.
_LEFT_ALONE = {"countedAcrossSeasons", "namedByDate"}

# Above what the layout takes for a sample clip.
_EPISODE_BYTES = 2_000_000


@pytest.fixture
def lay_out(tmp_path, monkeypatch):
    monkeypatch.setattr(tooldeps, "require_tools", lambda *_names: 0)
    monkeypatch.delenv("tmdbApiKey", raising=False)
    logs = tmp_path / "script"
    logs.mkdir()

    def run(only, root):
        assert ingest_series_run.main([only, "layout", str(root)],
                                      script_dir=str(logs)) == 0
        return treefiles.paths_on_disk(root)
    return run


@pytest.fixture(params=_CASES)
def case(request, tmp_path):
    before = _FIXTURES / ("%s before.tree" % request.param)
    root = tmp_path / treefiles.reconstruct(before, tmp_path)
    for path in root.rglob("*.mkv"):
        if path.name != "sample.mkv":
            with open(path, "wb") as handle:
                handle.truncate(_EPISODE_BYTES)
    return request.param, root


def test_the_layout_is_the_recorded_one_and_a_second_run_keeps_it(case, lay_out):
    name, root = case
    after = treefiles.paths(_FIXTURES / ("%s after.tree" % name))
    assert lay_out("-wO", root) == after
    assert lay_out("-wO", root) == after


def test_a_dry_run_moves_nothing(case, lay_out):
    name, root = case
    assert lay_out("-O", root) == treefiles.paths(
        _FIXTURES / ("%s before.tree" % name))


def test_only_what_no_rule_can_read_is_left_alone():
    same = {name for name in _CASES
            if treefiles.paths(_FIXTURES / ("%s before.tree" % name))
            == treefiles.paths(_FIXTURES / ("%s after.tree" % name))}
    assert same == _LEFT_ALONE
