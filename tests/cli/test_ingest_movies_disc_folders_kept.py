"""A disc folder left exactly as it came by the layout around it: its VOBs
are not samples to delete or films to remux, its empty AUDIO_TS not an
empty folder to prune, its upper-case names not extensions to lower."""

from __future__ import annotations

import os

import pytest

from medialib.cli import ingest_movies_layout as layoutphase
from medialib.lib import safety, treewalk

pytestmark = pytest.mark.fs


@pytest.fixture
def disc(tmp_path):
    folder = tmp_path / "Films" / "Nightfall Harbour (1987)"
    (folder / "VIDEO_TS").mkdir(parents=True)
    for name in ("VIDEO_TS.IFO", "VTS_01_0.VOB", "VTS_01_1.VOB"):
        (folder / "VIDEO_TS" / name).write_bytes(b"x")
    (folder / "AUDIO_TS").mkdir()
    return folder


def _tree(folder) -> list:
    return sorted(os.path.relpath(os.path.join(parent, name), folder)
                  for parent, dirs, names in os.walk(folder)
                  for name in dirs + names)


def test_the_junk_cleanup_leaves_it_alone(disc):
    before = _tree(disc)
    with treewalk.holding_out_discs():
        layoutphase.cleanup(str(disc.parent))
    assert _tree(disc) == before


def test_extensions_are_not_lowered_inside_it(disc):
    before = _tree(disc)
    with treewalk.holding_out_discs():
        safety.lower_case_extensions(str(disc.parent), safety.RunSkipLog())
    assert _tree(disc) == before


def test_without_the_hold_its_small_vobs_would_be_deleted(disc):
    """What the hold is for: the cleanup takes a tiny VOB for a sample."""
    layoutphase.cleanup(str(disc.parent))
    assert not (disc / "VIDEO_TS" / "VTS_01_1.VOB").exists()
