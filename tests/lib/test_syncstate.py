"""Tests for medialib.lib.syncstate."""

import pytest

from medialib.lib import syncstate

pytestmark = pytest.mark.pure


def test_what_is_saved_is_what_is_loaded(tmp_path):
    path = syncstate.path_for(str(tmp_path / "state"), "plex", "")
    kept = syncstate.Kept(path, {"movies": []}, {"Sélène (2001)": ("3", "")})
    syncstate.save(kept)
    assert syncstate.load(path) == kept


def test_nothing_is_known_before_the_first_run(tmp_path):
    path = str(tmp_path / "plex.json")
    assert syncstate.load(path) == (path, None, {})


def test_an_account_has_a_file_of_its_own_inside_the_directory(tmp_path):
    names = [syncstate.path_for("d", "jellyfin", account)
             for account in ("", "a1", "../b")]
    assert [name.replace("\\", "/") for name in names] == [
        "d/jellyfin.json", "d/jellyfin-a1.json", "d/jellyfin-.._b.json"]


@pytest.mark.parametrize("text", ["", "[1]", "{}", '{"read": 3, "ids": {}}',
                                  '{"read": null, "ids": [2]}'])
def test_a_file_that_cannot_be_read_is_no_first_run(tmp_path, text):
    """The days a server was told are known only there."""
    path = tmp_path / "jellyfin.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"jellyfin\.json"):
        syncstate.load(str(path))


def test_a_save_that_fails_leaves_the_state_that_was_there(tmp_path, monkeypatch):
    path = str(tmp_path / "plex.json")
    before = syncstate.Kept(path, {"movies": [1]}, {})
    syncstate.save(before)

    def full(*_args):
        raise OSError("No space left on device")
    monkeypatch.setattr(syncstate.safety.os, "replace", full)
    with pytest.raises(OSError):
        syncstate.save(before._replace(read=None))
    monkeypatch.undo()
    assert syncstate.load(path) == before
    assert [entry.name for entry in tmp_path.iterdir()] == ["plex.json"]
