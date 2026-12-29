"""Films kept in several versions, renamed for Jellyfin. The folders of
`tests/data/serverNames` are shaped like real ones, their names invented:
`films` has the versions as they were downloaded, `plexLibrary` has them as Plex
reads them, with ids, editions and parts."""

from __future__ import annotations

import pytest

from medialib.lib import servernames, serverrename
from tests import blackbox, treefiles

pytestmark = pytest.mark.fs

_FIXTURES = blackbox.DATA / "serverNames"


@pytest.mark.parametrize("library, both, answer", [
    ("films", False, "films jellyfin"),
    ("plexLibrary", False, "plexLibrary jellyfin"),
    ("plexLibrary", True, "plexLibrary both"),
])
def test_the_versions_are_renamed_as_recorded_and_only_once(library, both, answer,
                                                            tmp_path):
    root = tmp_path / treefiles.reconstruct(
        _FIXTURES / ("%s before.tree" % library), tmp_path)
    after = treefiles.paths(_FIXTURES / ("%s.tree" % answer))
    for _run in range(2):
        planned = serverrename.plan([str(root)], servernames.JELLYFIN, both=both)
        moved = serverrename.carry_out(planned, lambda name: str(tmp_path / name))
        assert not moved.failed
        assert treefiles.paths_on_disk(root) == after
    assert not moved.done
