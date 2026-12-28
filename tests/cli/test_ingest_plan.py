"""The layout's dry run: the plan it leaves, and that plan carried out as the
user left it."""

from __future__ import annotations

import os

import pytest

from medialib.cli import ingest_movies_run, ingest_plan, ingest_series_run
from medialib.lib import tooldeps
from medialib.lib.safety import SkipLog
from medialib.lib.standin import Change

VIDEO = b"\x1a\x45\xdf\xa3" + b"\0" * (1100 * 1024)


def _tree(root):
    return sorted(os.path.relpath(os.path.join(parent, name), root)
                  for parent, _dirs, names in os.walk(root) for name in names)


def _fill(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(VIDEO if name.endswith(".mkv") else name.encode())


def _plan(tmp_path, root, *entries):
    path = tmp_path / "plan.txt"
    path.write_text("\n".join(["# Layout plan of %s" % root, *entries]) + "\n")
    return ingest_plan.read(str(path))


class TestTheList:
    def test_what_is_written_is_read_back(self, tmp_path):
        changes = [Change("a/1.mkv", "b/2.mkv", "why\nso"),
                   Change("#odd.mkv", "(delete)/x.mkv"),
                   Change("junk.nfo", ""), Change("old/", "new/")]
        path = str(tmp_path / "plan.txt")
        assert ingest_plan.write(path, "/films", changes, "prog", ["c - why"])
        plan = ingest_plan.read(path)
        assert plan.root == "/films"
        assert plan.unread == []
        assert [change[:2] for change in plan.changes] \
            == [change[:2] for change in changes]

    def test_another_file_is_no_plan(self, tmp_path):
        other = tmp_path / "ids.tsv"
        other.write_text("# Shows\nShow\t12\n")
        assert ingest_plan.read(str(other)) is None
        assert not ingest_plan.is_plan(str(other))
        assert ingest_plan.read(str(tmp_path / "missing")) is None

    @pytest.mark.parametrize("target", ["../out.mkv", "/etc/out.mkv",
                                        "a/../../out.mkv", "."])
    def test_nothing_leads_out_of_the_folder(self, tmp_path, target):
        plan = _plan(tmp_path, "/films", "a.mkv", "    -> " + target)
        assert plan.changes == []
        assert len(plan.unread) == 1

    def test_a_file_with_no_target_is_said(self, tmp_path):
        plan = _plan(tmp_path, "/films", "a.mkv", "b.mkv", "    -> c.mkv")
        assert plan.changes == [Change("b.mkv", "c.mkv")]
        assert plan.unread == ["a.mkv"]


class TestCarryingOut:
    def _carry(self, tmp_path, root, *entries):
        skips = SkipLog()
        done = ingest_plan.carry_out(
            str(root), _plan(tmp_path, root, *entries), skips,
            log=lambda _line: None)
        return done, skips.skips

    def test_moves_deletes_and_clears_the_folder_left_empty(self, tmp_path):
        root = tmp_path / "library"
        _fill(root, "Show/1/01.mkv", "Show/1/x.nfo", "Show/2/01.mkv")
        done, skipped = self._carry(
            tmp_path, root, "Show/1/01.mkv", "    -> Show/Season 01/s01e01.mkv",
            "Show/1/x.nfo", "    -> (delete)", "Show/2/", "    -> Show/Season 02/")
        assert (done, skipped) == (3, [])
        assert _tree(root) == ["Show/Season 01/s01e01.mkv",
                               "Show/Season 02/01.mkv"]
        assert not (root / "Show" / "1").exists()

    def test_a_folder_follows_the_files_that_went_ahead(self, tmp_path):
        root = tmp_path / "library"
        _fill(root, "Show/1/a.txt", "Show/1/subs/b.txt", "Show/1/c.txt")
        done, skipped = self._carry(
            tmp_path, root, "Show/1/", "    -> Show/Season 01/",
            "Show/1/c.txt", "    -> Show/Season 01/subs/c.txt")
        assert skipped == []
        assert _tree(root) == ["Show/Season 01/a.txt",
                               "Show/Season 01/subs/b.txt",
                               "Show/Season 01/subs/c.txt"]
        assert not (root / "Show" / "1").exists()

    def test_names_that_change_places(self, tmp_path):
        root = tmp_path / "library"
        _fill(root, "a.txt", "b.txt", "c.txt")
        done, skipped = self._carry(tmp_path, root, "a.txt", "    -> b.txt",
                                    "b.txt", "    -> a.txt",
                                    "c.txt", "    -> d.txt")
        assert (done, skipped) == (3, [])
        assert (root / "a.txt").read_text() == "b.txt"
        assert (root / "b.txt").read_text() == "a.txt"

    def test_a_name_taken_is_never_overwritten(self, tmp_path):
        root = tmp_path / "library"
        _fill(root, "a.txt", "b.txt")
        done, skipped = self._carry(tmp_path, root, "a.txt", "    -> b.txt",
                                    "gone.txt", "    -> d.txt")
        assert done == 0
        assert len(skipped) == 1
        assert (root / "b.txt").read_text() == "b.txt"

    def test_a_folder_is_never_deleted(self, tmp_path):
        root = tmp_path / "library"
        _fill(root, "a/b.txt")
        assert self._carry(tmp_path, root, "a/", "    -> (delete)")[0] == 0
        assert _tree(root) == ["a/b.txt"]


class TestBothCommands:
    @pytest.fixture(autouse=True)
    def _tools(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
        self.logs = tmp_path / "home"
        self.logs.mkdir()

    def _run(self, command, *args):
        return command.main([str(arg) for arg in args],
                            script_dir=str(self.logs))

    def _listing(self):
        found = [path for path in self.logs.rglob("*-layout-*.txt")]
        assert len(found) == 1
        return found[0]

    @pytest.mark.parametrize("command, files, laid", [
        (ingest_series_run,
         ("Moss Harbour/1/01 - Pilot.mkv", "Moss Harbour/1/02 - Storm.mkv",
          "Moss Harbour/1/03 - Calm.mkv", "Moss Harbour/1/x.nfo"),
         ["Moss Harbour/Season 01/s01e01 - Pilot.mkv",
          "Moss Harbour/Season 01/s01e02 - Storm.mkv",
          "Moss Harbour/Season 01/s01e03 - Calm.mkv"]),
        (ingest_movies_run, ("Some Film (2001).mkv", "x.nfo"),
         ["Some Film (2001)/Some Film (2001).mkv"])])
    def test_the_dry_run_touches_nothing_and_its_plan_does_the_same_as_w(
            self, tmp_path, command, files, laid):
        library, other = tmp_path / "library", tmp_path / "other" / "library"
        _fill(library, *files)
        _fill(other, *files)
        assert self._run(command, "-O", "layout", library) == 0
        assert _tree(library) == sorted(files)
        plan = self._listing()
        # Without -w the plan handed back is only read.
        assert self._run(command, "-O", "layout", "-i", plan, library) == 0
        assert _tree(library) == sorted(files)
        assert self._run(command, "-wO", "layout", "-i", plan, library) == 0
        assert self._run(command, "-wO", "layout", other) == 0
        assert _tree(library) == _tree(other) == laid

    def test_what_the_user_changed_is_what_is_done(self, tmp_path):
        library = tmp_path / "library"
        _fill(library, *("Moss Harbour/1/%02d.mkv" % n for n in (1, 2, 3)))
        assert self._run(ingest_series_run, "-O", "layout", library) == 0
        plan = self._listing()
        text = plan.read_text().replace("Season 01/s01e03", "Season 00/s00e01")
        plan.write_text(text)
        assert self._run(ingest_series_run, "-wO", "layout", "-i", plan,
                         library) == 0
        assert _tree(library) == [
            "Moss Harbour/Season 00/s00e01.mkv",
            "Moss Harbour/Season 01/s01e01.mkv",
            "Moss Harbour/Season 01/s01e02.mkv"]

    def test_a_plan_of_another_folder_is_refused(self, tmp_path, capsys):
        library = tmp_path / "library"
        _fill(library, "Moss Harbour/1/01.mkv")
        plan = tmp_path / "plan.txt"
        plan.write_text("# Layout plan of /elsewhere\n")
        assert self._run(ingest_series_run, "-wO", "layout", "-i", plan,
                         library) == 1
        assert "not among the folders given" in " ".join(
            capsys.readouterr().err.split())

    def test_a_plan_is_not_the_tagging_s_list(self, tmp_path, capsys):
        plan = tmp_path / "plan.txt"
        plan.write_text("# Layout plan of %s\n" % tmp_path)
        assert self._run(ingest_series_run, "-O", "tagging", "-i", plan,
                         tmp_path) == 1
        assert "for layout, which is not among" in " ".join(
            capsys.readouterr().err.split())
