"""Tests for :mod:`medialib.lib.redo`: what -R takes, what it keeps and what
a stopped run remembers."""

import os

import pytest

from medialib.lib import clioptions, instructions, redo, safety


@pytest.mark.pure
class TestWhatIsTyped:
    OFFERED = ("chapters", "output")

    def test_a_comma_list_of_what_is_offered(self):
        assert redo.parse("output,chapters", self.OFFERED) == {"chapters", "output"}

    @pytest.mark.parametrize("typed", ["", "all", "chapters,"])
    def test_anything_else_is_refused(self, typed):
        with pytest.raises(clioptions.UsageError):
            redo.parse(typed, self.OFFERED)


@pytest.mark.fs
class TestTheRun:
    def _run(self, home, parts=("chapters",), key=("in", "out")):
        return redo.Redo("some-command", str(home), parts, key)

    def test_without_it_nothing_is_done_again_or_written(self, tmp_path):
        run = self._run(tmp_path, ())
        assert not run.again("chapters", "a")
        run.done("chapters", "a")
        run.finish()
        assert os.listdir(tmp_path) == []

    def test_a_run_that_was_stopped_goes_on(self, tmp_path):
        run = self._run(tmp_path)
        run.done("chapters", "a\nb")
        assert run.again("chapters", "a\nb")
        later = self._run(tmp_path)
        assert not later.again("chapters", "a\nb")
        assert later.again("chapters", "c")
        later.finish()
        assert self._run(tmp_path).again("chapters", "a\nb")

    def test_not_one_of_other_folders_parts_or_instructions(self, tmp_path,
                                                             monkeypatch):
        self._run(tmp_path).done("chapters", "a")
        assert self._run(tmp_path, key=("in", "other")).again("chapters", "a")
        assert self._run(tmp_path, ("chapters", "output")).again("chapters", "a")
        monkeypatch.setattr(instructions, "given", lambda: "One per guest.")
        assert self._run(tmp_path).again("chapters", "a")

    def test_an_interrupt_leaves_the_record(self, tmp_path, monkeypatch):
        run = self._run(tmp_path)
        run.done("chapters", "a")
        monkeypatch.setattr(safety, "abort_requested", lambda: True)
        run.finish()
        assert not self._run(tmp_path).again("chapters", "a")

    def test_the_old_chapters_are_kept_each_under_a_name_of_its_own(self, tmp_path):
        run = self._run(tmp_path)
        assert run.keep("a/show.mp3", ["one"])
        assert run.keep("a/show.flac", ["two"])
        assert run.keep("../../outside.mp3", ["three"])
        assert run.keep("none.mp3", [])
        kept = {path.name: path for path in tmp_path.rglob("*.chapters.txt")}
        assert {name: path.read_text() for name, path in kept.items()} == {
            "show.chapters.txt": "one\n", "show (2).chapters.txt": "two\n",
            "outside.chapters.txt": "three\n"}
        assert all("replaced" in path.parts for path in kept.values())

    def test_chapters_that_cannot_be_kept_are_not_replaced(self, tmp_path):
        run = self._run(tmp_path)
        (tmp_path / "logs/some-command/replaced").write_text("in the way")
        assert not run.keep("show.mp3", ["one"])

    def test_what_was_done_is_counted_at_the_end(self, tmp_path, capsys):
        run = self._run(tmp_path, ("chapters", "output"))
        run.keep("a.mp3", ["one"])
        run.done("output", "a", "out/a")
        # A worker's own, of the same run.
        self._run(tmp_path, ("chapters", "output")).done("output", "b", "out/b")
        run.finish()
        said = capsys.readouterr()
        assert "Output made again (-R): 2." in said.out + said.err
        assert "Chapters replaced (-R): 1 file(s)" in said.out + said.err


@pytest.mark.fs
class TestWhatIsThereAlready:
    """An output of an earlier run is passed over, or replaced under -R; one
    this run made, or the stopped one it goes on with, never is."""

    @pytest.fixture
    def out(self, tmp_path):
        for name, at in (("old", 1), ("start", 2), ("new", 3)):
            (tmp_path / name).touch()
            os.utime(tmp_path / name, (at, at))
        return tmp_path

    def _run(self, out, *parts):
        return redo.Redo("some-command", str(out / "home"), parts, ("in",))

    def test_without_r(self, out):
        run, start = self._run(out), str(out / "start")
        assert run.keeps("output", "book", str(out / "old"), start)
        assert not run.keeps("output", "book", str(out / "new"), start)
        assert not run.keeps("output", "book", str(out / "none"), start)
        assert not run.replaces("output", "book", str(out / "old"), start)

    def test_under_r(self, out):
        run, start = self._run(out, "output"), str(out / "start")
        assert not run.keeps("output", "book", str(out / "old"), start)
        assert run.replaces("output", "book", str(out / "old"), start)
        assert not run.replaces("output", "book", str(out / "new"), start)

    def test_what_the_stopped_run_made_is_kept(self, out):
        self._run(out, "output").done("output", "book", str(out / "old"))
        run = self._run(out, "output")
        assert run.keeps("output", "book", str(out / "old"))
        # Nor does another book of that name take its place.
        assert not run.replaces("output", "sibling", str(out / "old"))

    def test_two_workers_never_take_one_place(self, out):
        run, claims = self._run(out, "output"), out / "claims"
        claims.mkdir()
        names = [str(out / "old"), str(out / "new")]
        assert [run.place("output", "a%d" % number, names, "", str(claims))
                for number in range(3)] == [*names, ""]


@pytest.mark.pure
def test_the_names_given_to_outputs_that_asked_for_one():
    given = redo.names_given(["a/story.epub", "a/story.epub", "a/story (2).epub",
                              "b/other.epub", "a/story.epub"])
    assert given["a/story.epub"] == ["a/story.epub", "a/story (3).epub"]
    assert given["b/other.epub"] == ["b/other.epub"]
