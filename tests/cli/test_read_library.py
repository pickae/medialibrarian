"""The white box for medialib/cli/read_library.py.

test_read_library_cli.py drives whole runs against a stubbed checkout; what is
pinned here is the publish underneath them, on the paths a stubbed run never
takes - a scratch on another filesystem than the output, and a destination that
refuses part of the rename.
"""

import errno
import os

import pytest

from medialib.cli import read_library

pytestmark = pytest.mark.fs


def _cross_device(*_args, **_kwargs):
    raise OSError(errno.EXDEV, "Invalid cross-device link")


@pytest.fixture
def book(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    source = scratch / "story.opus"
    source.write_bytes(b"the whole audiobook")
    return source, tmp_path / "out" / "opus" / "story.opus"


class TestPublishingFromAScratchOnAnotherFilesystem:
    """The production path: the scratch is a tmpfs and the output a disk, so the
    move out of RAM is a copy."""

    @pytest.fixture
    def published(self, book, monkeypatch):
        source, target = book
        monkeypatch.setattr(os, "replace", _cross_device)
        monkeypatch.setattr(os, "rename", _cross_device)
        assert read_library.emit_output(str(source), str(target))
        return source, target

    def test_the_audiobook_arrives_whole(self, published):
        _, target = published
        assert target.read_bytes() == b"the whole audiobook"

    def test_it_is_moved_rather_than_copied(self, published):
        source, _ = published
        assert not source.exists()

    def test_no_staging_file_is_left_beside_it(self, published):
        _, target = published
        assert sorted(p.name for p in target.parent.iterdir()) == ["story.opus"]


class TestADestinationThatKeepsTheStagingName:
    """The link to the final name worked and removing the staging name did not.
    The book is published; linking it again would publish it twice."""

    def test_the_book_is_published_under_one_name(self, book, monkeypatch):
        source, target = book
        real_unlink = os.unlink

        def unlink(path, *args, **kwargs):
            if os.path.basename(path).startswith(".readLibrary."):
                raise OSError(errno.EACCES, "Permission denied")
            return real_unlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "unlink", unlink)
        monkeypatch.setattr(os, "remove", unlink)
        assert read_library.emit_output(str(source), str(target))
        audio = sorted(p.name for p in target.parent.iterdir()
                       if not p.name.startswith("."))
        assert audio == ["story.opus"]
        assert target.read_bytes() == b"the whole audiobook"


class TestTheActiveBooksOrder:
    """The books on the status row come out in numeric order - 2, 9, 10 - not the
    string order that would put 10 before 2."""

    def test_the_books_are_shown_in_numeric_order(self, tmp_path):
        counter_dir = tmp_path / "counters"
        active = counter_dir / "active"
        active.mkdir(parents=True)
        (active / "2").write_text("=copying")
        (active / "9").write_text("=publishing")
        (active / "10").write_text("=done")
        run = read_library.Run(
            counters=read_library.Counters(str(counter_dir), 10))
        assert run.active_book_progress() == \
            "  [2] copying  [9] publishing  [10] done"


class TestTheAnnouncedVramPerBook:
    """The opening line on a GPU names the free VRAM each book is given - the
    same figure the job count was divided by, its default when unset."""

    @staticmethod
    def _first_line(monkeypatch):
        said = []
        monkeypatch.setattr(read_library.runlog, "say", said.append)
        run = read_library.Run(total=3, opus_bitrate=0, cover_catalogues=True)
        read_library._announce(run, 2, "", "cuda", "", "")
        return said[0]

    def test_unset_it_names_the_default(self, monkeypatch):
        monkeypatch.delenv("narrationVramPerBookGB", raising=False)
        assert self._first_line(monkeypatch) == \
            "Reading 3 book(s), 2 at a time (cuda, 5 GB of free VRAM each)\n"

    def test_set_it_names_the_setting(self, monkeypatch):
        monkeypatch.setenv("narrationVramPerBookGB", "8")
        assert "(cuda, 8 GB of free VRAM each)" in self._first_line(monkeypatch)


class _Notes:
    """The counters' notes, as the run would print them."""

    def __init__(self):
        self.lines = []

    def note(self, line):
        self.lines.append(line)


class TestTheAudiobooksCover:
    """Each audiobook's cover is judged as find-covers -j judges one, and a
    missing or unfit one is looked for the way find-covers looks - in the
    audiobook both of the book's files are made from."""

    @pytest.fixture
    def cover(self, tmp_path, monkeypatch):
        from medialib.lib import (
            covercheck,
            llmroster,
            mutagentags,
            onlinecover,
            thumbnails,
        )
        (tmp_path / "in" / "Author").mkdir(parents=True)
        (tmp_path / "in" / "Author" / "Story.epub").write_text("book")
        produced = tmp_path / "work" / "Story.m4b"
        produced.parent.mkdir()
        produced.write_text("audio")
        state = {"carried": "", "sizes": {}, "verdict": (True, ""),
                 "found": "", "lookers": ["looker"], "embedded": [],
                 "removed": [], "searched": [], "judged": []}

        def carried(_source, scratch):
            if not state["carried"]:
                return ""
            path = os.path.join(scratch, "tempCover.jpg")
            with open(path, "w") as handle:
                handle.write("carried")
            return path

        def size(path):
            with open(path) as handle:
                return state["sizes"].get(handle.read(), (1000, 1000))

        def judge_cover(_path, name, _subject, **_kwargs):
            state["judged"].append(name)
            return state["verdict"]

        def search(subject, folder, name, tracks, ram_base, **kwargs):
            state["searched"].append((subject.title, subject.content, folder,
                                      kwargs["catalogues"]))
            if not state["found"]:
                return ""
            path = ram_base + ".jpg"
            with open(path, "w") as handle:
                handle.write(state["found"])
            return path

        def embed(_track, target, image, *_args, **_kwargs):
            with open(image) as handle:
                state["embedded"].append((target, handle.read()))
            return 0

        def remove(path):
            state["removed"].append(path)
            return 0

        monkeypatch.setattr(covercheck, "carried_cover", carried)
        monkeypatch.setattr(covercheck, "image_size", size)
        monkeypatch.setattr(covercheck.aicover, "judge_cover", judge_cover)
        monkeypatch.setattr(llmroster, "optional",
                            lambda _task: (state["lookers"], "none"))
        monkeypatch.setattr(thumbnails, "online_cover_for", search)
        monkeypatch.setattr(thumbnails, "embed_cover_file", embed)
        monkeypatch.setattr(mutagentags, "remove_cover", remove)
        monkeypatch.setattr(onlinecover, "has_embedded_cover",
                            lambda _path: False)
        monkeypatch.setattr(onlinecover, "probe_tags",
                            lambda _path: {"title": "The Story",
                                           "artist": "An Author"})
        monkeypatch.setattr(onlinecover, "media_seconds", lambda _path: 36000)
        state["produced"] = str(produced)
        state["in"] = str(tmp_path / "in")
        state["scratch"] = str(tmp_path / "work" / "cover")
        return state

    @staticmethod
    def _settled(state, name="Story.m4b"):
        notes = _Notes()
        run = read_library.Run(in_path=state["in"], counters=notes,
                               cover_meter="", cover_catalogues=True)
        produced = state["produced"]
        if name != "Story.m4b":
            produced = os.path.join(os.path.dirname(produced), name)
        run.settle_cover("Story.epub", os.path.join("Author", "Story.epub"),
                         produced, state["scratch"])
        return notes.lines

    def test_a_fit_cover_is_kept_and_nothing_is_looked_for(self, cover):
        cover["carried"] = "yes"
        assert self._settled(cover) == []
        assert cover["judged"] == ["Story"]
        assert cover["searched"] == []
        assert cover["embedded"] == cover["removed"] == []

    def test_a_missing_cover_is_looked_for_and_embedded(self, cover):
        cover["found"] = "found"
        notes = self._settled(cover)
        assert cover["embedded"] == [(cover["produced"], "found")]
        assert notes == ["Story.epub: a cover found online is embedded"]

    def test_it_is_looked_for_as_an_audiobook_by_its_tags(self, cover):
        self._settled(cover)
        title, content, folder, catalogues = cover["searched"][0]
        assert (title, content, catalogues) == ("The Story", "audiobook", True)
        assert folder == os.path.join(cover["in"], "Author")

    def test_a_small_cover_is_kept_when_only_a_smaller_one_is_found(
            self, cover):
        cover["carried"] = "yes"
        cover["found"] = "found"
        cover["sizes"] = {"carried": (400, 400), "found": (300, 300)}
        notes = self._settled(cover)
        assert cover["judged"] == []
        assert cover["embedded"] == cover["removed"] == []
        assert notes[-1].endswith("keeps its small cover, no larger one was "
                                  "found")

    def test_a_small_cover_gives_way_to_a_larger_one(self, cover):
        cover["carried"] = "yes"
        cover["found"] = "found"
        cover["sizes"] = {"carried": (400, 400)}
        self._settled(cover)
        assert cover["embedded"] == [(cover["produced"], "found")]

    def test_an_unfit_cover_nothing_replaces_is_taken_out(self, cover):
        cover["carried"] = "yes"
        cover["verdict"] = (False, "an author photo")
        notes = self._settled(cover)
        assert cover["removed"] == [cover["produced"]]
        assert "an author photo" in notes[0]
        assert notes[-1].endswith("its unfit cover is taken out, and no "
                                  "other was found")

    def test_without_a_model_that_sees_only_the_size_is_judged(self, cover):
        cover["carried"] = "yes"
        cover["lookers"] = []
        cover["verdict"] = (False, "never asked")
        assert self._settled(cover) == []
        assert cover["judged"] == []

    def test_a_format_that_carries_no_cover_is_left_alone(self, cover):
        assert self._settled(cover, "Story.wav") == []
        assert cover["searched"] == []


class TestTheAnnouncedCovers:
    """The opening lines say how the books' covers are judged and looked
    for."""

    @pytest.fixture
    def roster(self, monkeypatch):
        from medialib.lib import llmroster, onlinecover, runcontext
        state = {"lookers": [], "ai": ""}
        monkeypatch.setattr(llmroster, "optional",
                            lambda _task: (state["lookers"], "no vision model"))
        monkeypatch.setattr(runcontext, "get",
                            lambda _name, default="": state["ai"])
        monkeypatch.setattr(onlinecover, "enabled", lambda: True)
        return state

    def test_without_a_by_size_in_the_catalogues(self, roster):
        assert read_library._covers_line(True, "") == (
            "judged by size; the catalogues are asked for a missing or unfit "
            "one")

    def test_under_a_on_sight_by_a_model(self, roster):
        roster["ai"], roster["lookers"] = "1", ["looker"]
        assert read_library._covers_line(False, "") == (
            "judged by size and on sight; a model searches for a missing or "
            "unfit one")

    def test_under_a_without_a_model_it_says_why(self, roster):
        roster["ai"] = "1"
        assert read_library._covers_line(True, "no model searches") == (
            "judged by size only (no vision model); the catalogues are asked "
            "for a missing or unfit one (no model searches straight away: "
            "no model searches)")
