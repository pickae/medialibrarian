"""The white box for medialib/cli/find_covers.py: which files are looked for,
and what is written for one a cover was found for - with the search itself
stood in for, since that is onlinecover's and aicover's to be tested by.

The process-level surface (the help page, the refusals) is the recorded CLI
contract under tests/data/cliContract/find-covers.
"""

import os
import threading

import pytest

from medialib.cli import find_covers
from medialib.lib import (
    coverattempts,
    covercheck,
    mutagentags,
    onlinecover,
    redo,
    runlog,
    thumbnails,
    toolcapture,
)

pytestmark = pytest.mark.fs


def _touch(root, *paths, data=b"x"):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _run(tmp_path, min_pixels=0, **options):
    (tmp_path / "out").mkdir(exist_ok=True)
    return find_covers.Run(str(tmp_path / "in"), str(tmp_path / "out"),
                           str(tmp_path), str(tmp_path / "meter"), "1920x1080>",
                           min_pixels=min_pixels, **options)


QUARTER_MP = 250_000


@pytest.fixture
def no_embedded(monkeypatch):
    monkeypatch.setattr(onlinecover, "has_embedded_cover", lambda _path: False)


class TestWhichFiles:
    def test_every_audio_file_at_every_depth_and_nothing_hidden(self, tmp_path):
        _touch(tmp_path, "a/01.mp3", "a/b/02.opus", "a/notes.txt",
               "a/.hidden.mp3", "a/.cache/03.mp3", "c.flac")
        assert find_covers.audio_files(str(tmp_path)) == [
            "c.flac", os.path.join("a", "01.mp3"),
            os.path.join("a", "b", "02.opus")]

    @pytest.mark.parametrize("image", [
        "folder.jpg", "Cover.PNG", "front.webp", "AlbumArt_Large.jpg",
        "track.jpg"])
    def test_a_cover_named_image_or_the_files_own_is_its_cover(
            self, tmp_path, image):
        _touch(tmp_path, "track.mp3", image)
        assert find_covers.folder_cover(str(tmp_path / "track.mp3")) \
            == str(tmp_path / image)

    @pytest.mark.parametrize("image", ["back.jpg", "booklet.jpg",
                                       "other.jpg", "cover.txt"])
    def test_any_other_image_is_not(self, tmp_path, image):
        _touch(tmp_path, "track.mp3", image)
        assert find_covers.folder_cover(str(tmp_path / "track.mp3")) == ""

    def test_only_the_files_own_folder_counts(self, tmp_path):
        _touch(tmp_path, "cover.jpg", "sub/track.mp3")
        assert find_covers.folder_cover(str(tmp_path / "sub/track.mp3")) == ""

    def test_the_only_audio_in_its_folder_is_a_book(self, tmp_path):
        _touch(tmp_path, "Book/Book.m4b", "Book/cover.txt",
               "Show/01.mp3", "Show/02.mp3")
        assert find_covers.is_book(str(tmp_path / "Book/Book.m4b"))
        assert not find_covers.is_book(str(tmp_path / "Show/01.mp3"))


class TestWanted:
    def test_a_folder_cover_leaves_it_alone_unless_told_otherwise(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/a/track.mp3", "in/a/folder.jpg")
        run = _run(tmp_path)
        assert not run.wanted(os.path.join("a", "track.mp3"), False)
        assert run.tally.folder_cover == 1
        assert run.wanted(os.path.join("a", "track.mp3"), True)

    def test_a_file_with_its_own_cover_is_left_alone(self, tmp_path,
                                                      monkeypatch):
        monkeypatch.setattr(onlinecover, "has_embedded_cover",
                            lambda _path: True)
        _touch(tmp_path, "in/track.mp3")
        run = _run(tmp_path)
        assert not run.wanted("track.mp3", True)
        assert run.tally.own_cover == 1

    def test_what_an_earlier_run_wrote_is_not_looked_for_again(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(onlinecover, "has_embedded_cover",
                            lambda path: os.sep + "out" + os.sep in path)
        _touch(tmp_path, "in/track.mp3", "out/track.mp3")
        run = _run(tmp_path)
        assert not run.wanted("track.mp3", True)
        assert run.tally.done_before == 1

    def test_a_copy_in_the_output_without_a_cover_does_not_count(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/track.mp3", "out/track.mp3")
        assert _run(tmp_path).wanted("track.mp3", True)

    def test_a_copy_in_another_format_with_a_cover_counts(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(onlinecover, "has_embedded_cover",
                            lambda path: os.sep + "out" + os.sep in path)
        _touch(tmp_path, "in/Book/Book.mp3", "out/Book/Book.m4b")
        run = _run(tmp_path)
        assert not run.wanted(os.path.join("Book", "Book.mp3"), True)
        assert run.tally.done_before == 1

    @pytest.mark.parametrize("image", ["track.png", "folder.jpg"])
    def test_an_image_in_the_output_counts_without_s(
            self, tmp_path, no_embedded, image):
        _touch(tmp_path, "in/a/track.mp3", "out/a/" + image)
        run = _run(tmp_path)
        assert not run.wanted(os.path.join("a", "track.mp3"), True)
        assert run.tally.done_before == 1

    def test_one_in_the_output_is_not_counted_as_unable_to_carry(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/track.wav", "out/track.jpg")
        run = _run(tmp_path)
        assert not run.wanted("track.wav", True)
        assert (run.tally.done_before, run.tally.cannot_carry) == (1, 0)

    @pytest.mark.parametrize("name", ["track.wav", "track.ape", "track.mka"])
    def test_a_format_that_cannot_carry_one_is_not_looked_for(
            self, tmp_path, no_embedded, name):
        _touch(tmp_path, "in/" + name)
        run = _run(tmp_path)
        assert not run.wanted(name, True)
        assert run.tally.cannot_carry == 1


class TestSmallCovers:
    @pytest.fixture
    def sizes(self, monkeypatch):
        """The size each image (by file name) and each file's embedded cover
        (by its path) is read as; anything not named reads as unknown."""
        table = {}
        monkeypatch.setattr(find_covers, "image_size",
                            lambda path: table.get(os.path.basename(path),
                                                   (0, 0)))
        monkeypatch.setattr(onlinecover, "embedded_cover_size",
                            lambda path: table.get(os.path.basename(path),
                                                   (0, 0)))
        return table

    @pytest.fixture
    def embedded(self, monkeypatch):
        monkeypatch.setattr(onlinecover, "has_embedded_cover",
                            lambda _path: True)

    def test_a_small_embedded_cover_is_looked_past(self, tmp_path, embedded,
                                                   sizes):
        sizes["track.mp3"] = (300, 300)
        _touch(tmp_path, "in/track.mp3")
        run = _run(tmp_path, QUARTER_MP)
        assert run.wanted("track.mp3", False)
        assert run.replacing == {"track.mp3": (300, 300)}
        assert run.label("track.mp3") == "track.mp3 (its cover is 300x300)"

    @pytest.mark.parametrize("size", [(500, 500), (0, 0)])
    def test_one_at_the_threshold_or_unreadable_is_kept(self, tmp_path,
                                                        embedded, sizes, size):
        sizes["track.mp3"] = size
        _touch(tmp_path, "in/track.mp3")
        run = _run(tmp_path, QUARTER_MP)
        assert not run.wanted("track.mp3", False)
        assert run.tally.own_cover == 1

    def test_a_threshold_of_zero_keeps_every_cover(self, tmp_path, embedded,
                                                   sizes):
        sizes["track.mp3"] = (10, 10)
        _touch(tmp_path, "in/track.mp3")
        assert not _run(tmp_path, 0).wanted("track.mp3", False)

    def test_a_small_folder_cover_is_looked_past(self, tmp_path, no_embedded,
                                                 sizes):
        sizes["folder.jpg"] = (200, 200)
        _touch(tmp_path, "in/a/track.mp3", "in/a/folder.jpg")
        run = _run(tmp_path, QUARTER_MP)
        relative = os.path.join("a", "track.mp3")
        assert run.wanted(relative, False)
        assert run.tally.folder_cover == 0
        assert run.replacing == {relative: (200, 200)}

    def test_a_large_embedded_cover_keeps_a_small_folder_one(
            self, tmp_path, embedded, sizes):
        sizes["folder.jpg"] = (200, 200)
        sizes["track.mp3"] = (1000, 1000)
        _touch(tmp_path, "in/a/track.mp3", "in/a/folder.jpg")
        run = _run(tmp_path, QUARTER_MP)
        assert not run.wanted(os.path.join("a", "track.mp3"), False)
        assert run.tally.own_cover == 1

    def test_the_larger_of_two_small_covers_is_the_one_to_beat(
            self, tmp_path, embedded, sizes):
        sizes["folder.jpg"] = (200, 200)
        sizes["track.mp3"] = (400, 400)
        _touch(tmp_path, "in/a/track.mp3", "in/a/folder.jpg")
        run = _run(tmp_path, QUARTER_MP)
        relative = os.path.join("a", "track.mp3")
        assert run.wanted(relative, False)
        assert run.replacing == {relative: (400, 400)}


def test_the_largest_size_among_lines_is_taken():
    assert onlinecover.largest_size("300,300\n\n1200,1200\n600,600\n") \
        == (1200, 1200)
    assert onlinecover.largest_size("500 400\n") == (500, 400)
    assert onlinecover.largest_size("N/A,N/A\n") == (0, 0)


class TestFound:
    @pytest.fixture
    def found(self, tmp_path, monkeypatch):
        """The search finds a JPEG; the embed copies it into a
        marker file beside the target and answers ``status``."""
        calls = {"status": 0, "track": [], "book": [], "seconds": [],
                 "suffix": ".jpg", "episode": ".jpg", "series": "",
                 "want_series": [], "series_batches": [], "unfound": ()}

        def track_image(source, seconds, dest_dir, search=None, **kw):
            calls["track"].append(source)
            calls.setdefault("roots", []).append(kw.get("root"))
            calls.setdefault("catalogues", []).append(
                kw.get("catalogues", True))
            image = os.path.join(dest_dir, "online" + calls["suffix"])
            with open(image, "wb") as handle:
                handle.write(b"JPEG")
            return image

        def book_cover(folder, seconds, stereo, ram_base, meter="", meta=None,
                       root="", catalogues=True):
            calls["book"].append(folder)
            calls["seconds"].append(seconds)
            return track_image(folder, seconds, os.path.dirname(ram_base),
                               root=root, catalogues=catalogues)

        def embed(track, target, image, cover, *args, **kwargs):
            with open(image, "rb") as src, open(cover, "wb") as out:
                out.write(src.read())
            with open(target, "ab") as handle:
                handle.write(b"+cover")
            return calls["status"]

        def series_images(sources, dest_dir, search=None, **kw):
            calls["series_batches"].append([source for source, _s, _st
                                            in sources])
            calls["want_series"].append(kw.get("want_series"))
            calls.setdefault("catalogues", []).append(
                kw.get("catalogues", True))
            images = {}
            for number, (source, _seconds, _stereo) in enumerate(sources):
                suffix = calls["episode"]
                if suffix and number not in calls["unfound"]:
                    image = os.path.join(dest_dir, "online%d%s"
                                         % (number, suffix))
                    with open(image, "wb") as handle:
                        handle.write(b"ONLINE")
                    images[source] = image
            series = ""
            if calls["series"] and kw.get("want_series"):
                series = os.path.join(dest_dir, "show" + calls["series"])
                with open(series, "wb") as handle:
                    handle.write(b"SHOW")
            return images, series

        monkeypatch.setattr(onlinecover, "track_image", track_image)
        monkeypatch.setattr(onlinecover, "series_images", series_images)
        monkeypatch.setattr(onlinecover, "media_seconds", lambda _p: 3600.0)
        monkeypatch.setattr(onlinecover, "media_channels", lambda _p: 1)
        monkeypatch.setattr(thumbnails, "online_book_cover", book_cover)
        monkeypatch.setattr(thumbnails, "embed_cover_file", embed)
        return calls

    def _find(self, tmp_path, relative):
        run = _run(tmp_path)
        scratch = tmp_path / "scratch"
        scratch.mkdir(exist_ok=True)
        run._find_in(relative, os.path.join(run.input_dir, relative),
                     str(scratch))
        return run

    def test_a_run_without_the_catalogues_tells_every_search_so(
            self, tmp_path, found):
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3",
               "in/Book/Book.mp3", data=b"audio")
        run = _run(tmp_path, catalogues=False)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        for relative in (os.path.join("Show", "01.mp3"),
                         os.path.join("Book", "Book.mp3")):
            run._find_in(relative, os.path.join(run.input_dir, relative),
                         str(scratch))
        assert found["catalogues"] == [False, False]

    def test_a_copy_with_the_cover_and_nothing_else(self, tmp_path, found):
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3", data=b"audio")
        source = tmp_path / "in/Show/01.mp3"
        os.utime(source, (1_000_000_000, 1_000_000_000))
        run = self._find(tmp_path, os.path.join("Show", "01.mp3"))

        assert run.tally.embedded == [os.path.join("Show", "01.mp3")]
        assert found["track"] == [str(source)]
        assert found["roots"] == [str(tmp_path / "in")]
        copy = tmp_path / "out/Show/01.mp3"
        assert copy.read_bytes() == b"audio+cover"
        assert os.stat(copy).st_mtime == 1_000_000_000
        # The input is only read, and nothing half-written is left over.
        assert source.read_bytes() == b"audio"
        assert sorted(os.listdir(tmp_path / "in/Show")) == ["01.mp3", "02.mp3"]
        assert os.listdir(tmp_path / "out/Show") == ["01.mp3"]

    def test_a_lone_file_is_looked_for_as_its_folders_book(self, tmp_path,
                                                           found):
        _touch(tmp_path, "in/Author/Book/Book.m4b")
        self._find(tmp_path, os.path.join("Author", "Book", "Book.m4b"))
        assert found["book"] == [str(tmp_path / "in/Author/Book")]
        assert found["track"] == [str(tmp_path / "in/Author/Book")]

    def test_a_failed_embed_leaves_no_copy(self, tmp_path, found):
        found["status"] = 1
        _touch(tmp_path, "in/a/01.mp3", "in/a/02.mp3")
        run = self._find(tmp_path, os.path.join("a", "01.mp3"))
        assert run.tally.unwritten == [os.path.join("a", "01.mp3")]
        assert os.listdir(tmp_path / "out/a") == []

    # 400x400 has more pixels than the 300x300 it would replace, but is still
    # under the minimum, so it is not written either.
    @pytest.mark.parametrize("found_size,written", [
        ((1000, 1000), True), ((400, 400), False), ((300, 300), False),
        ((0, 0), False)])
    def test_a_small_cover_is_replaced_only_by_one_above_the_minimum(
            self, tmp_path, found, monkeypatch, found_size, written):
        monkeypatch.setattr(find_covers, "image_size", lambda _p: found_size)
        _touch(tmp_path, "in/a/01.mp3", "in/a/02.mp3", data=b"audio")
        relative = os.path.join("a", "01.mp3")
        run = _run(tmp_path, QUARTER_MP)
        run.replacing[relative] = (300, 300)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        run._find_in(relative, os.path.join(run.input_dir, relative),
                     str(scratch))
        assert (tmp_path / "out/a/01.mp3").exists() == written
        assert run.tally.embedded == ([relative] if written else [])
        assert run.tally.too_small == ([] if written else [relative])

    # A size that cannot be read is written where there is no cover to lose.
    @pytest.mark.parametrize("found_size,written", [
        ((600, 600), True), ((400, 400), False), ((0, 0), True)])
    def test_a_file_without_a_cover_gets_none_under_the_minimum(
            self, tmp_path, found, monkeypatch, found_size, written):
        monkeypatch.setattr(find_covers, "image_size", lambda _p: found_size)
        _touch(tmp_path, "in/a/01.mp3", "in/a/02.mp3", data=b"audio")
        relative = os.path.join("a", "01.mp3")
        run = _run(tmp_path, QUARTER_MP)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        run._find_in(relative, os.path.join(run.input_dir, relative),
                     str(scratch))
        assert (tmp_path / "out/a/01.mp3").exists() == written
        assert run.tally.too_small == ([] if written else [relative])

    def test_without_a_minimum_any_cover_found_is_written(
            self, tmp_path, found, monkeypatch):
        def unmeasured(_path):
            raise AssertionError("no size is read without a minimum")
        monkeypatch.setattr(find_covers, "image_size", unmeasured)
        _touch(tmp_path, "in/a/01.mp3", "in/a/02.mp3", data=b"audio")
        run = self._find(tmp_path, os.path.join("a", "01.mp3"))
        assert run.tally.embedded == [os.path.join("a", "01.mp3")]

    def test_nothing_found_writes_nothing(self, tmp_path, found, monkeypatch):
        monkeypatch.setattr(onlinecover, "track_image", lambda *a, **k: "")
        _touch(tmp_path, "in/a/01.mp3", "in/a/02.mp3")
        run = self._find(tmp_path, os.path.join("a", "01.mp3"))
        assert run.tally.missed == [os.path.join("a", "01.mp3")]
        assert os.listdir(tmp_path / "out") == []

    def _find_series(self, tmp_path, relatives, run=None, **options):
        run = run or _run(tmp_path, **options)
        folder = os.path.dirname(relatives[0])
        run.episode_folders.setdefault(folder, True)
        scratch = tmp_path / "scratch"
        scratch.mkdir(exist_ok=True)
        run._find_series_in(folder, relatives, str(scratch))
        return run

    def test_a_series_is_looked_for_at_once(self, tmp_path, found):
        found["series"] = ".png"
        _touch(tmp_path, "in/Show/20240105 One.mp3",
               "in/Show/20240112 Two.mp3", data=b"audio")
        first = os.path.join("Show", "20240105 One.mp3")
        second = os.path.join("Show", "20240112 Two.mp3")
        run = self._find_series(tmp_path, [first, second])
        assert found["series_batches"] == [
            [str(tmp_path / "in" / first), str(tmp_path / "in" / second)]]
        assert found["want_series"] == [True]
        assert sorted(os.listdir(tmp_path / "out/Show")) == [
            "20240105 One.mp3", "20240112 Two.mp3", "folder.png"]
        assert (tmp_path / "out/Show/folder.png").read_bytes() == b"SHOW"
        assert (tmp_path / "out/Show/20240105 One.mp3").read_bytes() \
            == b"audio+cover"
        assert run.tally.embedded == [first, second]
        assert run.tally.series == ["Show"]
        assert run.tally.beside == []

    def test_the_series_artwork_written_is_not_looked_for_again(
            self, tmp_path, found):
        found["series"] = ".jpg"
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3",
               "out/Show/folder.jpg")
        self._find_series(tmp_path, [os.path.join("Show", "01.mp3")])
        assert found["want_series"] == [False]

    def test_an_episode_unfound_beside_the_series_artwork_has_it_alone(
            self, tmp_path, found):
        found["series"], found["unfound"] = ".jpg", (1,)
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3")
        first = os.path.join("Show", "01.mp3")
        second = os.path.join("Show", "02.mp3")
        run = self._find_series(tmp_path, [first, second])
        assert sorted(os.listdir(tmp_path / "out/Show")) == ["01.mp3",
                                                             "folder.jpg"]
        assert run.tally.embedded == [first]
        assert run.tally.series_only == [second]
        assert run.tally.missed == []

    def test_nothing_found_for_an_episode_is_missed(self, tmp_path, found):
        found["episode"] = ""
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3")
        relative = os.path.join("Show", "01.mp3")
        run = self._find_series(tmp_path, [relative])
        assert run.tally.missed == [relative]
        assert os.listdir(tmp_path / "out") == []

    def test_an_input_cover_image_kept_leaves_the_series_unsought(
            self, tmp_path, found):
        found["series"] = ".jpg"
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3")
        run = _run(tmp_path)
        run.episode_folders["Show"] = False
        self._find_series(tmp_path, [os.path.join("Show", "01.mp3")], run)
        assert found["want_series"] == [False]
        assert os.listdir(tmp_path / "out/Show") == ["01.mp3"]

    def test_under_s_both_are_images(self, tmp_path, found):
        found["series"] = ".jpg"
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3")
        self._find_series(tmp_path, [os.path.join("Show", "01.mp3")],
                          sidecar=True)
        assert sorted(os.listdir(tmp_path / "out/Show")) == ["01.jpg",
                                                             "folder.jpg"]

    def test_a_series_artwork_under_the_minimum_is_not_written(
            self, tmp_path, found, monkeypatch):
        monkeypatch.setattr(find_covers, "image_size",
                            lambda p: (300, 300)
                            if os.path.basename(p).startswith("series")
                            else (1000, 1000))
        found["series"] = ".jpg"
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3")
        self._find_series(tmp_path, [os.path.join("Show", "01.mp3")],
                          min_pixels=QUARTER_MP)
        assert os.listdir(tmp_path / "out/Show") == ["01.mp3"]

    def test_a_run_batches_a_series_and_leaves_the_rest_one_by_one(
            self, tmp_path):
        run = _run(tmp_path)
        run.episode_folders["Show"] = True
        run.albums["Album"] = ["Album/01.mp3"]
        wanted = ["Album", os.path.join("Show", "a.mp3"),
                  os.path.join("Other", "x.mp3"), os.path.join("Show", "b.mp3")]
        assert run.batches(wanted) == [
            (None, ["Album"]),
            ("Show", [os.path.join("Show", "a.mp3"),
                      os.path.join("Show", "b.mp3")]),
            (None, [os.path.join("Other", "x.mp3")])]

    def _find_album(self, tmp_path, folder, tracks, **options):
        run = _run(tmp_path, **options)
        run.albums[folder] = tracks
        scratch = tmp_path / "scratch"
        scratch.mkdir(exist_ok=True)
        run._find_in(folder, os.path.join(run.input_dir, folder), str(scratch))
        return run

    def test_an_album_gets_one_folder_image_and_no_copies(self, tmp_path,
                                                          found):
        _touch(tmp_path, "in/Artist/Album/01 One.flac",
               "in/Artist/Album/02 Two.flac", data=b"audio")
        album = os.path.join("Artist", "Album")
        tracks = [os.path.join(album, "01 One.flac"),
                  os.path.join(album, "02 Two.flac")]
        run = self._find_album(tmp_path, album, tracks)

        assert found["book"] == [str(tmp_path / "in/Artist/Album")]
        # Looked for as the whole album, by all its tracks' length, with the
        # folders the run was given as clues.
        assert found["seconds"] == [7200.0]
        assert found["roots"] == [str(tmp_path / "in")]
        assert run.tally.beside == [album]
        assert os.listdir(tmp_path / "out/Artist/Album") == ["folder.jpg"]
        assert (tmp_path / "out/Artist/Album/folder.jpg").read_bytes() \
            == b"JPEG"
        assert sorted(os.listdir(tmp_path / "in/Artist/Album")) \
            == ["01 One.flac", "02 Two.flac"]

    def test_an_album_keeps_a_png_as_one(self, tmp_path, found):
        found["suffix"] = ".png"
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3")
        self._find_album(tmp_path, "Album", [os.path.join("Album", "01.mp3"),
                                             os.path.join("Album", "02.mp3")])
        assert os.listdir(tmp_path / "out/Album") == ["folder.png"]

    def test_an_album_at_the_top_writes_into_the_output_itself(
            self, tmp_path, found):
        _touch(tmp_path, "in/01.mp3", "in/02.mp3")
        self._find_album(tmp_path, "", ["01.mp3", "02.mp3"])
        assert os.listdir(tmp_path / "out") == ["folder.jpg"]

    def test_a_small_album_cover_is_replaced_only_by_a_larger_one(
            self, tmp_path, found, monkeypatch):
        monkeypatch.setattr(find_covers, "image_size", lambda _p: (300, 300))
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3")
        run = _run(tmp_path, QUARTER_MP)
        run.albums["Album"] = ["01.mp3", "02.mp3"]
        run.replacing["Album"] = (400, 400)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        run._find_in("Album", str(tmp_path / "in/Album"), str(scratch))
        assert run.tally.too_small == ["Album"]
        assert not (tmp_path / "out/Album").exists()

    def test_an_album_without_a_cover_gets_none_under_the_minimum(
            self, tmp_path, found, monkeypatch):
        monkeypatch.setattr(find_covers, "image_size", lambda _p: (400, 400))
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3")
        run = self._find_album(tmp_path, "Album", ["01.mp3", "02.mp3"],
                               min_pixels=QUARTER_MP)
        assert run.tally.too_small == ["Album"]
        assert run.tally.beside == []
        assert not (tmp_path / "out/Album").exists()

    def test_a_sidecar_is_named_after_its_file(self, tmp_path, found):
        _touch(tmp_path, "in/Show/Episode.mp3", "in/Show/Other.mp3",
               data=b"audio")
        run = _run(tmp_path, sidecar=True)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        relative = os.path.join("Show", "Episode.mp3")
        run._find_in(relative, os.path.join(run.input_dir, relative),
                     str(scratch))
        assert run.tally.beside == [relative]
        assert run.tally.embedded == []
        assert os.listdir(tmp_path / "out/Show") == ["Episode.jpg"]

    def test_an_image_of_another_kind_is_turned_into_a_jpeg(
            self, tmp_path, found, monkeypatch):
        found["suffix"] = ".webp"
        converted = []

        def convert(argv, **_kw):
            converted.append(argv)
            with open(argv[-1], "wb") as handle:
                handle.write(b"JPEG")
            return 0

        monkeypatch.setattr(covercheck.toolcapture, "run", convert)
        _touch(tmp_path, "in/Show/Episode.mp3", "in/Show/Other.mp3")
        run = _run(tmp_path, sidecar=True)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        relative = os.path.join("Show", "Episode.mp3")
        run._find_in(relative, os.path.join(run.input_dir, relative),
                     str(scratch))
        assert len(converted) == 1
        assert os.listdir(tmp_path / "out/Show") == ["Episode.jpg"]


class TestAlbums:
    @pytest.mark.parametrize("name", [
        "01 One.flac", "1-03 Three.mp3", "CD2-04 Four.mp3",
        "Disc 1 - 05 Five.mp3", "03. Three.opus", "Track 07.m4a", "07.mp3",
        "12_Twelve.ogg"])
    def test_a_name_opening_with_a_track_number_is_a_track(self, name):
        assert find_covers.is_track_name(name)

    @pytest.mark.parametrize("name", [
        "2019-05-01 Episode.mp3", "Episode 3.mp3", "The 39 Steps.mp3",
        "1984 Chapter.mp3", "Intro.mp3"])
    def test_any_other_name_is_not(self, name):
        assert not find_covers.is_track_name(name)

    def test_numbered_tracks_are_an_album(self, tmp_path):
        assert find_covers.is_album(str(tmp_path), ["01 A.mp3", "02 B.mp3",
                                                    "Bonus.mp3"],
                                    probe=lambda _p: pytest.fail("probed"))

    def test_one_file_is_never_an_album(self, tmp_path):
        assert not find_covers.is_album(str(tmp_path), ["01 A.mp3"])

    @pytest.mark.parametrize("last,expected", [
        ({"album": "Blue Hour", "track": "9"}, True),
        ({"album": "Other", "track": "9"}, False),
        ({"album": "Blue Hour"}, False)])
    def test_unnumbered_names_are_an_album_by_their_tags(self, tmp_path,
                                                         last, expected):
        tags = {"A.mp3": {"album": "blue hour", "track": "1/9"}, "Z.mp3": last}
        assert find_covers.is_album(
            str(tmp_path), ["Z.mp3", "A.mp3"],
            probe=lambda path: tags[os.path.basename(path)]) is expected

    @pytest.mark.parametrize("first,last,whole", [
        ((4200.0, 0), (4500.0, 0), True),     # two CD-long volumes
        ((900.0, 12), (800.0, 9), True),      # each chaptered
        ((240.0, 0), (2700.0, 0), False),     # one long closing track
        ((240.0, 0), (300.0, 2), False),      # a chapter or two is no whole
        ((0.0, 0), (0.0, 0), False)])         # nothing could be read
    def test_tracks_too_whole_to_be_tracks(self, tmp_path, first, last, whole):
        shape = {"01 One.m4b": first, "05 Five.m4b": (300.0, 0),
                 "09 Nine.m4b": last}
        why = find_covers.whole_of_its_own(
            str(tmp_path), ["09 Nine.m4b", "05 Five.m4b", "01 One.m4b"],
            measure=lambda path: shape[os.path.basename(path)])
        assert bool(why) is whole

    @pytest.mark.parametrize("first,last,whole", [
        ((2000.0, 0), (2100.0, 0), True),     # over 30 minutes each
        ((1700.0, 0), (1750.0, 0), False)])   # under
    def test_the_episode_length_is_30_minutes(self, tmp_path, first, last,
                                              whole):
        shape = {"01 One.mp3": first, "02 Two.mp3": last}
        why = find_covers.whole_of_its_own(
            str(tmp_path), ["01 One.mp3", "02 Two.mp3"],
            measure=lambda path: shape[os.path.basename(path)])
        assert bool(why) is whole

    @pytest.mark.parametrize("minutes,whole", [("60", False), ("20", True),
                                               ("0", False)])
    def test_the_episode_length_is_a_setting(self, tmp_path, monkeypatch,
                                             minutes, whole):
        monkeypatch.setenv("findCoversEpisodeMinutes", minutes)
        why = find_covers.whole_of_its_own(
            str(tmp_path), ["01 One.mp3", "02 Two.mp3"],
            measure=lambda _path: (2000.0, 0))
        assert bool(why) is whole

    # 13 files of 25 minutes run 5.4 hours: no one album. An audiobook
    # ripped to 100 tracks of 4 minutes runs as long, but stays one.
    @pytest.mark.parametrize("count,seconds,whole", [
        (13, 1500.0, True), (11, 1500.0, False), (100, 240.0, False)])
    def test_many_hours_together_are_a_series(self, tmp_path, count, seconds,
                                              whole):
        names = ["%03d Part.mp3" % n for n in range(1, count + 1)]
        why = find_covers.whole_of_its_own(
            str(tmp_path), names, measure=lambda _path: (seconds, 0))
        assert bool(why) is whole
        if whole:
            assert why == "its tracks run 5.4 hours together"

    @pytest.mark.parametrize("hours,whole", [("4", True), ("6", False),
                                             ("0", False)])
    def test_the_series_hours_are_a_setting(self, tmp_path, monkeypatch,
                                            hours, whole):
        monkeypatch.setenv("findCoversSeriesHours", hours)
        names = ["%02d Part.mp3" % n for n in range(1, 12)]
        why = find_covers.whole_of_its_own(
            str(tmp_path), names, measure=lambda _path: (1500.0, 0))
        assert bool(why) is whole

    def test_a_series_of_wholes_is_looked_for_file_by_file(
            self, tmp_path, monkeypatch, no_embedded):
        monkeypatch.setattr(find_covers, "length_and_chapters",
                            lambda _p: (4500.0, 14))
        _touch(tmp_path, "in/Series/01 One.m4b", "in/Series/02 Two.m4b")
        run = _run(tmp_path)
        assert self._plan(run) == [os.path.join("Series", "01 One.m4b"),
                                   os.path.join("Series", "02 Two.m4b")]
        assert run.albums == {}

    def test_length_and_chapters_reads_ffprobe(self, monkeypatch):
        said = ['{"chapters": [{}, {}, {}], "format": {"duration": "4321.5"}}',
                "not json"]
        monkeypatch.setattr(toolcapture, "stdout_of",
                            lambda *_a, **_k: said.pop(0))
        assert find_covers.length_and_chapters("x.m4b") == (4321.5, 3)
        assert find_covers.length_and_chapters("x.m4b") == (0.0, 0)

    @pytest.fixture
    def embedded(self, monkeypatch):
        monkeypatch.setattr(onlinecover, "has_embedded_cover",
                            lambda _path: True)

    def _plan(self, run, ignore=False):
        return run.plan(find_covers.audio_files(run.input_dir), ignore)

    def test_an_album_is_looked_for_once_whatever_its_tracks_carry(
            self, tmp_path, embedded):
        _touch(tmp_path, "in/Album/01 A.mp3", "in/Album/02 B.mp3",
               "in/Album/03 C.wav", "in/Lone/Talk.mp3")
        run = _run(tmp_path)
        assert self._plan(run) == ["Album"]
        assert run.albums == {"Album": [os.path.join("Album", "01 A.mp3"),
                                        os.path.join("Album", "02 B.mp3"),
                                        os.path.join("Album", "03 C.wav")]}
        assert run.label("Album") == "Album (album of 3 tracks)"
        # The lone file carries its own, so it is left alone.
        assert run.tally.own_cover == 1

    @pytest.mark.parametrize("image", ["folder.jpg", "Cover.png",
                                       "front.webp"])
    def test_an_album_with_a_cover_image_is_left_alone_unless_told(
            self, tmp_path, no_embedded, image):
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3",
               "in/Album/" + image)
        run = _run(tmp_path)
        assert self._plan(run) == []
        assert run.tally.album_cover == 1
        assert self._plan(_run(tmp_path), ignore=True) == ["Album"]

    def test_a_track_named_image_is_no_album_cover(self, tmp_path,
                                                   no_embedded):
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3",
               "in/Album/01.jpg")
        assert self._plan(_run(tmp_path)) == ["Album"]

    def test_an_album_written_before_is_not_looked_for_again(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3",
               "out/Album/Folder.PNG")
        run = _run(tmp_path)
        assert self._plan(run) == []
        assert run.tally.done_before == 1

    def test_an_album_whose_tracks_were_each_done_before_is_not_looked_for(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3",
               "out/Album/01.jpg", "out/Album/02.jpg")
        run = _run(tmp_path)
        assert self._plan(run) == []
        assert run.tally.done_before == 1

    def test_an_album_with_only_some_tracks_done_is_looked_for(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3",
               "out/Album/01.jpg")
        assert self._plan(_run(tmp_path)) == ["Album"]

    def test_per_track_skips_the_tracks_of_an_album_written_before(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3",
               "out/Album/folder.jpg")
        run = _run(tmp_path, per_track=True)
        assert self._plan(run) == []
        assert run.tally.done_before == 2

    def test_a_small_album_cover_is_looked_past(self, tmp_path, no_embedded,
                                                monkeypatch):
        monkeypatch.setattr(find_covers, "image_size", lambda _p: (200, 200))
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3",
               "in/Album/folder.jpg")
        run = _run(tmp_path, QUARTER_MP)
        assert self._plan(run) == ["Album"]
        assert run.replacing == {"Album": (200, 200)}

    def test_per_track_looks_for_each_track_by_itself(self, tmp_path,
                                                      no_embedded):
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3")
        run = _run(tmp_path, per_track=True)
        assert self._plan(run) == [os.path.join("Album", "01.mp3"),
                                   os.path.join("Album", "02.mp3")]
        assert run.albums == {}

    def test_an_album_is_not_held_to_the_minimums(self, tmp_path,
                                                  no_embedded, monkeypatch):
        monkeypatch.setattr(onlinecover, "media_seconds", lambda _p: 10.0)
        _touch(tmp_path, "in/Album/01.mp3", "in/Album/02.mp3")
        run = _run(tmp_path, min_seconds=600, min_bytes=10_000_000)
        assert self._plan(run) == ["Album"]


class TestEpisodes:
    @pytest.mark.parametrize("name,episode", [
        ("20240105 Kites.mp3", True), ("2024-01-05 Kites.mp3", True),
        ("2024.01.05.opus", True), ("Kites [aB3_x-9QzK1].m4a", True),
        ("01 Kites.mp3", False), ("1984 Chapter.mp3", False),
        ("2024-13-05 Kites.mp3", False)])
    def test_an_episode_is_named_by_its_date_or_its_video(self, name,
                                                          episode):
        assert find_covers.is_episode_name(name) is episode

    def _plan(self, run, ignore=False):
        return run.plan(find_covers.audio_files(run.input_dir), ignore)

    def test_dated_files_are_episodes_and_a_folder_image_no_cover_of_theirs(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/Show/20240105 One.mp3",
               "in/Show/20240112 Two.mp3", "in/Show/folder.jpg")
        run = _run(tmp_path)
        assert self._plan(run) == [os.path.join("Show", "20240105 One.mp3"),
                                   os.path.join("Show", "20240112 Two.mp3")]
        # The folder image is the series' artwork: it is not looked for.
        assert run.episode_folders == {"Show": False}
        assert run.tally.folder_cover == 0
        run = _run(tmp_path)
        self._plan(run, ignore=True)
        assert run.episode_folders == {"Show": True}

    def test_an_image_named_after_an_episode_is_its_cover(self, tmp_path,
                                                          no_embedded):
        _touch(tmp_path, "in/Show/20240105 One.mp3",
               "in/Show/20240105 One.jpg", "in/Show/20240112 Two.mp3")
        run = _run(tmp_path)
        assert self._plan(run) == [os.path.join("Show", "20240112 Two.mp3")]
        assert run.tally.folder_cover == 1

    def test_the_series_cover_in_the_output_leaves_episodes_to_look_for(
            self, tmp_path, no_embedded):
        _touch(tmp_path, "in/Show/20240105 One.mp3",
               "in/Show/20240112 Two.mp3", "out/Show/folder.jpg",
               "out/Show/20240112 Two.jpg")
        run = _run(tmp_path)
        assert self._plan(run) == [os.path.join("Show", "20240105 One.mp3")]
        assert run.tally.done_before == 1

    def test_unnamed_wholes_are_episodes_too(self, tmp_path, monkeypatch,
                                             no_embedded):
        monkeypatch.setattr(find_covers, "length_and_chapters",
                            lambda _p: (3000.0, 0))
        _touch(tmp_path, "in/Series/Volume One.m4b",
               "in/Series/Volume Two.m4b")
        run = _run(tmp_path)
        self._plan(run)
        assert run.episode_folders == {"Series": True}

    def test_other_files_side_by_side_are_no_episodes(self, tmp_path,
                                                      monkeypatch, no_embedded):
        monkeypatch.setattr(find_covers, "length_and_chapters",
                            lambda _p: (240.0, 0))
        _touch(tmp_path, "in/Singles/Kites.mp3", "in/Singles/Rain.mp3",
               "in/Singles/folder.jpg")
        run = _run(tmp_path)
        assert self._plan(run) == []
        assert run.episode_folders == {}
        assert run.tally.folder_cover == 2

    def test_per_track_leaves_an_albums_tracks_no_episodes(
            self, tmp_path, monkeypatch, no_embedded):
        monkeypatch.setattr(find_covers, "length_and_chapters",
                            lambda _p: (240.0, 0))
        _touch(tmp_path, "in/Album/01 A.mp3", "in/Album/02 B.mp3")
        run = _run(tmp_path, per_track=True)
        assert len(self._plan(run)) == 2
        assert run.episode_folders == {}


class TestMinimums:
    def test_a_file_under_the_size_is_left_alone(self, tmp_path, no_embedded):
        _touch(tmp_path, "in/small.mp3", data=b"x" * 10)
        _touch(tmp_path, "in/large.mp3", data=b"x" * 2000)
        run = _run(tmp_path, min_bytes=1000)
        assert not run.wanted("small.mp3", True)
        assert run.wanted("large.mp3", True)
        assert run.tally.below_minimum == 1

    @pytest.mark.parametrize("seconds,wanted", [
        (30.0, False), (600.0, True), (0.0, True)])
    def test_a_file_under_the_length_is_left_alone(self, tmp_path,
                                                   no_embedded, monkeypatch,
                                                   seconds, wanted):
        monkeypatch.setattr(onlinecover, "media_seconds", lambda _p: seconds)
        _touch(tmp_path, "in/track.mp3")
        run = _run(tmp_path, min_seconds=300)
        assert run.wanted("track.mp3", True) is wanted

    def test_no_minimum_reads_no_length(self, tmp_path, no_embedded,
                                        monkeypatch):
        monkeypatch.setattr(onlinecover, "media_seconds",
                            lambda _p: pytest.fail("probed"))
        _touch(tmp_path, "in/track.mp3")
        assert _run(tmp_path).wanted("track.mp3", True)


class TestSidecarWanted:
    def test_any_format_can_have_one(self, tmp_path, no_embedded):
        _touch(tmp_path, "in/track.wav")
        run = _run(tmp_path, sidecar=True)
        assert run.wanted("track.wav", True)
        assert run.tally.cannot_carry == 0

    def test_one_written_before_is_not_looked_for_again(self, tmp_path,
                                                        no_embedded):
        _touch(tmp_path, "in/a/track.mp3", "out/a/track.png")
        run = _run(tmp_path, sidecar=True)
        assert not run.wanted(os.path.join("a", "track.mp3"), True)
        assert run.tally.done_before == 1

    def test_an_embedded_copy_from_before_counts(self, tmp_path,
                                                 monkeypatch):
        monkeypatch.setattr(onlinecover, "has_embedded_cover",
                            lambda path: os.sep + "out" + os.sep in path)
        _touch(tmp_path, "in/track.mp3", "out/track.mp3")
        assert not _run(tmp_path, sidecar=True).wanted("track.mp3", True)


class TestTheRun:
    """The folders are checked beside the search, which starts on the first
    one with something to look for while the rest are still being checked."""

    FOLDERS = ("A", "B", "C")

    def _tree(self, tmp_path):
        _touch(tmp_path, *("in/%s/%s.mp3" % (f, f) for f in self.FOLDERS))
        return find_covers.audio_files(str(tmp_path / "in"))

    def _lines(self, monkeypatch):
        lines: list = []
        monkeypatch.setattr(find_covers, "log", lines.append)
        monkeypatch.setattr(runlog, "result", lines.append)
        return lines

    def test_the_search_starts_before_the_rest_is_checked(self, tmp_path,
                                                          monkeypatch):
        relatives = self._tree(tmp_path)
        run = _run(tmp_path)
        lines = self._lines(monkeypatch)
        first_found = threading.Event()
        order: list = []

        def plan_folder(folder, files, _ignore):
            if folder != "A":
                # Held until the first folder has been looked for: a run
                # that checks every folder first would wait here for ever.
                assert first_found.wait(5)
            order.append("checked " + folder)
            return list(files)

        def find(relative):
            order.append("found " + relative)
            first_found.set()

        monkeypatch.setattr(run, "plan_folder", plan_folder)
        monkeypatch.setattr(run, "find", find)
        monkeypatch.setattr(find_covers, "report", lambda *_args: None)
        assert find_covers._run(run, relatives, False, False) == 0
        assert order[:2] == ["checked A", "found " + os.path.join("A", "A.mp3")]
        assert sorted(order) == sorted(
            ["checked " + f for f in self.FOLDERS]
            + ["found " + os.path.join(f, f + ".mp3") for f in self.FOLDERS])
        assert "[1/1+] " + os.path.join("A", "A.mp3") in lines
        assert "[3/3] " + os.path.join("C", "C.mp3") in lines

    def test_a_folder_with_nothing_to_look_for_is_passed_over(
            self, tmp_path, monkeypatch):
        relatives = self._tree(tmp_path)
        run = _run(tmp_path)
        self._lines(monkeypatch)
        found: list = []
        reported: list = []
        monkeypatch.setattr(run, "plan_folder", lambda folder, files, _i:
                            [] if folder == "B" else list(files))
        monkeypatch.setattr(run, "find", found.append)
        monkeypatch.setattr(find_covers, "report",
                            lambda _run, wanted: reported.extend(wanted))
        find_covers._run(run, relatives, False, False)
        expected = [os.path.join("A", "A.mp3"), os.path.join("C", "C.mp3")]
        assert found == expected
        assert reported == expected

    def test_a_dry_run_lists_what_would_be_looked_for(self, tmp_path,
                                                      monkeypatch):
        relatives = self._tree(tmp_path)
        run = _run(tmp_path)
        lines = self._lines(monkeypatch)
        monkeypatch.setattr(run, "plan_folder", lambda folder, files, _i:
                            [] if folder == "B" else list(files))
        monkeypatch.setattr(run, "find", pytest.fail)
        find_covers._run(run, relatives, False, True)
        assert lines[1:] == [os.path.join("A", "A.mp3"),
                             os.path.join("C", "C.mp3"),
                             "2 file(s) or album(s) would be looked for."]


def test_an_mp3_takes_its_cover_in_an_id3_frame(tmp_path):
    from mutagen.id3 import ID3

    audio = tmp_path / "track.mp3"
    audio.write_bytes(b"\x00" * 64)
    cover = tmp_path / "cover.jpg"
    cover.write_bytes(b"\xff\xd8JPEG")
    assert mutagentags.embed_cover(str(audio), str(cover)) == 0
    assert mutagentags.embed_cover(str(audio), str(cover)) == 0
    frames = ID3(str(audio)).getall("APIC")
    assert [frame.data for frame in frames] == [b"\xff\xd8JPEG"]


class TestModelStraightAway:
    """Under -A a model searches straight away, where one can search and one
    can look; the catalogues are asked first otherwise."""

    @pytest.fixture
    def roster(self, monkeypatch):
        from medialib.lib import aicover, llmroster, runcontext
        models = {llmroster.COVER_SEARCH: ["searcher"],
                  llmroster.COVER_LOOK: ["looker"]}
        monkeypatch.setattr(
            llmroster, "optional",
            lambda task: (models[task], "" if models[task] else "none for it"))
        monkeypatch.setattr(aicover, "enabled", lambda: True)
        monkeypatch.setattr(runcontext, "get", lambda name: "1")
        return models

    def test_under_a_with_both_models(self, roster):
        assert covercheck.model_straight_away() == (True, "")

    def test_not_without_a(self, roster, monkeypatch):
        from medialib.lib import runcontext
        monkeypatch.setattr(runcontext, "get", lambda name: "")
        assert covercheck.model_straight_away() == (False, "")

    def test_not_without_a_model_that_looks(self, roster):
        from medialib.lib import llmroster
        roster[llmroster.COVER_LOOK] = []
        straight, why = covercheck.model_straight_away()
        assert not straight
        assert why.startswith("none for ")

    def test_not_with_the_setting_off(self, roster, monkeypatch):
        from medialib.lib import aicover
        monkeypatch.setattr(aicover, "enabled", lambda: False)
        assert covercheck.model_straight_away() == (
            False, "the coverSearchLlm setting is off")


# --- the fail log ---------------------------------------------------------------

class TestFailLog:
    """What no cover was written for, kept per input folder so a rerun can
    look for it again (-f) or leave it alone (-k)."""

    @pytest.fixture
    def searched(self, tmp_path, monkeypatch):
        """The search stood in for: each file's outcome by its stem, and
        what it tried said the way the real search says it."""
        outcomes = {}
        counter = iter(range(1000))

        def scratch_dir(_label, *a, **k):
            path = tmp_path / ("scratch%d" % next(counter))
            path.mkdir()
            return str(path), 0

        def track_image(source, seconds, dest_dir, search=None, **kw):
            coverattempts.catalogue("itunes",
                                    "https://itunes.apple.com/search?x")
            outcome = outcomes.get(os.path.splitext(
                os.path.basename(source))[0], "")
            if outcome == "model":
                coverattempts.model_asked("searcher")
                coverattempts.model_offered(["https://www.shop.example/p/1",
                                             "https://img.example/a.jpg"])
                return ""
            if outcome == "found":
                image = os.path.join(dest_dir, "online.jpg")
                with open(image, "wb") as handle:
                    handle.write(b"JPEG")
                return image
            coverattempts.no_model("no -A")
            return ""

        def embed(track, target, image, cover, *args, **kwargs):
            with open(target, "ab") as handle:
                handle.write(b"+cover")
            return 0

        monkeypatch.setattr(find_covers.ramscratch, "ram_scratch_dir",
                            scratch_dir)
        def no_book(*_a, **_k):
            raise AssertionError("no book is looked for here")

        monkeypatch.setattr(onlinecover, "track_image", track_image)
        monkeypatch.setattr(thumbnails, "online_book_cover", no_book)
        monkeypatch.setattr(onlinecover, "media_seconds", lambda _p: 60.0)
        monkeypatch.setattr(onlinecover, "media_channels", lambda _p: 1)
        monkeypatch.setattr(thumbnails, "embed_cover_file", embed)
        return outcomes

    def _run_with_log(self, tmp_path, readonly=False):
        run = _run(tmp_path)
        run.fails = find_covers.FailLog.for_input(
            str(tmp_path / "scripts"), str(tmp_path / "in"), readonly)
        return run

    def _rows(self, run):
        with open(run.fails.path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        assert "\t".join(find_covers.FAIL_COLUMNS) in lines
        assert "# input: " + run.input_dir in lines
        return [dict(zip(find_covers.FAIL_COLUMNS, line.split("\t"),
                         strict=True))
                for line in lines[lines.index(
                    "\t".join(find_covers.FAIL_COLUMNS)) + 1:]]

    def test_it_lies_under_logs_named_after_the_input(self, tmp_path):
        run = self._run_with_log(tmp_path)
        assert run.fails.path == str(
            tmp_path / "scripts" / "logs" / "find-covers"
            / "find-covers-failed-in.tsv")

    def test_a_file_not_found_is_listed_with_what_was_tried(
            self, tmp_path, searched):
        searched.update({"a": "", "b": "model"})
        _touch(tmp_path, "in/x/a.mp3", "in/x/z.mp3", "in/y/b.mp3", "in/y/z.mp3")
        run = self._run_with_log(tmp_path)
        run.find(os.path.join("x", "a.mp3"))
        run.find(os.path.join("y", "b.mp3"))
        first, second = self._rows(run)
        assert first["what"] == os.path.join("x", "a.mp3")
        assert first["kind"] == "track"
        assert first["outcome"] == "no cover found"
        assert first["search"] == "code"
        assert first["catalogues"] == "itunes (itunes.apple.com)"
        assert first["model"] == "not asked: no -A"
        assert first["model sites"] == ""
        assert first["when"][:4].isdigit() and "T" in first["when"]
        assert second["search"] == "code+AI"
        assert second["model"] == "searcher"
        assert second["model sites"] == "shop.example, img.example"

    def test_a_cover_found_later_takes_it_off_and_an_empty_log_goes(
            self, tmp_path, searched):
        _touch(tmp_path, "in/x/a.mp3", "in/x/z.mp3")
        run = self._run_with_log(tmp_path)
        run.find(os.path.join("x", "a.mp3"))
        assert os.path.isfile(run.fails.path)
        searched["a"] = "found"
        rerun = self._run_with_log(tmp_path)
        assert os.path.join("x", "a.mp3") in rerun.fails
        rerun.find(os.path.join("x", "a.mp3"))
        assert not os.path.exists(rerun.fails.path)

    def test_one_found_in_the_output_since_drops_off(self, tmp_path,
                                                     searched, no_embedded):
        _touch(tmp_path, "in/x/a.mp3", "in/x/z.mp3")
        self._run_with_log(tmp_path).find(os.path.join("x", "a.mp3"))
        _touch(tmp_path, "out/x/a.jpg")
        rerun = self._run_with_log(tmp_path)
        assert not rerun.wanted(os.path.join("x", "a.mp3"), False)
        assert not os.path.exists(rerun.fails.path)

    @pytest.mark.parametrize("found", [True, False])
    def test_r_looks_past_the_one_there_and_replaces_it_once_found(
            self, tmp_path, searched, no_embedded, found):
        _touch(tmp_path, "in/x/a.mp3", "in/x/z.mp3")
        _touch(tmp_path, "out/x/a.png", data=b"old")
        marker = tmp_path / "start"
        marker.touch()
        searched["a"] = "found" if found else ""
        relative = os.path.join("x", "a.mp3")
        run = self._run_with_log(tmp_path)
        run.sidecar = True
        assert not run.wanted(relative, False)
        run.again = redo.Redo("find-covers", str(tmp_path), ["covers"])
        run.run_marker = str(marker)
        assert run.wanted(relative, False)
        run.find(relative)
        assert [path.suffix for path in sorted((tmp_path / "out/x").iterdir())
                ] == ([".jpg"] if found else [".png"])
        # A run stopped here goes on with the others.
        run.again = redo.Redo("find-covers", str(tmp_path), ["covers"])
        assert run.wanted(relative, False) != found

    def test_minus_f_looks_for_the_failed_only_and_k_leaves_them(
            self, tmp_path, searched):
        _touch(tmp_path, "in/x/a.mp3", "in/x/z.mp3")
        self._run_with_log(tmp_path).find(os.path.join("x", "a.mp3"))
        wanted = [os.path.join("x", "a.mp3"), os.path.join("y", "b.mp3")]
        run = self._run_with_log(tmp_path)
        assert find_covers.by_fail_log(run, wanted, "f") == [wanted[0]]
        assert find_covers.by_fail_log(run, wanted, "k") == [wanted[1]]
        assert run.tally.failed_before == 1
        assert find_covers.by_fail_log(run, wanted, "") == wanted

    def test_another_folder_of_the_same_name_gets_a_log_of_its_own(
            self, tmp_path, searched):
        _touch(tmp_path, "in/x/a.mp3", "in/x/z.mp3")
        run = self._run_with_log(tmp_path)
        run.find(os.path.join("x", "a.mp3"))
        other = tmp_path / "elsewhere" / "in"
        other.mkdir(parents=True)
        theirs = find_covers.FailLog.for_input(str(tmp_path / "scripts"),
                                               str(other))
        assert theirs.path.endswith("find-covers-failed-in (2).tsv")
        assert not theirs.entries
        again = find_covers.FailLog.for_input(str(tmp_path / "scripts"),
                                              run.input_dir)
        assert again.path == run.fails.path

    def test_a_dry_run_writes_no_log(self, tmp_path, searched):
        _touch(tmp_path, "in/x/a.mp3", "in/x/z.mp3")
        run = self._run_with_log(tmp_path, readonly=True)
        run.find(os.path.join("x", "a.mp3"))
        assert not os.path.exists(run.fails.path)

    def test_each_episode_keeps_its_own_search_and_the_series(
            self, tmp_path, searched, monkeypatch):
        _touch(tmp_path, "in/Show/01.mp3", "in/Show/02.mp3")
        sources = [str(tmp_path / "in" / "Show" / name)
                   for name in ("01.mp3", "02.mp3")]

        def series_images(episodes, dest_dir, search=None, **kw):
            coverattempts.catalogue("podcasts", "https://show.example/s")
            for source, _seconds, _stereo in episodes:
                with coverattempts.about(source):
                    coverattempts.catalogue(
                        "youtube", "https://youtube.com/" + source[-6:-4])
            with coverattempts.about(*(s for s, _a, _b in episodes)):
                coverattempts.model_asked("searcher")
            with coverattempts.about(sources[1]):
                coverattempts.model_offered(["https://pod.example/ep2"])
            return {}, ""

        monkeypatch.setattr(onlinecover, "series_images", series_images)
        run = self._run_with_log(tmp_path)
        run.episode_folders["Show"] = True
        run.find_series("Show", [os.path.join("Show", "01.mp3"),
                                 os.path.join("Show", "02.mp3")])
        first, second = self._rows(run)
        assert first["kind"] == second["kind"] == "episode"
        assert first["catalogues"] == "youtube (youtube.com), " \
            "podcasts (show.example)"
        assert first["search"] == second["search"] == "code+AI"
        assert first["model sites"] == ""
        assert second["model sites"] == "pod.example"


def test_a_search_of_the_model_alone_is_ai():
    attempt = coverattempts.Attempt(models=["searcher"])
    assert find_covers.failure_from("a.mp3", "track", "no cover found",
                                    attempt).search == "AI"
    assert find_covers.failure_from("a.mp3", "track", "no cover found",
                                    None).search == "none"


class TestCoverAttempts:
    def test_nothing_is_kept_outside_a_recording(self):
        coverattempts.catalogue("itunes", "https://itunes.apple.com/x")
        with coverattempts.recording() as trail:
            pass
        assert trail == {}

    def test_one_search_for_several_is_kept_for_each(self):
        with coverattempts.recording() as trail:
            with coverattempts.about("a", "b"):
                coverattempts.model_asked("m", "timed out")
            coverattempts.no_model("off")
        assert trail["a"].models == trail["b"].models == ["m (timed out)"]
        assert trail[""].no_model == "off"
        assert not trail[""].asked_a_model


class TestJudge:
    """Under -j the covers there are are judged by the rules one found is
    held to, and an unfit one embedded is taken out of a copy."""

    @pytest.fixture
    def held(self, tmp_path, monkeypatch):
        """Files that carry a cover where ``carrying`` says, of the size
        ``sizes`` gives by path, the input's images read the same way."""
        state = {"carrying": set(), "sizes": {}, "judged": [],
                 "verdict": (True, "")}
        input_dir = str(tmp_path / "in")

        def carries(path):
            relative = os.path.relpath(path, input_dir)
            return relative in state["carrying"]

        def carried(source, scratch):
            drawn = os.path.join(scratch, "tempCover.jpg")
            with open(drawn, "w") as handle:
                handle.write(os.path.relpath(source, input_dir))
            return drawn

        def size(path):
            if path.startswith(input_dir):
                key = os.path.relpath(path, input_dir)
            else:
                with open(path) as handle:
                    key = handle.read()
            return state["sizes"].get(key, (1000, 1000))

        def judge_cover(path, name, subject, **_kwargs):
            state["judged"].append(name)
            return state["verdict"]

        monkeypatch.setattr(onlinecover, "has_embedded_cover", carries)
        monkeypatch.setattr(find_covers, "carried_cover", carried)
        monkeypatch.setattr(find_covers, "image_size", size)
        monkeypatch.setattr(covercheck, "image_size", size)
        monkeypatch.setattr(covercheck.aicover, "judge_cover", judge_cover)
        monkeypatch.setattr(mutagentags, "remove_cover", lambda _path: 0)
        monkeypatch.setattr(find_covers.Run, "subject_of",
                            lambda self, what: None)

        def scratch_dir(_name):
            scratch = tmp_path / "scratch"
            scratch.mkdir(exist_ok=True)
            return str(scratch), 0

        monkeypatch.setattr(find_covers.ramscratch, "ram_scratch_dir",
                            scratch_dir)
        return state

    def _judged(self, tmp_path, lookers=(), **options):
        run = _run(tmp_path, min_pixels=QUARTER_MP, **options)
        run.judge_lookers = list(lookers)
        relatives = find_covers.audio_files(str(tmp_path / "in"))
        for one in run.held_covers(relatives):
            run.judge(one)
        return run

    def test_every_cover_there_is_is_judged(self, tmp_path, held):
        _touch(tmp_path, "in/Album/01 One.mp3", "in/Album/02 Two.mp3",
               "in/Album/folder.jpg", "in/Album/02 Two.png",
               "in/Odd/odd.wav", "in/Done/done.mp3", "out/Done/done.mp3")
        held["carrying"] = {os.path.join("Album", "01 One.mp3"),
                            os.path.join("Odd", "odd.wav"),
                            os.path.join("Done", "done.mp3")}
        run = _run(tmp_path)
        found = run.held_covers(find_covers.audio_files(str(tmp_path / "in")))
        assert [one.label for one in found] == [
            "Album (folder.jpg)", os.path.join("Album", "01 One.mp3")
            + " (embedded)", os.path.join("Album", "02 Two.mp3")
            + " (02 Two.png)"]
        assert (run.tally.cannot_carry, run.tally.done_before) == (1, 1)

    def test_a_small_embedded_cover_is_taken_out_of_a_copy(self, tmp_path,
                                                           held):
        _touch(tmp_path, "in/a/small.mp3", "in/b/large.mp3", data=b"audio")
        os.utime(tmp_path / "in/a/small.mp3", (1_000_000, 1_000_000))
        held["carrying"] = {os.path.join("a", "small.mp3"),
                            os.path.join("b", "large.mp3")}
        held["sizes"] = {os.path.join("a", "small.mp3"): (300, 300)}
        run = self._judged(tmp_path)
        copy = tmp_path / "out/a/small.mp3"
        assert copy.read_bytes() == b"audio"
        assert copy.stat().st_mtime == 1_000_000
        assert not (tmp_path / "out/b").exists()
        assert run.tally.stripped == [os.path.join("a", "small.mp3")]
        assert run.tally.kept == 1
        assert os.listdir(tmp_path / "out/a") == ["small.mp3"]

    def test_a_small_cover_image_is_listed_and_nothing_written(
            self, tmp_path, held):
        _touch(tmp_path, "in/Book/book.mp3", "in/Book/cover.jpg")
        held["sizes"] = {os.path.join("Book", "cover.jpg"): (200, 200)}
        run = self._judged(tmp_path)
        assert run.tally.unfit_images == [(
            os.path.join("Book", "cover.jpg"),
            "the cover, 200x200, is under 0.25 megapixels")]
        assert os.listdir(tmp_path / "out") == []

    def test_a_model_that_sees_judges_what_is_large_enough(self, tmp_path,
                                                           held):
        _touch(tmp_path, "in/a/blown.mp3", "in/b/small.mp3")
        held["carrying"] = {os.path.join("a", "blown.mp3"),
                            os.path.join("b", "small.mp3")}
        held["sizes"] = {os.path.join("b", "small.mp3"): (100, 100)}
        held["verdict"] = (False, "a small picture on a large canvas")
        run = self._judged(tmp_path, lookers=["looker"])
        # The small one is unfit by its size alone; the model is not asked.
        assert held["judged"] == ["blown"]
        assert sorted(run.tally.stripped) == [os.path.join("a", "blown.mp3"),
                                              os.path.join("b", "small.mp3")]

    def test_a_model_that_cannot_say_keeps_the_cover(self, tmp_path, held):
        _touch(tmp_path, "in/a/track.mp3")
        held["carrying"] = {os.path.join("a", "track.mp3")}
        held["verdict"] = (None, "no vision model answered")
        run = self._judged(tmp_path, lookers=["looker"])
        assert (run.tally.kept, run.tally.stripped) == (1, [])

    def test_without_a_model_only_the_size_is_judged(self, tmp_path, held):
        _touch(tmp_path, "in/a/track.mp3")
        held["carrying"] = {os.path.join("a", "track.mp3")}
        self._judged(tmp_path)
        assert held["judged"] == []

    def test_a_copy_the_cover_would_not_leave_is_not_written(
            self, tmp_path, held, monkeypatch):
        _touch(tmp_path, "in/a/track.mp3")
        held["carrying"] = {os.path.join("a", "track.mp3")}
        held["sizes"] = {os.path.join("a", "track.mp3"): (10, 10)}
        monkeypatch.setattr(mutagentags, "remove_cover", lambda _path: 1)
        run = self._judged(tmp_path)
        assert run.tally.unstripped == [os.path.join("a", "track.mp3")]
        assert os.listdir(tmp_path / "out/a") == []

    def test_a_dry_run_lists_what_would_be_judged(self, tmp_path, held,
                                                  monkeypatch):
        _touch(tmp_path, "in/a/track.mp3", "in/a/folder.jpg")
        lines: list = []
        monkeypatch.setattr(find_covers, "log", lines.append)
        monkeypatch.setattr(runlog, "result", lines.append)
        run = _run(tmp_path)
        monkeypatch.setattr(run, "judge", pytest.fail)
        find_covers._judge_run(
            run, find_covers.audio_files(str(tmp_path / "in")), True)
        assert lines[1:] == ["a (folder.jpg)", "1 cover(s) would be judged."]

    @pytest.mark.parametrize("letter", ["f", "i", "k", "s", "t"])
    def test_what_has_to_do_with_looking_is_refused(self, tmp_path, letter,
                                                    capsys):
        (tmp_path / "in").mkdir()
        assert find_covers.main(["-j", "-" + letter, str(tmp_path / "in"),
                                 str(tmp_path / "out")]) == 1
        assert "-%s has nothing to do with it" % letter in capsys.readouterr().err
