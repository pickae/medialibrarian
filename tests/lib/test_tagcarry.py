"""Which tags are the work's, which are shared, and which are written."""

from __future__ import annotations

from medialib.lib import mutagentags, tagcarry


def test_only_what_says_something_about_the_work_is_read(monkeypatch):
    monkeypatch.setattr(tagcarry.mediaprobe, "document", lambda *_a: {
        "format": {"tags": {"TITLE": "A Book", "major_brand": "M4A ", "encoder": "x",
                            "CHAPTER001NAME": "One", "LANGUAGE": "English"}},
        "streams": [{"tags": {"language": "eng", "ASIN": " B0TESTTEST ",
                              "handler_name": "Sound"}}]})
    assert tagcarry.tags_of("a.m4b") == {
        "title": "A Book", "language": "English", "asin": "B0TESTTEST"}


def test_an_undetermined_language_is_no_tag(monkeypatch):
    monkeypatch.setattr(tagcarry.mediaprobe, "document",
                        lambda *_a: {"streams": [{"tags": {"language": "und"}}]})
    assert tagcarry.tags_of("a.m4b") == {}


def test_a_book_gets_what_all_its_tracks_say():
    tags = {"1": {"album": "A Book", "title": "Same", "track": "1", "genre": "Novel"},
            "2": {"album": "A Book", "title": "Same", "track": "2"}}
    assert tagcarry.shared(["1", "2"], tags.__getitem__) == {"album": "A Book"}
    assert tagcarry.shared([]) == {}


def test_a_tag_that_is_there_stays(monkeypatch):
    written = []
    monkeypatch.setattr(mutagentags, "add_tags",
                        lambda path, tags: written.append((path, tags)) or 0)
    assert tagcarry.carry({"title": "Old", "asin": "B0TESTTEST"}, "a.opus",
                          lambda _path: {"title": "New"})
    assert written == [("a.opus", {"asin": "B0TESTTEST"})]
    assert tagcarry.carry({"title": "Old"}, "a.opus", lambda _path: {"title": "New"})
    assert len(written) == 1
    assert tagcarry.carry({"title": "Old"}, "a.opus", lambda _path: {"title": "New"},
                          replace=True)
    assert written[1:] == [("a.opus", {"title": "Old"})]


def test_a_file_that_takes_no_tags_is_told(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"x")
    assert not tagcarry.carry({"title": "A"}, str(path), lambda _path: {})
