"""Real files holding several cuts, through everything in medialib.lib that
reads or writes a film's chapters: read by the default cut, and never written.
"""

import re
import shutil
import subprocess

import pytest

from medialib.lib import (
    chapterdb,
    chapters,
    durationcheck,
    editionchapters,
    plexcompare,
)
from tests import multicut

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(any(shutil.which(tool) is None for tool in
                           ("ffmpeg", "ffprobe", "mkvmerge", "mkvextract",
                            "mkvpropedit", "mediainfo")),
                       reason="needs ffmpeg, mkvtoolnix and mediainfo"),
]

SET = chapterdb.ChapterSet("1", "Nordwind", "Blu-Ray", "eng", 5, 12.0,
                           ((0.0, "One"), (5.0, "Two"), (9.0, "Three")))
ROWS = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=One",
        "CHAPTER02=00:00:05.000", "CHAPTER02NAME=Two"]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return multicut.build(tmp_path_factory.mktemp("cuts") / "in" / "film.mkv")


@pytest.fixture
def film(built, tmp_path):
    folder = tmp_path / "Nordwind (1998) {tmdb-1}"
    folder.mkdir()
    return shutil.copy(built, folder / "Nordwind (1998) {tmdb-1}.mkv")


def _extracted(path):
    return subprocess.run(["mkvextract", str(path), "chapters", "-"],
                          check=True, capture_output=True).stdout


def _bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def test_the_editions_are_those_mkvextract_reads(film):
    text = _extracted(film).decode("utf-8-sig")
    found = editionchapters.editions(film)
    assert [cut.name for cut in found] == re.findall(
        "<EditionString>(.*)</EditionString>", text)
    assert [chapter.name for cut in found for chapter in cut.chapters] == \
        re.findall("<ChapterString>(.*)</ChapterString>", text)
    assert ["00:00:%012.9f" % chapter.start for cut in found
            for chapter in cut.chapters] == re.findall(
                "<ChapterTimeStart>(.*)</ChapterTimeStart>", text)


def test_a_plain_remux_and_a_header_edit_keep_them_readable(film, tmp_path):
    before = editionchapters.several(film)
    remuxed = tmp_path / "remuxed.mkv"
    subprocess.run(["mkvmerge", "-q", "-o", str(remuxed), film], check=True)
    assert editionchapters.several(str(remuxed)) == before
    subprocess.run(["mkvpropedit", "-q", str(remuxed), "--edit", "info",
                    "--set", "title=" + "A longer title " * 40], check=True)
    assert editionchapters.several(str(remuxed)) == before


def test_the_film_is_read_by_its_default_cut(film):
    found = chapterdb.existing_chapters(film)
    assert found.seconds == pytest.approx(multicut.DEFAULT_SECONDS)
    assert found.names == multicut.DEFAULT_NAMES
    assert found.starts == multicut.DEFAULT_STARTS
    assert found.editions == 2


def test_the_plex_profile_has_the_default_cuts_length_and_chapters(film):
    profile = plexcompare.read_profile(film)
    assert profile.seconds == pytest.approx(multicut.DEFAULT_SECONDS)
    assert (profile.chapters, profile.named_chapters) == (3, True)
    assert profile.editions == 2


def test_the_running_time_is_the_default_cuts(film):
    assert durationcheck.running_time([film]) == multicut.DEFAULT_SECONDS
    # A conversion is held to all the footage, which it has to keep.
    assert durationcheck.media_duration(film) == pytest.approx(
        multicut.WHOLE_SECONDS, abs=0.2)


def test_a_chapter_set_is_not_written_over_the_cuts(film):
    before = _bytes(film)
    assert not chapterdb.write_chapters(film, SET)
    assert _bytes(film) == before


def test_chapter_rows_are_not_written_over_the_cuts(film, tmp_path):
    before = _bytes(film)
    assert chapters.write_chapters(film, ROWS, str(tmp_path)) == \
        chapters.SEVERAL_EDITIONS
    assert _bytes(film) == before


def test_the_guard_goes_by_what_the_file_is_and_not_by_its_name(film,
                                                                tmp_path):
    renamed = str(shutil.copy(film, tmp_path / "film.mp4"))
    before = _bytes(renamed)
    assert chapters.write_chapters(renamed, ROWS, str(tmp_path)) == \
        chapters.SEVERAL_EDITIONS
    assert _bytes(renamed) == before


@pytest.mark.parametrize("extension, codec", [
    ("opus", "libopus"), ("m4a", "aac")])
def test_audio_taken_out_gets_the_default_cuts_chapters(film, tmp_path,
                                                        extension, codec):
    out = str(tmp_path / ("audio." + extension))
    subprocess.run(["ffmpeg", "-v", "error", "-i", film, "-map", "0:a:0",
                    "-map_chapters", "-1", "-c:a", codec, out], check=True)
    assert chapters.attach_chapters(film, out, str(tmp_path), "") == 0
    rows = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=Harbour",
            "CHAPTER02=00:00:04.000", "CHAPTER02NAME=Crossing",
            "CHAPTER03=00:00:08.000", "CHAPTER03NAME=Landfall"]
    assert chapters.carries_chapters(out, rows)


def test_mkvextract_names_every_edition_in_a_plain_locale(tmp_path,
                                                          monkeypatch):
    """In the C locale it stops at the first title beyond ASCII, unless told
    what to write, and says nothing of the editions after it."""
    first, second = multicut.CUTS
    cuts = [(*first[:3], [(0, 4, "Überfahrt")]), second]
    path = tmp_path / "film.mkv"
    path.write_bytes(multicut.container(multicut.cluster(),
                                        multicut.chapters_element(cuts)))
    monkeypatch.setenv("LC_ALL", "C")
    assert editionchapters.several(str(path)) == ()
    assert editionchapters.holds_several(str(path))
