"""-O multicut: which files are cuts of one film, and what the report says of a map."""

from __future__ import annotations

import os

import pytest

from medialib.cli import ingest_movies_multicut as phase
from medialib.cli.ingest_discs import Clips
from medialib.lib import clioptions, cutmap, plexnames

pytestmark = pytest.mark.pure

FILM = "Harbour Tales (2020) {imdb-tt0000000}"


def _paths(*names, folder="/films/" + FILM):
    return [os.path.join(folder, name + ".mkv") for name in names]


class TestGroups:
    def test_the_editions_in_one_folder(self):
        files = _paths(FILM, FILM + " {edition-Extended}")
        alone = _paths("Salt (2019)", folder="/films/Salt (2019)")
        assert phase.groups([*files, *alone]) == [files]

    @pytest.mark.parametrize("other", [" {edition-AV1}", " {edition-Extended AV1}"])
    def test_a_converted_copy_is_no_cut(self, other):
        assert phase.groups(_paths(FILM, FILM + other)) == []

    def test_the_file_with_every_cut_is_no_cut(self):
        made = plexnames.multi_cut_stem(FILM + " {edition-Extended}")
        assert made == FILM + " {edition-Multi-Cut}"
        assert phase.groups(_paths(FILM, made)) == []
        movie, copy, library = _paths(FILM, FILM + " {edition-Extended}", made)
        assert phase.groups([movie], lambda _movie: [copy, library]) == [[movie, copy]]

    def test_the_parts_of_a_split_film_are_no_cuts(self):
        assert phase.groups(_paths(FILM + " - part1", FILM + " - part2")) == []

    def test_the_library_s_copy_counts_once(self):
        movie, = _paths(FILM)
        copy = "/library/Harbour Tales.mkv"
        assert phase.groups([movie], lambda _movie: [movie, copy, copy]) == [[movie, copy]]


def _span(first, end):
    return cutmap.Span(first, end, first / 24, end / 24)


def _map(insert=True):
    return cutmap.CutMap(
        "/f/long.mkv", "/f/short.mkv",
        (cutmap.Shared(_span(0, 2400), _span(0, 2400)),
         cutmap.Shared(_span(4800, 9600), _span(2400, 7200))),
        (_span(2400, 4800),), () if insert else (_span(7200, 7296),), ("sound", "picture"))


LONG = phase.Cut("/f/long.mkv", "Extended", "hevc", 1920, 1080, "yuv420p10le", "bt709")
SHORT = LONG._replace(path="/f/short.mkv", edition="")


def test_the_report_of_a_scene_left_out():
    assert phase.lines(_map(), LONG, SHORT) == [
        "longer:  long.mkv (Extended)", "shorter: short.mkv (no edition name)",
        "shared: 0:05:00.000 in 2 stretches, by sound and picture",
        "only in the longer cut: 1 scene, 0:01:40.000",
        "  0:01:40.000 - 0:03:20.000  (2400 frames)",
        "could be one file: the shorter cut is the longer one with scenes left out, so no "
        "picture has to be added"]


@pytest.mark.parametrize("insert,backbone,other,said", [
    (False, {}, {}, ["could be one file, with the shorter cut's own scenes added after the "
                     "end: copied as they are"]),
    (False, {}, {"codec": "h264", "pixels": "yuv420p"}, [
        "could be one file, with the shorter cut's own scenes added after the end: encoded "
        "anew, as their codec and bit depth differ"]),
    (False, {"dolby_vision": True}, {}, [
        "could not be one file: the longer cut is Dolby Vision, and the shorter one has "
        "scenes of its own"]),
    (False, {}, {"interlaced": True}, [
        "could not be one file: the shorter cut is interlaced, and has scenes of its own"]),
    (False, {"codec": "mpeg2video"}, {}, [
        "could not be one file: the shorter cut has scenes of its own, which nothing "
        "encodes as mpeg2video"]),
    (True, {"interlaced": True}, {}, ["could not be one file: the longer cut is interlaced"]),
    (True, {"codec": "vc1"}, {}, [
        "could not be one file: the longer cut is VC-1, which nothing encodes"]),
    (True, {}, {"width": 3840, "height": 2160}, [
        "could be one file: the shorter cut is the longer one with scenes left out, so no "
        "picture has to be added",
        "the shorter cut would play at the longer one's 1920x1080; its own file has "
        "3840x2160"])])
def test_whether_they_can_be_joined(insert, backbone, other, said):
    assert phase.how_joined(_map(insert), LONG._replace(**backbone),
                            SHORT._replace(**other)) == said


def test_the_same_cut_twice():
    same = _map()._replace(only_backbone=())
    assert phase.how_joined(same, LONG, SHORT) == ["the same cut twice: nothing to join"]


class TestTheClipsOfADisc:
    LONG, SHORT = Clips(9000, (1, 2, 3, 4)), Clips(8400, (1, 3, 4))
    OTHER = [Clips(9000, (7,)), Clips(1200, (8,))]

    def test_both_films_have_to_be_on_one_disc(self):
        discs = [self.OTHER, [self.SHORT, self.LONG]]
        assert phase.on_one_disc(discs, 9000.4, 8399.2) == (self.LONG, self.SHORT)
        assert phase.on_one_disc(discs, 9000.4, 8390) is None
        assert phase.on_one_disc([[self.LONG], [self.SHORT]], 9000, 8400) is None
        assert phase.on_one_disc([self.OTHER], 9000, 9000) is None

    def test_they_are_evidence_where_they_say_the_same(self):
        found, otherwise = phase._checked(_map(), (self.LONG, self.SHORT))
        assert found.evidence == ("sound", "picture", "disc clips") and not otherwise

    def test_the_report_says_so_where_they_do_not(self):
        found, otherwise = phase._checked(_map(insert=False), (self.LONG, self.SHORT))
        assert found.evidence == ("sound", "picture")
        assert otherwise == ("the disc's clip lists say otherwise: 1 clip only in the "
                             "longer cut, 0 only in the shorter one")


class TestTheSetting:
    @pytest.mark.parametrize("value,on", [("", False), ("off", False), ("report", True)])
    def test_only_report_reports(self, monkeypatch, value, on):
        monkeypatch.setenv("multiCut", value)
        assert phase.wanted() is on

    @pytest.mark.parametrize("value,writes,scenes", [
        ("report", False, False), ("insert", True, False), ("all", True, True)])
    def test_what_is_written(self, monkeypatch, value, writes, scenes):
        monkeypatch.setenv("multiCut", value)
        assert (phase.writes(), phase.adds_scenes()) == (writes, scenes)

    def test_another_value_is_refused(self, monkeypatch):
        monkeypatch.setenv("multiCut", "everything")
        with pytest.raises(clioptions.UsageError, match="off, report, insert or all"):
            phase.wanted()
