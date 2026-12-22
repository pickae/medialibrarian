"""A season's discs - images or disc folders - ripped into its episodes and
extras - medialib.cli.ingest_series_discs. makemkvcon itself is stood in
for: what it reads off a disc is a :class:`Disc`, and a rip is a file
written where it would write one."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_discs
from medialib.cli import ingest_movies_discs as moviediscs
from medialib.cli import ingest_movies_state as runstate
from medialib.cli import ingest_series_discs as seriesdiscs
from medialib.cli.ingest_discs import Source
from medialib.lib import safety
from medialib.lib.discimages import Disc, Title

pytestmark = pytest.mark.fs


def _touch(path, content: bytes = b"x") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(content)
    return str(path)


def _state(tmp_path):
    return runstate.State(script_dir=str(tmp_path / "data"),
                           fragments_file="", skips=safety.RunSkipLog())


def _season_disc(path, *lengths, extras=()):
    """A DVD with episodes of ``lengths`` and then extras of ``extras``
    seconds, numbered in that order."""
    titles = [Title(index, seconds=seconds)
              for index, seconds in enumerate(list(lengths) + list(extras))]
    return Disc(path=str(path), kind="dvd", name="HARBOUR_WATCH", titles=titles)


@pytest.fixture
def ripper(monkeypatch):
    discs: dict = {}
    ripped: list = []

    def read_disc(source):
        return discs.get(source.path)

    def rip(source, item, into):
        ripped.append((os.path.basename(source.path), item.index))
        return _touch(os.path.join(into, "title_t%02d.mkv" % item.index))

    monkeypatch.setattr(ingest_discs, "read_disc", read_disc)
    monkeypatch.setattr(ingest_discs, "rip_title", rip)
    return SimpleNamespace(discs=discs, ripped=ripped)


def _mkvs(folder) -> list[str]:
    return sorted(name for name in os.listdir(folder) if name.endswith(".mkv"))


class TestPlaces:
    @pytest.mark.parametrize("relative,folder,show,season,number", [
        ("Harbour Watch (2005)/Season 1/Disc 2.iso", False,
         "Harbour Watch (2005)", 1, 2),
        ("Harbour.Watch.S02D1.iso", False, "Harbour Watch", 2, 1),
        ("Harbour Watch S03 Disc 1.iso", False, "Harbour Watch", 3, 1),
        ("Harbour.Watch.S02.1080p/Disc 1", True, "Harbour Watch", 2, 1),
        ("Harbour Watch (2005)/Season 02", True, "Harbour Watch (2005)", 2,
         None),
    ])
    def test_show_season_and_disc_are_read(self, tmp_path, relative, folder,
                                           show, season, number):
        root = tmp_path / "Shows"
        place = seriesdiscs.place_of(str(root),
                                     Source(str(root / relative), folder))
        assert place is not None
        assert (os.path.basename(place.show), place.season, place.number) \
            == (show, season, number)

    def test_a_disc_naming_no_season_is_not_a_show_s(self, tmp_path):
        root = tmp_path / "Shows"
        source = Source(str(root / "Harbour Watch (2005) Disc 1.iso"))
        assert seriesdiscs.place_of(str(root), source) is None

    def test_a_season_less_bonus_disc_goes_to_the_show(self, tmp_path):
        root = tmp_path / "Shows"
        source = Source(str(root / "Harbour Watch (2005)" / "Bonus Disc.iso"))
        place = seriesdiscs.place_of(str(root), source)
        assert place is not None
        assert (place.season, place.bonus) == (None, True)

    def test_the_first_episode_a_name_gives_is_read(self, tmp_path):
        root = tmp_path / "Shows"
        place = seriesdiscs.place_of(
            str(root), Source(str(root / "Harbour Watch S01E05-E08.iso")))
        assert place is not None
        assert (place.season, place.first) == (1, 5)


class TestShowsDiscsInAFilmRun:
    def test_a_disc_naming_a_season_is_a_show_s(self, tmp_path):
        root = str(tmp_path / "Films")
        assert ingest_discs.is_a_shows_disc(
            root, Source(os.path.join(root, "Harbour Watch S02 Disc 1.iso")))
        assert ingest_discs.is_a_shows_disc(
            root, Source(os.path.join(root, "Harbour Watch", "Season 2",
                                      "Disc 1.iso")))
        assert not ingest_discs.is_a_shows_disc(
            root, Source(os.path.join(root, "Nightfall Harbour (1987) Disc 2.iso")))

    def test_ingest_movies_leaves_a_show_s_disc_alone(self, tmp_path, ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Harbour Watch S01 Disc 1.iso")
        ripper.discs[image] = _season_disc(image, 2640, 2650)
        moviediscs.rip_discs(_state(tmp_path), str(root))
        assert ripper.ripped == []


class TestRipping:
    def test_a_season_s_discs_are_numbered_on_across_them(self, tmp_path,
                                                          ripper):
        root = tmp_path / "Shows"
        season = root / "Harbour Watch (2005)" / "Season 1"
        one = _touch(season / "Disc 1.iso", b"1")
        two = _touch(season / "Disc 2.iso", b"2")
        # disc 1: three episodes, a "play all" of them, and a featurette
        ripper.discs[one] = _season_disc(one, 2640, 2650, 2600, 7890,
                                         extras=(600,))
        ripper.discs[two] = _season_disc(two, 2620, 2610)
        seriesdiscs.rip_discs(_state(tmp_path), str(root))
        # into the season folder the discs are in, which the layout renames
        assert _mkvs(season) == [
            "Harbour Watch (2005) - s01e%02d.mkv" % number
            for number in range(1, 6)]
        assert os.listdir(season / "Featurettes") == ["Extra 01.mkv"]
        assert ("Disc 1.iso", 3) not in ripper.ripped
        assert sorted(os.listdir(season)) == [
            "Disc 1.iso", "Disc 2.iso", "Featurettes"] + _mkvs(season)

    def test_a_loose_disc_gets_its_show_and_season_folder(self, tmp_path,
                                                          ripper):
        root = tmp_path / "Shows"
        image = _touch(root / "Harbour.Watch.S02D1.iso")
        ripper.discs[image] = _season_disc(image, 2640, 2650)
        seriesdiscs.rip_discs(_state(tmp_path), str(root))
        folder = root / "Harbour Watch" / "Season 02"
        assert sorted(os.listdir(folder)) == [
            "Harbour Watch - s02e01.mkv", "Harbour Watch - s02e02.mkv",
            "Harbour.Watch.S02D1.iso"]
        assert os.listdir(root) == ["Harbour Watch"]

    def test_discs_not_numbered_one_to_n_are_left_alone(self, tmp_path,
                                                        ripper):
        root = tmp_path / "Shows"
        season = root / "Harbour Watch (2005)" / "Season 1"
        one = _touch(season / "Disc 1.iso", b"1")
        three = _touch(season / "Disc 3.iso", b"3")
        ripper.discs[one] = _season_disc(one, 2640)
        ripper.discs[three] = _season_disc(three, 2640)
        seriesdiscs.rip_discs(_state(tmp_path), str(root))
        assert ripper.ripped == []

    def test_a_disc_s_first_episode_is_taken_from_its_name(self, tmp_path,
                                                           ripper):
        root = tmp_path / "Shows"
        image = _touch(root / "Harbour Watch (2005)" / "Season 1"
                       / "Harbour Watch S01E05-E06.iso")
        ripper.discs[image] = _season_disc(image, 2640, 2650)
        seriesdiscs.rip_discs(_state(tmp_path), str(root))
        assert _mkvs(root / "Harbour Watch (2005)" / "Season 1") == [
            "Harbour Watch (2005) - s01e05.mkv",
            "Harbour Watch (2005) - s01e06.mkv"]

    def test_a_bonus_disc_gives_extras_only(self, tmp_path, ripper):
        root = tmp_path / "Shows"
        season = root / "Harbour Watch (2005)" / "Season 1"
        film = _touch(season / "Disc 1.iso", b"1")
        bonus = _touch(season / "Bonus Disc.iso", b"2")
        ripper.discs[film] = _season_disc(film, 2640, 2650)
        ripper.discs[bonus] = _season_disc(bonus, 2700, 2600)
        seriesdiscs.rip_discs(_state(tmp_path), str(root))
        folder = season
        assert _mkvs(folder) == ["Harbour Watch (2005) - s01e01.mkv",
                                 "Harbour Watch (2005) - s01e02.mkv"]
        assert sorted(os.listdir(folder / "Featurettes")) == [
            "Extra 01.mkv", "Extra 02.mkv"]

    def test_a_rerun_rips_nothing_again(self, tmp_path, ripper):
        root = tmp_path / "Shows"
        image = _touch(root / "Harbour.Watch.S02D1.iso")
        ripper.discs[image] = _season_disc(image, 2640, 2650)
        seriesdiscs.rip_discs(_state(tmp_path), str(root))
        ripper.ripped.clear()
        seriesdiscs.rip_discs(_state(tmp_path), str(root))
        assert ripper.ripped == []


class TestTheLayoutAround:
    """A season's disc folders and images, laid out by the series layout
    with their rips: the season folder named Season NN, the discs kept as
    they came - no VOB taken for an episode or an extra."""

    def test_the_series_layout_keeps_the_disc_and_sorts_the_rips(
            self, tmp_path, ripper, monkeypatch):
        from medialib.cli import ingest_series_run as seriesrun
        from medialib.lib import treewalk

        root = tmp_path / "Shows"
        season = root / "Harbour Watch (2005)" / "Season 1"
        disc = season / "Disc 1"
        (disc / "VIDEO_TS").mkdir(parents=True)
        for name in ("VIDEO_TS.IFO", "VTS_01_0.VOB", "VTS_01_1.VOB"):
            (disc / "VIDEO_TS" / name).write_bytes(b"x")
        (disc / "AUDIO_TS").mkdir()
        bonus = season / "Bonus"
        (bonus / "VIDEO_TS").mkdir(parents=True)
        (bonus / "VIDEO_TS" / "VTS_02_1.VOB").write_bytes(b"x")
        ripper.discs[str(disc)] = _season_disc(disc, 2640, 2650)
        ripper.discs[str(bonus)] = _season_disc(bonus, 600)
        monkeypatch.setattr(seriesrun.muxphase, "mkv_mux", lambda root: None)

        state = _state(tmp_path)
        with treewalk.holding_out_discs():
            seriesrun._lay_out(state, str(root))

        folder = root / "Harbour Watch (2005)" / "Season 01"
        assert _mkvs(folder) == ["Harbour Watch (2005) - s01e01.mkv",
                                 "Harbour Watch (2005) - s01e02.mkv"]
        assert sorted(os.listdir(folder / "Disc 1" / "VIDEO_TS")) == [
            "VIDEO_TS.IFO", "VTS_01_0.VOB", "VTS_01_1.VOB"]
        assert os.path.isdir(folder / "Disc 1" / "AUDIO_TS")
        assert os.listdir(folder / "Bonus" / "VIDEO_TS") == ["VTS_02_1.VOB"]
