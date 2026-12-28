"""A disc - an image or a disc folder - ripped into its film and extras -
medialib.cli.ingest_movies_discs. makemkvcon itself is stood in for: what it
reads off a disc is a :class:`Disc`, and a rip is a file written where it
would write one."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_discs
from medialib.cli import ingest_movies_discs as discphase
from medialib.cli import ingest_movies_state as runstate
from medialib.cli.ingest_discs import Source
from medialib.lib import safety
from medialib.lib.discimages import Disc, Title

pytestmark = pytest.mark.fs


def _touch(path, content: bytes = b"x") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(content)
    return str(path)


def _disc_folder(path, kind="bluray") -> str:
    if kind == "dvd":
        _touch(os.path.join(path, "VIDEO_TS", "VIDEO_TS.IFO"), str(path).encode())
        _touch(os.path.join(path, "VIDEO_TS", "VTS_01_1.VOB"))
        os.makedirs(os.path.join(path, "AUDIO_TS"), exist_ok=True)
    else:
        _touch(os.path.join(path, "BDMV", "index.bdmv"), str(path).encode())
        _touch(os.path.join(path, "BDMV", "STREAM", "00055.m2ts"))
    return str(path)


class _Listing:
    def __init__(self, lines=()):
        self.lines = list(lines)
        self.asked = []

    def extras(self, title, year, kind):
        self.asked.append((title, year, kind))
        return self.lines


def _state(tmp_path, listing=()):
    return runstate.State(script_dir=str(tmp_path / "data"),
                           fragments_file="", skips=safety.RunSkipLog(),
                           disc_listing_site=_Listing(listing))


def _disc(path, *titles, kind="bluray", name="NIGHTFALL_HARBOUR"):
    return Disc(path=str(path), kind=kind, name=name, titles=list(titles))


@pytest.fixture
def ripper(monkeypatch):
    """makemkvcon stood in for: ``discs`` answers each disc by its path,
    and every rip writes its file unless the title is in ``failing``."""
    discs: dict = {}
    failing: set = set()
    ripped: list = []
    read: list = []

    def read_disc(source):
        read.append(source.path)
        return discs.get(source.path)

    def rip(source, item, into):
        if (source.path, item.index) in failing:
            return ""
        ripped.append((os.path.basename(source.path), item.index))
        return _touch(os.path.join(into, "title_t%02d.mkv" % item.index))

    monkeypatch.setattr(ingest_discs, "read_disc", read_disc)
    monkeypatch.setattr(ingest_discs, "rip_title", rip)
    return SimpleNamespace(discs=discs, failing=failing, ripped=ripped,
                           read=read)


class TestFinding:
    def test_images_and_disc_folders_are_found(self, tmp_path):
        root = tmp_path / "Films"
        image = _touch(root / "Twin Harbour (1995).iso")
        folder = _disc_folder(root / "Nightfall Harbour (1987)")
        found = ingest_discs.find_discs(str(root))
        assert found == [Source(folder, folder=True), Source(image)]

    def test_the_root_itself_may_be_a_disc(self, tmp_path):
        root = _disc_folder(tmp_path / "Nightfall Harbour (1987)", kind="dvd")
        assert ingest_discs.find_discs(root) == [Source(root, folder=True)]


class TestGrouping:
    def test_a_folder_s_images_are_one_film_named_for_the_folder(self,
                                                                 tmp_path):
        root = tmp_path / "Films"
        one = _touch(root / "Nightfall Harbour (1987)" / "DISC1.iso")
        two = _touch(root / "Nightfall Harbour (1987)" / "DISC2.iso")
        found = discphase.groups(str(root), [Source(one), Source(two)])
        assert [(group.folder, group.stem, group.sources) for group in found] \
            == [(str(root / "Nightfall Harbour (1987)"),
                 "Nightfall Harbour (1987)", [Source(one), Source(two)])]

    def test_loose_images_get_a_folder_per_film(self, tmp_path):
        root = tmp_path / "Films"
        one = _touch(root / "Nightfall Harbour (1987) Disc 1.iso")
        two = _touch(root / "Nightfall Harbour (1987) Disc 2.iso")
        other = _touch(root / "Twin Harbour (1995).iso")
        found = discphase.groups(str(root),
                                 [Source(one), Source(two), Source(other)])
        assert sorted((os.path.basename(group.folder), group.stem,
                       len(group.sources)) for group in found) == [
            ("Nightfall Harbour (1987)", "Nightfall Harbour (1987)", 2),
            ("Twin Harbour (1995)", "Twin Harbour (1995)", 1)]

    def test_a_box_set_folder_of_several_films_is_split(self, tmp_path):
        root = tmp_path / "Films"
        one = _touch(root / "Harbours" / "Nightfall Harbour (1987).iso")
        two = _touch(root / "Harbours" / "Twin Harbour (1995).iso")
        found = discphase.groups(str(root), [Source(one), Source(two)])
        assert sorted(group.folder for group in found) == [
            str(root / "Harbours" / "Nightfall Harbour (1987)"),
            str(root / "Harbours" / "Twin Harbour (1995)")]

    def test_a_disc_folder_is_its_own_film_s_folder(self, tmp_path):
        root = tmp_path / "Films"
        folder = _disc_folder(root / "Nightfall Harbour (1987)")
        found = discphase.groups(str(root), [Source(folder, folder=True)])
        assert [(group.folder, group.stem) for group in found] == [
            (folder, "Nightfall Harbour (1987)")]

    def test_disc_folders_named_for_the_disc_are_their_parent_s(self,
                                                                tmp_path):
        root = tmp_path / "Films"
        one = _disc_folder(root / "Nightfall Harbour (1987)" / "Disc 1")
        two = _disc_folder(root / "Nightfall Harbour (1987)" / "Disc 2")
        found = discphase.groups(str(root), [Source(one, True),
                                             Source(two, True)])
        assert [(group.folder, len(group.sources)) for group in found] == [
            (str(root / "Nightfall Harbour (1987)"), 2)]

    def test_loose_disc_folders_of_one_film_are_one_group(self, tmp_path):
        root = tmp_path / "Films"
        one = _disc_folder(root / "Nightfall Harbour (1987) Disc 1")
        two = _disc_folder(root / "Nightfall Harbour (1987) Disc 2")
        found = discphase.groups(str(root), [Source(one, True),
                                             Source(two, True)])
        assert [(group.folder, len(group.sources)) for group in found] == [
            (str(root / "Nightfall Harbour (1987)"), 2)]


    def test_parts_editions_and_set_discs_of_one_film_are_one_group(
            self, tmp_path):
        root = tmp_path / "Films"
        names = ["Nightfall Harbour (1987) part1.iso",
                 "Nightfall Harbour (1987) Part 2.iso",
                 "Nightfall Harbour (1987) dvd1.iso",
                 "Nightfall Harbour (1987) Bonus Disc.iso",
                 "Nightfall Harbour (1987) {edition-Director's Cut}.iso",
                 "Nightfall Harbour (1987) Extended Edition.iso",
                 "Twin Harbour (1995).iso"]
        sources = [Source(_touch(root / name)) for name in names]
        found = discphase.groups(str(root), sources)
        assert sorted((group.stem, len(group.sources)) for group in found) \
            == [("Nightfall Harbour (1987)", 6), ("Twin Harbour (1995)", 1)]

    def test_a_loose_edition_without_a_year_loses_only_its_tag(self,
                                                               tmp_path):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour {edition-Extended}.iso")
        found = discphase.groups(str(root), [Source(image)])
        assert [group.folder for group in found] == [
            str(root / "Nightfall Harbour")]


class TestRipping:
    def test_a_loose_image_gets_its_film_s_folder(self, tmp_path, ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour (1987).iso")
        ripper.discs[image] = _disc(image, Title(0, seconds=7000))
        discphase.rip_discs(_state(tmp_path), str(root))
        assert os.listdir(root) == ["Nightfall Harbour (1987)"]
        assert sorted(os.listdir(root / "Nightfall Harbour (1987)")) == [
            "Nightfall Harbour (1987).iso", "Nightfall Harbour (1987).mkv"]

    def test_the_parts_of_a_split_film_are_ripped_as_its_parts(
            self, tmp_path, ripper):
        root = tmp_path / "Films"
        one = _touch(root / "Nightfall Harbour (1987) part1.iso", b"1")
        two = _touch(root / "Nightfall Harbour (1987) part2.iso", b"2")
        bonus = _touch(root / "Nightfall Harbour (1987) Bonus Disc.iso", b"3")
        ripper.discs[one] = _disc(one, Title(0, seconds=4000))
        ripper.discs[two] = _disc(two, Title(0, seconds=3500))
        ripper.discs[bonus] = _disc(bonus, Title(0, seconds=4200),
                                    Title(1, seconds=300))
        discphase.rip_discs(_state(tmp_path), str(root))
        folder = root / "Nightfall Harbour (1987)"
        assert sorted(name for name in os.listdir(folder)
                      if name.endswith(".mkv")) == [
            "Nightfall Harbour (1987) part1.mkv",
            "Nightfall Harbour (1987) part2.mkv"]
        assert sorted(os.listdir(folder / "Featurettes")) == [
            "Extra 01.mkv", "Extra 02.mkv"]

    def test_an_edition_s_disc_gives_that_edition(self, tmp_path, ripper):
        root = tmp_path / "Films"
        plain = _touch(root / "Nightfall Harbour (1987).iso", b"1")
        cut = _touch(root / "Nightfall Harbour (1987) Director's Cut.iso",
                     b"2")
        ripper.discs[plain] = _disc(plain, Title(0, seconds=7000))
        ripper.discs[cut] = _disc(cut, Title(0, seconds=7900))
        discphase.rip_discs(_state(tmp_path), str(root))
        folder = root / "Nightfall Harbour (1987)"
        assert sorted(name for name in os.listdir(folder)
                      if name.endswith(".mkv")) == [
            "Nightfall Harbour (1987) {edition-Director's Cut}.mkv",
            "Nightfall Harbour (1987).mkv"]

    def test_the_film_and_its_extras_are_put_in_place(self, tmp_path,
                                                      ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour (1987)" / "disc.iso")
        ripper.discs[image] = _disc(
            image, Title(0, seconds=7000, segments=(55,)),
            Title(1, name="Harbour Lights", seconds=519, segments=(12,)),
            Title(2, seconds=302, segments=(13,)),
            Title(3, seconds=170, segments=(14,)),
            Title(4, seconds=7900, segments=(55, 56)))
        state = _state(tmp_path, ['"Making Waves" featurette (HD - 5:02)'])
        discphase.rip_discs(state, str(root))

        folder = root / "Nightfall Harbour (1987)"
        assert sorted(os.listdir(folder)) == [
            "Featurettes", "Nightfall Harbour (1987) {edition-Alternate Cut}.mkv",
            "Nightfall Harbour (1987).mkv", "disc.iso"]
        assert sorted(os.listdir(folder / "Featurettes")) == [
            "Extra 03.mkv", "Harbour Lights.mkv", "Making Waves featurette.mkv"]
        # the longest title is ripped first and wins the film's name
        assert ripper.ripped[0] == ("disc.iso", 4)

    def test_what_rips_is_put_in_place_and_the_rest_left_for_later(
            self, tmp_path, ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour (1987)" / "disc.iso")
        ripper.discs[image] = _disc(image, Title(0, seconds=7000),
                                    Title(1, seconds=500),
                                    Title(2, seconds=300))
        ripper.failing.add((image, 1))
        discphase.rip_discs(_state(tmp_path), str(root))
        folder = root / "Nightfall Harbour (1987)"
        assert sorted(os.listdir(folder)) == [
            "Featurettes", "Nightfall Harbour (1987).mkv", "disc.iso"]
        assert os.listdir(folder / "Featurettes") == ["Extra 02.mkv"]

        # the next run rips only the title that failed, under its own name
        ripper.failing.clear()
        ripper.ripped.clear()
        discphase.rip_discs(_state(tmp_path), str(root))
        assert ripper.ripped == [("disc.iso", 1)]
        assert sorted(os.listdir(folder / "Featurettes")) == [
            "Extra 01.mkv", "Extra 02.mkv"]

    def test_a_disc_ripped_whole_is_not_read_again(self, tmp_path, ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour (1987)" / "disc.iso")
        ripper.discs[image] = _disc(image, Title(0, seconds=7000))
        discphase.rip_discs(_state(tmp_path), str(root))
        ripper.read.clear()
        discphase.rip_discs(_state(tmp_path), str(root))
        assert ripper.read == []
        assert len(ripper.ripped) == 1

    def test_a_disc_is_known_again_after_its_folder_is_renamed(self, tmp_path,
                                                               ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall.Harbour.1987" / "disc.iso")
        ripper.discs[image] = _disc(image, Title(0, seconds=7000))
        discphase.rip_discs(_state(tmp_path), str(root))
        os.rename(root / "Nightfall.Harbour.1987",
                  root / "Nightfall Harbour (1987)")
        ripper.read.clear()
        discphase.rip_discs(_state(tmp_path), str(root))
        assert ripper.read == []

    def test_a_film_already_there_is_not_overwritten(self, tmp_path, ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour (1987)" / "disc.iso")
        _touch(root / "Nightfall Harbour (1987)" / "Nightfall Harbour (1987).mkv")
        ripper.discs[image] = _disc(image, Title(0, seconds=7000),
                                    Title(1, seconds=500))
        state = _state(tmp_path)
        discphase.rip_discs(state, str(root))
        assert ripper.ripped == [("disc.iso", 1)]
        assert state.skips.skips

    def test_a_disc_that_cannot_be_read_is_left_alone(self, tmp_path, ripper):
        root = tmp_path / "Films"
        _touch(root / "Nightfall Harbour (1987).iso")
        discphase.rip_discs(_state(tmp_path), str(root))
        assert os.listdir(root) == ["Nightfall Harbour (1987).iso"]

    def test_a_loose_image_is_kept_in_its_film_s_folder(self, tmp_path,
                                                        ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour (1987) Disc 1.iso")
        ripper.discs[image] = _disc(image, Title(0, seconds=7000))
        discphase.rip_discs(_state(tmp_path), str(root))
        assert os.listdir(root) == ["Nightfall Harbour (1987)"]
        assert sorted(os.listdir(root / "Nightfall Harbour (1987)")) == [
            "Nightfall Harbour (1987) Disc 1.iso",
            "Nightfall Harbour (1987).mkv"]

    def test_a_disc_folder_s_film_is_written_beside_its_structure(
            self, tmp_path, ripper):
        root = tmp_path / "Films"
        folder = _disc_folder(root / "Nightfall Harbour (1987)", kind="dvd")
        ripper.discs[folder] = _disc(folder, Title(0, seconds=6000),
                                     Title(1, seconds=400), kind="dvd")
        discphase.rip_discs(_state(tmp_path), str(root))
        assert sorted(os.listdir(folder)) == [
            "AUDIO_TS", "Featurettes", "Nightfall Harbour (1987).mkv", "VIDEO_TS"]
        assert sorted(os.listdir(os.path.join(folder, "VIDEO_TS"))) == [
            "VIDEO_TS.IFO", "VTS_01_1.VOB"]

    def test_loose_disc_folders_are_moved_into_the_film_s_folder(
            self, tmp_path, ripper):
        root = tmp_path / "Films"
        one = _disc_folder(root / "Nightfall Harbour (1987) Disc 1")
        two = _disc_folder(root / "Nightfall Harbour (1987) Disc 2")
        ripper.discs[one] = _disc(one, Title(0, seconds=7000))
        ripper.discs[two] = _disc(two, Title(0, seconds=600))
        discphase.rip_discs(_state(tmp_path), str(root))
        assert os.listdir(root) == ["Nightfall Harbour (1987)"]
        assert sorted(os.listdir(root / "Nightfall Harbour (1987)")) == [
            "Featurettes", "Nightfall Harbour (1987) Disc 1",
            "Nightfall Harbour (1987) Disc 2", "Nightfall Harbour (1987).mkv"]

    def test_the_listing_is_asked_with_the_film_and_the_disc_kind(
            self, tmp_path, ripper):
        root = tmp_path / "Films"
        image = _touch(root / "Nightfall Harbour (1987)" / "disc.iso")
        ripper.discs[image] = _disc(image, Title(0, seconds=7000),
                                    Title(1, seconds=500), kind="uhd")
        state = _state(tmp_path)
        discphase.rip_discs(state, str(root))
        assert state.disc_listing_site.asked == [
            ("Nightfall Harbour", "1987", "uhd")]


class TestTheRecord:
    def test_a_disc_s_key_follows_its_content_not_its_name(self, tmp_path):
        one = _touch(tmp_path / "a.iso", b"disc one")
        two = _touch(tmp_path / "b.iso", b"disc one")
        three = _touch(tmp_path / "c.iso", b"disc two")
        assert ingest_discs.disc_key(Source(one)) == ingest_discs.disc_key(Source(two))
        assert ingest_discs.disc_key(Source(one)) != ingest_discs.disc_key(
            Source(three))

    def test_what_is_recorded_is_read_back(self, tmp_path):
        path = str(tmp_path / "done.txt")
        record = ingest_discs.DoneRecord(path)
        record.record("iso-1-ab", {0, 3}, False, "/f/a.iso")
        record.record("dir-2-cd", {1}, True, "/f/B")
        again = ingest_discs.DoneRecord(path)
        assert again.done("iso-1-ab") == {0, 3}
        assert not again.complete("iso-1-ab")
        assert again.complete("dir-2-cd")
        assert again.done("") == set()

    def test_the_clips_of_the_titles_in_place_are_kept(self, tmp_path):
        path = str(tmp_path / "done.txt")
        titles = [Title(0, seconds=7200, segments=(1, 2, 3)),
                  Title(1, seconds=6900, segments=(1, 3)),
                  Title(2, seconds=600, segments=(9,)),
                  Title(3, seconds=500)]
        record = ingest_discs.DoneRecord(path)
        record.record("iso-1-ab", {0}, False, "/f/a.iso", titles)
        again = ingest_discs.DoneRecord(path)
        again.record("iso-1-ab", {0, 1, 3}, True, "/f/a.iso", titles)
        assert ingest_discs.DoneRecord(path).clips() == [
            [ingest_discs.Clips(7200, (1, 2, 3)), ingest_discs.Clips(6900, (1, 3))]]

    def test_a_record_without_clips_is_read(self, tmp_path):
        path = tmp_path / "done.txt"
        path.write_text("iso-1-ab\t0,3\tcomplete\t/f/a.iso\n")
        record = ingest_discs.DoneRecord(str(path))
        assert record.done("iso-1-ab") == {0, 3} and record.clips() == []
