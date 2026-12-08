"""What a disc image's titles are read as, and which of them are ripped as
what - medialib.lib.discimages."""

from __future__ import annotations

import pytest

from medialib.lib import discimages
from medialib.lib.discimages import Disc, Title

pytestmark = pytest.mark.pure

INFO = '''MSG:1005,0,1,"MakeMKV v1.17.7 started","%1 started","MakeMKV v1.17.7"
DRV:0,2,999,1,"","",""
TCOUNT:3
CINFO:1,6209,"Blu-ray disc"
CINFO:2,0,"Nightfall Harbour"
CINFO:32,0,"NIGHTFALL_HARBOUR"
TINFO:0,2,0,"Nightfall Harbour"
TINFO:0,8,0,"24"
TINFO:0,9,0,"1:58:07"
TINFO:0,11,0,"31234567890"
TINFO:0,16,0,"00800.mpls"
TINFO:0,26,0,"55,56"
TINFO:0,27,0,"Nightfall_Harbour_t00.mkv"
SINFO:0,0,1,6201,"Video"
SINFO:0,0,19,0,"1920x1080"
SINFO:0,1,1,6202,"Audio"
SINFO:0,1,3,0,"eng"
SINFO:0,2,1,6202,"Audio"
SINFO:0,2,3,0,"deu"
SINFO:0,3,1,6203,"Subtitles"
SINFO:0,3,3,0,"eng"
TINFO:1,2,0,"Harbour Lights"
TINFO:1,9,0,"0:08:39"
TINFO:1,16,0,"00012.mpls"
TINFO:1,26,0,"12"
TINFO:2,9,0,"0:02:50"
TINFO:2,16,0,"00013.mpls"
TINFO:2,26,0,"1-3"
'''


def _title(index, seconds, segments=(), **more):
    return Title(index, seconds=seconds, segments=tuple(segments), **more)


def _bluray(*titles, path="/films/x.iso", height=1080):
    for item in titles:
        item.height = item.height or height
    return Disc(path=path, kind="bluray", name="Nightfall Harbour",
                titles=list(titles))


def _roles(result):
    return [(pick.disc, pick.title, pick.role) for pick in result.picks]


class TestReadingMakemkv:
    def test_the_disc_and_its_titles_are_read(self):
        disc = discimages.parse_info(INFO, "/films/x.iso")
        assert (disc.kind, disc.name, disc.volume) == (
            "bluray", "Nightfall Harbour", "NIGHTFALL_HARBOUR")
        film = disc.titles[0]
        assert (film.seconds, film.chapters, film.size, film.source,
                film.segments, film.height) == (
            7087, 24, 31234567890, "00800.mpls", (55, 56), 1080)
        assert film.audio == ["eng", "deu"]
        assert film.subtitles == ["eng"]

    def test_a_segment_range_is_every_clip_in_it(self):
        disc = discimages.parse_info(INFO)
        assert disc.titles[2].segments == (1, 2, 3)

    def test_a_2160_picture_is_a_4k_disc(self):
        disc = discimages.parse_info(INFO.replace("1920x1080", "3840x2160"))
        assert disc.kind == "uhd"

    def test_a_dvd_says_so(self):
        text = INFO.replace("Blu-ray disc", "DVD disc").replace(".mpls", "")
        assert discimages.parse_info(text).kind == "dvd"

    @pytest.mark.parametrize("clock,seconds", [
        ("1:58:07", 7087), ("8:39", 519), ("95:03", 5703), ("", 0),
        ("1:2:3:4", 0), ("abc", 0)])
    def test_a_clock(self, clock, seconds):
        assert discimages.parse_clock(clock) == seconds


class TestPlanning:
    def test_the_longest_title_is_the_film_and_the_rest_are_extras(self):
        result = discimages.plan([_bluray(
            _title(0, 7000, [55]), _title(1, 500, [12]), _title(2, 170, [13]))])
        assert _roles(result) == [(0, 0, "main"), (0, 1, "extra"),
                                  (0, 2, "extra")]

    def test_titles_under_a_minute_are_not_read(self):
        result = discimages.plan([_bluray(_title(0, 7000, [55]),
                                          _title(1, 40, [3]))])
        assert _roles(result) == [(0, 0, "main")]

    def test_the_same_clips_again_are_left_out(self):
        result = discimages.plan([_bluray(_title(0, 7000, [55, 56]),
                                          _title(1, 7000, [55, 56]))])
        assert _roles(result) == [(0, 0, "main")]
        assert result.dropped[0][1] == 1

    def test_the_film_within_a_minute_is_the_film_again(self):
        """Another language's credits make a playlist a few seconds longer:
        it is the same cut, not an edition."""
        result = discimages.plan([_bluray(_title(0, 7000, [55, 56]),
                                          _title(1, 7030, [55, 57]))])
        assert _roles(result) == [(0, 1, "main")]

    def test_a_cut_minutes_longer_is_another_version(self):
        result = discimages.plan([_bluray(_title(0, 7000, [55, 56]),
                                          _title(1, 7900, [55, 58, 56]))])
        assert _roles(result) == [(0, 1, "main"), (0, 0, "version")]

    def test_a_piece_of_the_film_is_left_out(self):
        result = discimages.plan([_bluray(_title(0, 7000, [55, 56, 57]),
                                          _title(1, 600, [56]))])
        assert _roles(result) == [(0, 0, "main")]
        assert "piece of the film" in result.dropped[0][2]

    def test_a_play_all_of_the_extras_is_left_out(self):
        result = discimages.plan([_bluray(
            _title(0, 7000, [55]), _title(1, 300, [10]), _title(2, 400, [11]),
            _title(3, 700, [10, 11]))])
        assert _roles(result) == [(0, 0, "main"), (0, 1, "extra"),
                                  (0, 2, "extra")]
        assert "play all" in result.dropped[0][2]

    def test_an_extra_that_only_happens_to_add_up_stays_on_a_blu_ray(self):
        """Where clips can be compared, a length that adds up is not enough."""
        result = discimages.plan([_bluray(
            _title(0, 7000, [55]), _title(1, 300, [10]), _title(2, 400, [11]),
            _title(3, 700, [20]))])
        assert len(result.picks) == 4

    def test_decoy_playlists_refuse_the_disc(self):
        result = discimages.plan([_bluray(_title(0, 7000, [1, 2, 3]),
                                          _title(1, 7000, [2, 1, 3]))])
        assert result.refused and "protected" in result.refused
        assert not result.picks

    def test_a_dvd_s_cells_are_not_compared_across_titles(self):
        """A DVD numbers its cells per title set, so two extras both "1-3"
        are two extras."""
        disc = Disc(path="/films/x.iso", kind="dvd", titles=[
            _title(0, 6000, [1, 2]), _title(1, 300, [1, 2, 3]),
            _title(2, 420, [1, 2, 3])])
        assert _roles(discimages.plan([disc])) == [
            (0, 0, "main"), (0, 1, "extra"), (0, 2, "extra")]

    def test_a_dvd_play_all_is_told_by_its_length(self):
        disc = Disc(path="/films/x.iso", kind="dvd", titles=[
            _title(0, 6000, [1]), _title(1, 300, [1]), _title(2, 420, [1]),
            _title(3, 721, [1, 2])])
        result = discimages.plan([disc])
        assert _roles(result) == [(0, 0, "main"), (0, 1, "extra"),
                                  (0, 2, "extra")]

    def test_a_4k_set_takes_the_film_from_the_4k_disc(self):
        uhd = _bluray(_title(0, 7000, [55]), path="/f/uhd.iso", height=2160)
        uhd.kind = "uhd"
        bd = _bluray(_title(0, 7000, [55]), _title(1, 500, [12]),
                     path="/f/bd.iso")
        result = discimages.plan([bd, uhd])
        assert _roles(result) == [(1, 0, "main"), (0, 1, "extra")]

    def test_a_disc_of_nothing_long_enough_is_refused(self):
        assert discimages.plan([_bluray(_title(0, 30))]).refused


class TestCuts:
    def test_one_cut_is_planned_as_before(self):
        discs = [_bluray(_title(0, 7000), _title(1, 300), path="/f/a.iso")]
        assert _roles(discimages.plan_cuts(discs, [("", "")])) \
            == _roles(discimages.plan(discs))

    def test_a_bonus_disc_never_gives_the_film(self):
        film = _bluray(_title(0, 5400), path="/f/film.iso")
        bonus = _bluray(_title(0, 6000, (9,)), _title(1, 600, (8,)),
                        path="/f/bonus.iso")
        result = discimages.plan_cuts([film, bonus], [("", ""), None])
        assert _roles(result) == [(0, 0, "main"), (1, 0, "extra"),
                                  (1, 1, "extra")]

    def test_a_bonus_disc_alone_gives_extras_only(self):
        bonus = _bluray(_title(0, 600, (8,)), _title(1, 300, (7,)))
        result = discimages.plan_cuts([bonus], [None])
        assert result.main is None
        assert _roles(result) == [(0, 0, "extra"), (0, 1, "extra")]

    def test_each_part_of_a_split_film_gives_its_own_film(self):
        one = _bluray(_title(0, 4000), _title(1, 300), path="/f/p1.iso")
        two = _bluray(_title(0, 3500), _title(1, 400), path="/f/p2.iso")
        result = discimages.plan_cuts([one, two],
                                      [("", "part1"), ("", "part2")])
        assert _roles(result) == [(0, 0, "main"), (1, 0, "main"),
                                  (0, 1, "extra"), (1, 1, "extra")]

    def test_an_extra_every_edition_s_disc_carries_is_kept_once(self):
        plain = _bluray(_title(0, 7000), _title(1, 300), path="/f/a.iso")
        cut = _bluray(_title(0, 7900), _title(1, 301), path="/f/b.iso")
        result = discimages.plan_cuts(
            [plain, cut], [("", ""), ("Director's Cut", "")])
        assert _roles(result) == [(0, 0, "main"), (1, 0, "main"),
                                  (0, 1, "extra")]
        assert (1, 1, "an extra another cut's disc carries too") \
            in result.dropped


class TestNames:
    @pytest.mark.parametrize("stem,film", [
        ("Nightfall Harbour (1987) Disc 2", "Nightfall Harbour (1987)"),
        ("Nightfall.Harbour.1987.BD1", "Nightfall.Harbour.1987"),
        ("Nightfall Harbour Bonus Disc", "Nightfall Harbour"),
        ("Nightfall Harbour [Disc 1]", "Nightfall Harbour"),
        ("Nightfall Harbour - Special Features", "Nightfall Harbour"),
        ("Disc 1", "Disc 1"),
        ("Nightfall Harbour (1987) part1", "Nightfall Harbour (1987)"),
        ("Nightfall Harbour (1987) Part 2", "Nightfall Harbour (1987)"),
        ("Nightfall Harbour (1987) dvd1", "Nightfall Harbour (1987)"),
        ("Nightfall Harbour (1987) Disc 2 Bonus", "Nightfall Harbour (1987)"),
    ])
    def test_the_disc_words_come_off(self, stem, film):
        assert discimages.disc_free_stem(stem) == film

    def test_the_part_of_a_split_film_stays_on_the_set_free_name(self):
        assert discimages.set_free_stem("Nightfall Harbour (1987) Part 2 Disc 1") \
            == "Nightfall Harbour (1987) Part 2"

    @pytest.mark.parametrize("name,bonus", [
        ("Nightfall Harbour (1987) Bonus Disc", True),
        ("Nightfall Harbour Extras Disc 2", True),
        ("Special Features", True),
        ("Nightfall Harbour (1987) Disc 2", False),
        ("Nightfall Harbour (1987) part1", False),
    ])
    def test_a_bonus_disc_is_told_by_its_name(self, name, bonus):
        assert discimages.is_bonus_disc(name) is bonus

    @pytest.mark.parametrize("name,only", [
        ("Disc 2", True), ("BD1", True), ("Bonus", True), ("Part 2", True),
        ("Nightfall Harbour Disc 2", False), ("Nightfall Harbour", False),
    ])
    def test_a_name_of_only_a_disc(self, name, only):
        assert discimages.names_only_a_disc(name) is only

    @pytest.mark.parametrize("name,generic", [
        ("", True), ("Title 3", True), ("00800.mpls", True),
        ("Nightfall_Harbour_t03.mkv", True), ("12", True),
        ("Nightfall Harbour", True), ("NIGHTFALL_HARBOUR", True),
        ("Harbour Lights", False), ("Deleted Scenes", False),
    ])
    def test_a_name_that_says_nothing(self, name, generic):
        disc = Disc(path="/f/x.iso", name="Nightfall Harbour",
                    volume="NIGHTFALL_HARBOUR")
        assert discimages.is_generic_name(name, disc) is generic

    def test_a_listing_s_lengths_are_read(self):
        assert discimages.listed_durations([
            '"Harbour Lights" featurette with optional commentary by Ludo '
            'Harrowgate (HD - 8:39)',
            "Deleted scenes (HD - 5:02)",
            "- with commentary by Wenna Castellane",
            "Theatrical trailer (2:50)",
            "Gallery",
        ]) == [("Harbour Lights featurette", 519), ("Deleted scenes", 302),
               ("Theatrical trailer", 170)]

    def test_a_title_takes_the_one_listed_extra_its_length_fits(self):
        listed = [("Harbour Lights featurette", 519), ("Trailer", 170)]
        assert discimages.match_listing({1: 520, 2: 170, 3: 900}, listed) == {
            1: "Harbour Lights featurette", 2: "Trailer"}

    def test_two_listed_extras_of_one_length_name_neither(self):
        listed = [("Teaser", 120), ("Trailer", 121)]
        assert discimages.match_listing({1: 120}, listed) == {}

    def test_two_titles_fitting_one_listed_extra_take_neither(self):
        listed = [("Trailer", 120)]
        assert discimages.match_listing({1: 120, 2: 121}, listed) == {}

    @pytest.mark.parametrize("name,safe", [
        ("Making Of: Part 1/2", "Making Of - Part 1 - 2"),
        ("The {Lost} Ending", "The (Lost) Ending"),
        ('  "Quoted"  ', "Quoted"),
        ("..", ""),
    ])
    def test_a_name_made_safe_for_a_file(self, name, safe):
        assert discimages.file_safe(name) == safe

    def test_is_disc_image(self):
        assert discimages.is_disc_image("Film.ISO")
        assert not discimages.is_disc_image("Film.mkv")
        assert not discimages.is_disc_image("iso")


class TestEpisodes:
    def test_the_titles_of_one_length_are_the_episodes(self):
        disc = _bluray(_title(0, 2640, (1,)), _title(1, 600, (9,)),
                       _title(2, 2650, (2,)), _title(3, 2600, (3,)))
        result = discimages.plan_episodes([disc])
        assert _roles(result) == [(0, 0, "episode"), (0, 2, "episode"),
                                  (0, 3, "episode"), (0, 1, "extra")]

    def test_a_play_all_of_the_episodes_is_left_out(self):
        disc = _bluray(_title(0, 2640, (1,)), _title(1, 2650, (2,)),
                       _title(2, 5290, (1, 2)))
        result = discimages.plan_episodes([disc])
        assert _roles(result) == [(0, 0, "episode"), (0, 1, "episode")]
        assert result.dropped[0][:2] == (0, 2)

    def test_a_double_length_episode_on_a_dvd_is_kept(self):
        disc = Disc(path="/s/d.iso", kind="dvd", name="X", titles=[
            _title(0, 2640), _title(1, 2650), _title(2, 5290)])
        result = discimages.plan_episodes([disc])
        assert [pick.role for pick in result.picks] == ["episode"] * 3

    def test_a_bonus_disc_holds_no_episodes(self):
        film = _bluray(_title(0, 2640, (1,)), path="/s/1.iso")
        bonus = _bluray(_title(0, 2640, (1,)), path="/s/b.iso")
        result = discimages.plan_episodes([film, bonus], {0})
        assert _roles(result) == [(0, 0, "episode"), (1, 0, "extra")]

    @pytest.mark.parametrize("lengths,length", [
        ([2640, 2650, 2600, 720, 900, 5300], 2640),
        ([1320, 1300, 2640], 1320),
        ([], 0),
    ])
    def test_the_episode_length(self, lengths, length):
        assert discimages.episode_length(lengths) == length

    @pytest.mark.parametrize("name,number", [
        ("Harbour Watch S01 Disc 2", 2), ("Harbour.Watch.DVD3", 3),
        ("Harbour Watch S01", None), ("Disc 1", 1),
    ])
    def test_the_disc_number(self, name, number):
        assert discimages.disc_number(name) == number


class TestGenericFileNames:
    @pytest.mark.parametrize("stem,generic", [
        ("title_t03", True), ("Nightfall Harbour (1987)_t05", True),
        ("Title 3", True), ("00800", True), ("VTS_01_1", True),
        ("Extra 01", True), ("Extra 01 (2)", True),
        ("Nightfall Harbour (1987) 2", True), ("Nightfall Harbour (1987)", True),
        ("Making Waves", False), ("Harbour Lights (1987)", False),
        ("Deleted Scenes", False),
    ])
    def test_a_file_name_that_says_nothing(self, stem, generic):
        assert discimages.is_generic_file_name(
            stem, "Nightfall Harbour (1987)") is generic
