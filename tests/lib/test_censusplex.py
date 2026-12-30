"""Tests for medialib.lib.censusplex - what counts as one film, and the rows
a Plex census writes.

Nothing here reads a server or touches a disk: the records it groups are the
ones :mod:`medialib.lib.plexserver` would have read, built by hand, so what is
pinned is the counting itself - editions, duplicates, split files, extras by
type, and the facets each work is filed under.
"""

import csv
import io

import pytest

from medialib.lib import census, censusplex, runcontext
from medialib.lib.plexserver import ItemMedia, ItemPart, LibraryExtra, LibraryItem

pytestmark = pytest.mark.pure


def part(file, size=1000, duration=60000):
    return ItemPart(file, size, duration, "matroska")


def media(*parts, **stated):
    fields = dict(duration=7560000, bitrate=8000, width=1920, height=1080,
                  frame_rate="24p", video_codec="hevc", audio_channels=6,
                  audio_codec="dts", audio_bitrate=640, container="matroska")
    fields.update(stated)
    return ItemMedia(parts=parts, **fields)


def item(key, kind, title, year="", ids=None, edition="", season="", ep="",
         parent="", parent_title="", episode_end="", genres=(),
         countries=(), studios=(), collections=(), content_rating="",
         medias=()):
    return LibraryItem(
        rating_key=key, kind=kind, title=title, original_title="", year=year,
        edition=edition, content_rating=content_rating,
        studios=tuple(studios), ids=dict(ids or {}), genres=tuple(genres),
        countries=tuple(countries), collections=tuple(collections),
        season=season, episode=ep, parent=parent, parent_title=parent_title,
        media=tuple(medias), episode_end=episode_end)


def extra(key, title, extra_type, **stated):
    fields = dict(duration=90000, bitrate=2500, width=1280, height=720,
                  video_codec="h264", container="mp4", file="", size=0)
    fields.update(stated)
    return LibraryExtra(key, title, extra_type, **fields)


def fields_of(row, separator=","):
    """A written row parsed back into its fields, quoting and all."""
    return next(csv.reader(io.StringIO(str(row)), delimiter=separator))


class TestTheReadings:
    def test_a_length_is_seconds_with_the_milliseconds_it_was_given_in(self):
        assert censusplex.ms_to_seconds(7560000) == "7560.000"
        assert censusplex.ms_to_seconds(90000) == "90.000"
        assert censusplex.ms_to_seconds(1234) == "1.234"

    def test_no_length_stated_is_empty_and_not_zero(self):
        assert censusplex.ms_to_seconds(0) == ""
        assert censusplex.ms_to_seconds(-1) == ""

    def test_the_decade_is_the_year_it_starts_on(self):
        assert censusplex.decade_of("1991") == "1990"
        assert censusplex.decade_of("2000") == "2000"
        assert censusplex.decade_of("1978") == "1970"

    def test_a_year_that_is_not_a_year_has_no_decade(self):
        assert censusplex.decade_of("") == ""
        assert censusplex.decade_of("0") == ""
        assert censusplex.decade_of("nineteen") == ""
        assert censusplex.decade_of("199") == ""

    def test_the_frame_rate_loses_its_progressive_or_interlaced_mark(self):
        assert censusplex.frame_rate_of("24p") == "24.000"
        assert censusplex.frame_rate_of("50i") == "50.000"
        assert censusplex.frame_rate_of("23.976") == "23.976"
        assert censusplex.frame_rate_of("24000/1001") == "23.976"

    def test_an_unreadable_frame_rate_is_empty(self):
        assert censusplex.frame_rate_of("") == ""
        assert censusplex.frame_rate_of("slow") == ""

    def test_the_stated_bitrate_is_the_container_s_own(self):
        stated = media(part("/a.mkv"))
        assert censusplex.video_bitrate_of(stated, stated.parts[0]) == "8000000"

    def test_where_none_is_stated_the_file_s_own_size_and_length_stand_in(self):
        bare = media(part("/a.mkv", size=8000000, duration=8000),
                     bitrate=0)
        # 8000000 bytes over 8 seconds is 8000000 bits per second.
        assert censusplex.video_bitrate_of(bare, bare.parts[0]) == "8000000"

    def test_a_file_that_states_neither_states_no_bitrate(self):
        bare = media(part("/a.mkv", size=0, duration=0), bitrate=0)
        assert censusplex.video_bitrate_of(bare, bare.parts[0]) == ""


class TestTheVideoRow:
    def test_it_holds_exactly_the_columns_the_disk_census_writes(self):
        media_ = media(part("/mnt/one/Lantern.mkv", size=42))
        row = censusplex.video_row(media_.parts[0], media_, ",")
        assert len(fields_of(row)) == len(census.COLUMNS["video"])
        assert fields_of(row)[0] == "/mnt/one/Lantern.mkv"

    def test_what_the_server_does_not_state_is_left_empty(self):
        """The subtitle tracks, the chapter marks and the dynamic range are
        not in what a server answers a section with, and an empty cell is
        the honest spelling of nobody stated it."""
        media_ = media(part("/a.mkv"))
        got = fields_of(censusplex.video_row(media_.parts[0], media_, ","))
        said = dict(zip(census.COLUMNS["video"], got, strict=True))
        assert said["subtitleTracks"] == ""
        assert said["chapters"] == ""
        assert said["dynamicRange"] == ""
        assert said["audioTracks"] == ""
        assert said["firstAudioChannels"] == "6"
        assert said["firstAudioCodec"] == "dts"
        assert said["resolution"] == "1920x1080"
        assert said["container"] == "matroska"

    def test_the_verdict_is_asked_for_and_only_then(self, monkeypatch):
        media_ = media(part("/a.mkv"))
        row = censusplex.video_row(media_.parts[0], media_, ",")
        said = dict(zip(census.COLUMNS["video"], fields_of(row), strict=True))
        assert said["bitrateAdequacy"] == ""
        monkeypatch.setenv("CENSUS_ADEQUACY", "1")
        row = censusplex.video_row(media_.parts[0], media_, ",")
        said = dict(zip(census.COLUMNS["video"], fields_of(row), strict=True))
        assert said["bitrateAdequacy"] in ("starved", "adequate", "generous",
                                           "unknown")

    def test_a_file_whose_figures_are_missing_reads_unknown_under_a_verdict(
            self, monkeypatch):
        """The disk census's own rule: a verdict column is never a guess, and
        a file nobody stated a size or a resolution for reads unknown."""
        monkeypatch.setenv("CENSUS_ADEQUACY", "1")
        blank = media(part("/a.mkv"), bitrate=0, width=0, height=0)
        row = censusplex.video_row(blank.parts[0], blank, ",")
        said = dict(zip(census.COLUMNS["video"], fields_of(row), strict=True))
        assert said["bitrateAdequacy"] == "unknown"


class TestGroupingFilms:
    def _library(self):
        return [
            # One plain film, one file, every facet stated.
            item("11", "movie", "Lantern", "2007", {"tmdb": "42",
                                                    "imdb": "tt1"},
                 genres=("Drama",), countries=("USA",),
                 studios=("Harbour Pictures",), content_rating="PG",
                 medias=(media(part("/mnt/a/Lantern.mkv", size=1000)),)),
            # Two items of one film: a plain copy and an edition of it.
            item("12", "movie", "Boss", "1991", {"tmdb": "99"},
                 medias=(media(part("/mnt/b/Boss.mkv")),)),
            item("13", "movie", "Boss", "1991", {"tmdb": "99"},
                 edition="Extended",
                 medias=(media(part("/mnt/b/Boss Extended.mkv")),)),
            # Three copies of one film, the first split over two files.
            item("14", "movie", "Cop", "2001", {"imdb": "tt2"},
                 medias=(media(part("/mnt/c/Cop1.mkv"),
                               part("/mnt/c/Cop2.mkv")),)),
            item("15", "movie", "Cop", "2001", {"imdb": "tt2"},
                 medias=(media(part("/x/Cop.mkv")),)),
            item("16", "movie", "Cop", "2001", {"imdb": "tt2"},
                 medias=(media(part("/y/Cop.mkv")),)),
            # No ids at all: one film by its title and year, a second film
            # of the same name in another year standing apart.
            item("17", "movie", "Nameless", "1988",
                 medias=(media(part("/d/n.mkv")),)),
            item("18", "movie", "nameless", "1988",
                 medias=(media(part("/e/n.mkv")),)),
            item("19", "movie", "Nameless", "1992",
                 medias=(media(part("/f/n.mkv")),)),
        ]

    def test_items_of_one_film_are_one_film_however_many_they_are(self):
        tallies = censusplex.group_films(self._library())
        by_title = {(t.title, t.year): t for t in tallies}
        assert len(tallies) == 5
        boss = by_title[("Boss", "1991")]
        assert (boss.items, boss.editions, boss.duplicates) == (2, 1, 0)
        assert boss.file_count == 2

    def test_copies_beyond_the_first_are_duplicates_and_split_files_are_counted(self):
        tallies = censusplex.group_films(self._library())
        cop = [t for t in tallies if t.title == "Cop"][0]
        assert (cop.items, cop.editions, cop.duplicates) == (3, 0, 2)
        assert cop.split_items == 1
        assert cop.file_count == 4

    def test_a_title_and_year_group_what_no_id_can(self):
        tallies = censusplex.group_films(self._library())
        n88 = [t for t in tallies if t.year == "1988"][0]
        assert (n88.items, n88.duplicates) == (2, 1)
        assert [t.year for t in tallies if t.title == "Nameless"] == ["1988",
                                                                      "1992"]

    def test_two_editions_of_one_title_are_two_editions_not_a_duplicate(self):
        library = self._library() + [
            item("20", "movie", "Boss", "1991", {"tmdb": "99"},
                 edition="Final Cut",
                 medias=(media(part("/mnt/b/Boss final.mkv")),))]
        boss = [t for t in censusplex.group_films(library)
                if t.title == "Boss"][0]
        assert (boss.items, boss.editions, boss.duplicates) == (3, 2, 0)

    def test_the_facets_are_merged_over_whatever_the_items_said(self):
        library = [
            item("30", "movie", "Merge", "2000", {"tmdb": "5"},
                 genres=("Drama",), countries=("USA, Canada",),
                 studios=("One",), medias=(media(part("/m/1.mkv")),)),
            item("31", "movie", "Merge", "2000", {"tmdb": "5"},
                 genres=("Drama", "Crime"), studios=("Two",),
                 content_rating="R",
                 medias=(media(part("/m/2.mkv")),)),
        ]
        tally = censusplex.group_films(library)[0]
        assert tally.genres == ("Drama", "Crime")
        assert tally.studios == ("One", "Two")
        assert tally.content_rating == "R"

    def test_the_primary_is_the_first_item_by_key_so_a_rerun_names_the_same(self):
        tallies = censusplex.group_films(self._library())
        cop = [t for t in tallies if t.title == "Cop"][0]
        assert cop.rating_key == "14"

    def test_the_rows_come_out_sorted_by_title_and_hold_every_column(self):
        tallies = censusplex.group_films(self._library())
        rows = [censusplex.film_row(t, ",") for t in tallies]
        titles = [fields_of(row)[1] for row in rows]
        assert titles == sorted(titles, key=str.casefold)
        for row in rows:
            assert len(fields_of(row)) == len(census.COLUMNS["movies"])

    def test_a_genre_holding_a_comma_is_quoted_and_survives(self):
        library = [item("40", "movie", "Quoted", "2000",
                        genres=("Action, Comedy",),
                        medias=(media(part("/q/1.mkv")),))]
        row = censusplex.film_row(censusplex.group_films(library)[0], ",")
        assert '"Action, Comedy"' in str(row)
        said = dict(zip(census.COLUMNS["movies"], fields_of(row),
                        strict=True))
        assert said["genres"] == "Action, Comedy"

    def test_the_extras_attached_to_any_of_its_items_are_its_extras(self):
        extras = {"15": [extra("900", "Trailer", "trailer")],
                  "16": [extra("901", "Making of", "featurette",
                               file="/mnt/c/making.mkv", size=500)]}
        tally = [t for t in censusplex.group_films(self._library(), extras)
                 if t.title == "Cop"][0]
        assert [e.title for e in tally.extras] == ["Trailer", "Making of"]
        row = censusplex.film_row(tally, ",")
        said = dict(zip(census.COLUMNS["movies"], fields_of(row),
                        strict=True))
        assert said["extras"] == "2"


class TestGroupingShows:
    def _library(self):
        return [
            item("50", "show", "Tin Whistle", "2011", {"tvdb": "77"},
                 genres=("Comedy",), countries=("UK",), content_rating="TV-G"),
            item("99", "episode", "Reeds", parent="50", season="1", ep="2",
                 medias=(media(part("/tv/tw/s01e02.mkv")),)),
            item("98", "episode", "Keys", parent="50", season="1", ep="3",
                 medias=(media(part("/tv/tw/s01e03a.mkv"),
                               part("/tv/tw/s01e03b.mkv")),)),
            item("97", "episode", "Keys", parent="50", season="1", ep="3",
                 medias=(media(part("/tv/tw/s01e03-copy.mkv")),)),
            item("96", "episode", "Special", parent="50", season="0", ep="1",
                 medias=(media(part("/tv/tw/s00e01.mkv")),)),
        ]

    def test_episodes_are_counted_per_slot_not_per_item(self):
        tally = censusplex.group_shows(self._library())[0]
        assert (tally.episodes, tally.seasons) == (4, 2)
        assert tally.duplicates == 1
        assert tally.split_items == 1
        assert tally.file_count == 5

    def test_specials_are_a_season_as_plex_states_them(self):
        tally = censusplex.group_shows(self._library())[0]
        assert tally.seasons == 2      # season 1 and the specials' 0

    def test_a_show_listed_twice_is_one_show_with_all_its_episodes(self):
        library = self._library() + [
            item("51", "show", "Tin Whistle", "2011", {"tvdb": "77"},
                 genres=("Comedy",)),
            item("94", "episode", "Flute", parent="51", season="2", ep="1",
                 medias=(media(part("/tv/tw/s02e01.mkv")),))]
        tallies = censusplex.group_shows(library)
        assert len(tallies) == 1
        assert tallies[0].episodes == 5

    def test_an_episode_whose_show_was_never_listed_forms_a_show_of_its_own(self):
        library = self._library() + [
            item("95", "episode", "Lost", parent="404",
                 parent_title="Ghost Show", season="1", ep="1",
                 medias=(media(part("/tv/x/s01e01.mkv")),))]
        ghost = [t for t in censusplex.group_shows(library)
                 if t.title == "Ghost Show"][0]
        assert ghost.episodes == 1
        assert ghost.rating_key == "404"

    def test_an_extra_attached_to_an_episode_is_counted_under_its_show(self):
        extras = {"99": [extra("901", "Bloopers", "behindTheScenes",
                               file="/tv/tw/bloopers.mkv", size=500)]}
        tally = censusplex.group_shows(self._library(), extras)[0]
        assert len(tally.extras) == 1

    def test_the_show_row_holds_every_column(self):
        row = censusplex.show_row(censusplex.group_shows(self._library())[0],
                                  ",")
        assert len(fields_of(row)) == len(census.COLUMNS["shows"])


class TestTheExtrasReport:
    def test_a_row_names_what_it_is_attached_to_and_its_type(self):
        parent = censusplex.ExtraParent("11", "Lantern", "2007", "movie")
        row = censusplex.extra_row(extra("900", "Trailer", "trailer",
                                         file="/x/t.mkv", size=10),
                                   parent, ",")
        said = dict(zip(census.COLUMNS["extras"], fields_of(row),
                        strict=True))
        assert said["extraType"] == "trailer"
        assert said["parentTitle"] == "Lantern"
        assert said["parentDecade"] == "2000"
        assert said["file"] == "/x/t.mkv"
        assert said["durationSeconds"] == "90.000"

    def test_an_online_extra_has_no_file_and_says_what_it_has(self):
        parent = censusplex.ExtraParent("11", "Lantern", "2007", "movie")
        row = censusplex.extra_row(extra("902", "Trailer", "trailer"),
                                   parent, ",")
        said = dict(zip(census.COLUMNS["extras"], fields_of(row),
                        strict=True))
        assert said["file"] == ""
        assert said["sizeBytes"] == ""
        assert said["durationSeconds"] == "90.000"

    def test_the_rows_come_out_by_parent_then_by_type_then_by_name(self):
        first = censusplex.ExtraParent("11", "Lantern", "2007", "movie")
        second = censusplex.ExtraParent("12", "Boss", "1991", "movie")
        pairs = [(second, extra("2", "Z", "trailer")),
                 (first, extra("3", "B", "trailer")),
                 (first, extra("4", "A", "featurette")),
                 (first, extra("5", "C", "deletedScene"))]
        rows = censusplex.extra_rows(pairs, ",")
        types = [fields_of(row)[2] for row in rows]
        # Boss before Lantern, and within Lantern the types alphabetically:
        # deletedScene before featurette before trailer.
        assert types == ["trailer", "deletedScene", "featurette", "trailer"]

    def test_dedupe_keeps_an_extra_once_whatever_the_server_offers(self):
        once = extra("900", "Trailer", "trailer")
        twice = extra("901", "Featurette", "featurette")
        listed_as_item = extra("902", "AlsoAnItem", "short")
        offered = {"11": [once, listed_as_item], "12": [twice, once]}
        kept = censusplex.dedupe_extras(offered, ["11", "12", "902"])
        # 902 is listed as an item of its own and drops out; 900 is kept
        # under the first parent that offered it and dropped under the
        # second; 901 is kept.
        assert [e.rating_key for values in kept.values() for e in values] \
            == ["900", "901"]

    def test_an_extra_the_section_lists_as_an_item_of_its_own_is_dropped(self):
        """Counted twice under two reports it would be a film that is also
        a bonus feature; the section's own listing is the one kept."""
        both = extra("900", "Trailer", "trailer")
        kept = censusplex.dedupe_extras({"11": [both]}, ["900"])
        assert kept == {}


class TestRunStateLeaks:
    """The verdict column reads the run's settled state; a test that settles
    it must not leave it settled for the next one."""

    def test_the_verdict_column_follows_the_run(self, monkeypatch):
        monkeypatch.setenv("CENSUS_ADEQUACY", "1")
        assert runcontext.get("CENSUS_ADEQUACY", "") == "1"
        monkeypatch.delenv("CENSUS_ADEQUACY", raising=False)
        assert runcontext.get("CENSUS_ADEQUACY", "") == ""

class TestWhatTheServerStatesBesides:
    """The fields a Jellyfin library states that a Plex section listing
    does not - track counts, chapter marks, dynamic range - reach the video
    report as themselves or not at all, and a file of several episodes is
    never mistaken for a copy of one of them."""

    def test_the_counts_a_server_states_reach_the_row(self):
        media_ = media(part("/a.mkv"), audio_tracks=2, subtitles=1,
                       chapters=3, dynamic_range="HDR10")
        row = censusplex.video_row(media_.parts[0], media_, ",")
        said = dict(zip(census.COLUMNS["video"], fields_of(row),
                        strict=True))
        assert said["audioTracks"] == "2"
        assert said["subtitleTracks"] == "1"
        assert said["chapters"] == "3"
        assert said["dynamicRange"] == "HDR10"

    def test_a_count_stated_as_zero_is_a_fact_and_a_chapterless_file_is_one(
            self):
        """No subtitle track is a number, not a gap; and a file of no
        chapter marks counts as one chapter, the disk census's own rule -
        but only where the server stated the marks at all."""
        media_ = media(part("/a.mkv"), subtitles=0, chapters=0)
        row = censusplex.video_row(media_.parts[0], media_, ",")
        said = dict(zip(census.COLUMNS["video"], fields_of(row),
                        strict=True))
        assert said["subtitleTracks"] == "0"
        assert said["chapters"] == "1"

    def test_what_nobody_stated_stays_empty(self):
        media_ = media(part("/a.mkv"))
        row = censusplex.video_row(media_.parts[0], media_, ",")
        said = dict(zip(census.COLUMNS["video"], fields_of(row),
                        strict=True))
        assert said["audioTracks"] == ""
        assert said["subtitleTracks"] == ""
        assert said["chapters"] == ""
        assert said["dynamicRange"] == ""

    def test_a_file_of_two_episodes_is_no_copy_of_one_of_them(self):
        shows = [
            item("50", "show", "Tin Whistle", "2011"),
            item("e1", "episode", "Lone", parent="50", season="1", ep="2"),
            item("e2", "episode", "Pair", parent="50", season="1", ep="2",
                 episode_end="3"),
            item("e3", "episode", "Pair again", parent="50", season="1",
                 ep="2", episode_end="3"),
        ]
        tally = censusplex.group_shows(shows)[0]
        assert tally.episodes == 3
        # Only the repeated pair is a copy: the lone episode and the pair
        # are different slots however their numbers begin alike.
        assert tally.duplicates == 1

    def test_collections_union_across_the_items_of_one_film(self):
        films = [
            item("1", "movie", "A", "2000", ids={"tmdb": "7"},
                 collections=("Classics",),
                 medias=(media(part("/a.mkv")),)),
            item("2", "movie", "A", "2000", ids={"tmdb": "7"},
                 collections=("Cult",),
                 medias=(media(part("/b.mkv")),)),
        ]
        row = censusplex.film_row(censusplex.group_films(films)[0], ",")
        said = dict(zip(census.COLUMNS["movies"], fields_of(row),
                        strict=True))
        assert said["collections"] == "Classics, Cult"
