"""Tests for medialib.lib.servernames: what is renamed for a server that would
misread it, and what is left alone."""

import pytest

from medialib.lib import plexnames, servernames

pytestmark = pytest.mark.pure

T = "Moss (1999) {imdb-tt0000001}"
SQUARE = "Moss (1999) [imdbid-tt0000001]"
DC = "Director's Cut"


def _files(renames):
    return dict(renames.files)


def _done(folder, names, renames):
    """The folder as it is after ``renames``."""
    return renames.folder, [_files(renames).get(name, name) for name in names]


def _jellyfin(names, folder=T):
    names = [name if "." in name[-5:] else name + ".mkv" for name in names]
    renames = servernames.to_jellyfin(folder, names)
    assert not renames.why
    after, renamed = _done(folder, names, renames)
    # What was renamed is read as one film, and is not renamed again.
    if renames.files:
        assert servernames.reads_as_one(after, [
            plexnames.video_stem(name) for name in renamed
            if plexnames.is_video_name(name)])
    assert servernames.to_jellyfin(after, renamed) == servernames.Renames(after)
    return after, [name.removesuffix(".mkv") for name in renamed]


@pytest.mark.parametrize("names", [
    [T, T + ".en.srt"],
    [T + " {edition-%s}" % DC],
    [T + " Part1", T + " Part2"],
    [T, T + " - old"],
    [T, T + " - 1080p"],
])
def test_what_jellyfin_reads_is_left_alone(names):
    assert _jellyfin(names) == (T, names)


@pytest.mark.parametrize("names, after", [
    ([T, T + " {edition-DC}", T + " {edition-DC}.en.forced.srt",
      T + " {edition-DC}.2 Commentary.en.srt"],
     [T, T + " - DC", T + " - DC.en.forced.srt", T + " - DC.2 Commentary.en.srt"]),
    ([T, T + " {edition-AV1}"], [T, T + " - AV1"]),
    ([T + " {edition-DC}", T + " {edition-DC AV1}"], [T + " - DC", T + " - DC AV1"]),
    ([T + " Part1", T + " Part2", T + " {edition-DC} Part1", T + " {edition-DC} Part2"],
     [T + " - Part1", T + " - Part2", T + " - DC - Part1", T + " - DC - Part2"]),
    ([T + " Part1", T + " Part2", T + " {edition-AV1} Part1", T + " {edition-AV1} Part2"],
     [T + " - Part1", T + " - Part2", T + " - AV1 - Part1", T + " - AV1 - Part2"]),
    ([T, T + " (old)"], [T, T + " - old"]),
    ([T, T + " - old", T + " {edition-AV1}"], [T, T + " - old", T + " - AV1"]),
    ([T, T + " {edition-Multi-Cut}"], [T, T + " - Multi-Cut"]),
])
def test_the_versions_of_a_film_are_named_to_be_read_as_one(names, after):
    assert _jellyfin(names) == (T, after)


def test_a_folder_without_the_id_its_files_have_gets_it():
    assert _jellyfin([T, T + " {edition-DC}"], "Moss (1999)") == (T, [T, T + " - DC"])


def test_files_without_the_id_their_folder_has_get_it():
    assert _jellyfin(["Moss (1999)", "Moss (1999) {edition-DC}"]) == (
        T, [T, T + " - DC"])


def test_a_library_named_for_jellyfin_keeps_its_square_brackets():
    names = [SQUARE, SQUARE + " - DC", SQUARE + " - DC AV1"]
    assert _jellyfin(names, SQUARE) == (SQUARE, names)


def test_another_film_in_the_folder_is_said_and_nothing_is_renamed():
    renames = servernames.to_jellyfin(T, [T + ".mkv", "Other Film (2001).mkv"])
    assert "named for the folder" in renames.why
    assert (renames.folder, list(renames.files)) == (T, [])


def test_two_files_that_would_get_one_name_are_left():
    names = [T + ".mkv", T + " {edition-DC}.mkv", T + " {edition-dc}.mkv"]
    renames = servernames.to_jellyfin(T, names)
    assert "several files" in renames.why and not renames.files


def test_a_name_that_would_be_too_long_leaves_the_folder():
    folder = "M" * 200 + " (1999)"
    tag = "{imdb-tt0000001}"
    files = [folder + " %s.mkv" % tag, folder + " {edition-%s}.mkv" % ("x" * 30)]
    renames = servernames.to_jellyfin(folder, files)
    assert "too long" in renames.why and renames.folder == folder


def test_a_long_commentary_is_cut_in_its_own_name():
    tail = ".2 " + "Commentary " * 18 + "x.srt"
    names = [T + ".mkv", T + " {edition-D}.mkv", T + " {edition-D}" + tail]
    names[2] = names[2][:250] + ".srt"
    renames = servernames.to_jellyfin("Moss (1999)", names)
    assert not renames.why
    assert all(plexnames.fits_name(new) for _old, new in renames.files)


def _plex(names, folder=SQUARE, editions=False):
    names = [name + ".mkv" for name in names]
    renames = servernames.to_plex(folder, names, editions)
    assert not renames.why
    after, renamed = _done(folder, names, renames)
    assert _files(servernames.to_plex(after, renamed, editions)) == {}
    return after, [name.removesuffix(".mkv") for name in renamed], renames.notes


def test_plex_gets_its_brackets_and_keeps_the_labels():
    names = [SQUARE, SQUARE + " - DC", SQUARE + " - 1080p", SQUARE + " - old"]
    after, renamed, _notes = _plex(names)
    assert after == T
    assert renamed == [T, T + " - DC", T + " - 1080p", T + " - old"]


def test_labels_become_editions_where_that_is_asked_for():
    names = [SQUARE, SQUARE + " - DC", SQUARE + " - DC AV1", SQUARE + " - AV1",
             SQUARE + " - 1080p", SQUARE + " - old", SQUARE + " - DC - Part1"]
    _after, renamed, _notes = _plex(names, editions=True)
    assert renamed == [T, T + " {edition-DC}", T + " {edition-DC AV1}", T + " - AV1",
                       T + " - 1080p", T + " - old", T + " {edition-DC} Part1"]


def test_the_only_version_of_a_film_stays_a_label():
    assert _plex([SQUARE + " - DC"], editions=True)[1] == [T + " - DC"]


def test_an_edition_too_long_for_plex_stays_a_label_and_is_said():
    long = "The Cut That Was Shown Once At A Fair"
    _after, renamed, notes = _plex([SQUARE, SQUARE + " - " + long], editions=True)
    assert renamed[1] == T + " - " + long
    assert long in notes[0]


@pytest.mark.parametrize("edition", ["", DC, "AV1", DC + " AV1"])
@pytest.mark.parametrize("part", ["", "Part1"])
def test_there_and_back_leaves_the_names_as_they_were(edition, part):
    names = [T + ".mkv", " ".join(filter(None, (
        T, "{edition-%s}" % edition if edition else "", part))) + ".mkv"]
    names = list(dict.fromkeys(names))
    there = _done(T, names, servernames.to_jellyfin(T, names))
    back = _done(*there, servernames.to_plex(*there, True))
    want = [name.replace(" {edition-AV1}", " - AV1") for name in names]
    if edition == "AV1" and part:
        want = [T + ".mkv", T + " - AV1 - Part1.mkv"]
    if not edition and part:
        want = names
    assert back == (T, want)


@pytest.mark.parametrize("names, after", [
    ([T, T + " {edition-DC}", T + " {edition-DC}.en.srt"],
     [T, T + " - {edition-DC}", T + " - {edition-DC}.en.srt"]),
    ([T, T + " {edition-AV1}"], [T, T + " - {edition-AV1}"]),
    ([T, T + " {edition-DC}", T + " - 1080p"],
     [T, T + " - {edition-DC}", T + " - 1080p"]),
    ([T + " Part1", T + " Part2", T + " {edition-DC} Part1", T + " {edition-DC} Part2"],
     [T + " - Part1", T + " - Part2", T + " - {edition-DC} - Part1",
      T + " - {edition-DC} - Part2"]),
    ([T + " {edition-DC}", T + " (old)"], [T + " - {edition-DC}", T + " - old"]),
    ([T + " {edition-DC}"], [T + " {edition-DC}"]),
])
def test_names_for_both_keep_plexs_tag_behind_the_dash(names, after):
    names = [name if name.endswith(".srt") else name + ".mkv" for name in names]
    renames = servernames.to_jellyfin(T, names, both=True)
    folder, renamed = _done(T, names, renames)
    assert (folder, [name.removesuffix(".mkv") for name in renamed]) == (T, after)
    # Neither server needs any of it renamed again.
    for layout in (servernames.JELLYFIN, servernames.PLEX):
        assert not layout.film(folder, renamed, True, True).files


def test_labels_become_tags_that_both_read():
    names = [SQUARE + ".mkv", SQUARE + " - DC.mkv", SQUARE + " - DC - Part1.mkv",
             SQUARE + " - 1080p.mkv"]
    _folder, renamed = _done(SQUARE, names, servernames.to_plex(SQUARE, names, True, True))
    assert renamed == [T + ".mkv", T + " - {edition-DC}.mkv",
                       T + " - {edition-DC} - Part1.mkv", T + " - 1080p.mkv"]


@pytest.mark.parametrize("layout, show, folder", [
    (servernames.JELLYFIN, "Show (2005) {tvdb-5}", "extras"),
    (servernames.PLEX, "Show (2005) {tvdb-5}", "Other")])
def test_the_folders_of_a_show(layout, show, folder):
    assert layout.show(show) == show
    assert layout.inner("extras") == folder
    assert layout.inner("Season 01") == "Season 01"
    assert servernames.PLEX.show("Show (2005) [tvdbid-5]") == show


def test_a_split_episode_converted_as_well_is_pointed_out():
    said = servernames.JELLYFIN.episode
    assert said("Show (2005) - s01e02 - Title - pt1 [AV1].mkv")
    assert not said("Show (2005) - s01e02 - Title [AV1].mkv")
    assert not said("Show (2005) - s01e02 - Title - pt1.mkv")
