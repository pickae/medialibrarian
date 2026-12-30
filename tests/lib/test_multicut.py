"""One file with every cut of a film: its editions, their chapters, and what is found
wrong with it."""

from __future__ import annotations

import pytest

from medialib.lib import cutmap, multicut
from medialib.lib.multicut import Atom, Play

pytestmark = pytest.mark.pure


def _span(first, end):
    return cutmap.Span(first, end, first / 24, end / 24)


def _map(*shared):
    return cutmap.CutMap("/f/long.mkv", "/f/short.mkv", tuple(
        cutmap.Shared(_span(*ours), _span(*theirs)) for ours, theirs in shared),
        (), (), ("sound", "picture"))


def test_ranges_that_follow_each_other_are_one():
    assert multicut.played(_map(((0, 100), (0, 100)), ((100, 200), (100, 200)),
                                ((300, 400), (200, 300)))) == ((0, 200), (300, 400))


def test_scenes_of_its_own_are_played_where_the_file_has_them():
    found = _map(((0, 100), (0, 100)), ((150, 300), (120, 270)))._replace(
        only_other=(_span(100, 120), _span(270, 280)))
    places = ((310, 330), (330, 340))
    assert multicut.played(found, places) == ((0, 100), (310, 330), (150, 300), (330, 340))


def test_no_range_reaches_into_what_is_stored_behind_it():
    np = pytest.importorskip("numpy")
    times = np.array([0.0, 0.04, 0.08, 0.12, 9.0, 9.04, 9.08])
    first, own = multicut.ranges(times, ((0, 4), (4, 7)))
    assert first == (0.0, pytest.approx(0.16))
    assert own == (pytest.approx(8.96), pytest.approx(9.12))


def test_a_range_starts_between_two_frames():
    times = [0.0, 0.042, 0.083, 0.125]
    assert multicut.edge(times, 0) == 0
    assert multicut.edge(times, 2) == pytest.approx(0.0625)
    np = pytest.importorskip("numpy")
    assert multicut.edge(np.array(times), 4) == pytest.approx(0.167)


class TestAtoms:
    MARKS = ((0.0, "Harbour"), (30.0, "Storm"), (60.0, "Salt"))

    def test_the_whole_film(self):
        assert multicut.atoms([(0.0, 90.0)], self.MARKS) == (
            Atom(0, 30, "Harbour"), Atom(30, 60, "Storm"), Atom(60, 90, "Salt"))

    def test_a_join_within_a_chapter_is_hidden(self):
        assert multicut.atoms([(0.0, 10.0), (20.0, 90.0)], self.MARKS) == (
            Atom(0, 10, "Harbour"), Atom(20, 30, "Harbour", True),
            Atom(30, 60, "Storm"), Atom(60, 90, "Salt"))

    def test_a_chapter_begun_in_a_scene_left_out_begins_after_it(self):
        assert multicut.atoms([(0.0, 25.0), (40.0, 90.0)], self.MARKS) == (
            Atom(0, 25, "Harbour"), Atom(40, 60, "Storm"), Atom(60, 90, "Salt"))

    def test_a_chapter_left_out_whole_is_not_listed(self):
        assert multicut.atoms([(0.0, 30.0), (60.0, 90.0)], self.MARKS) == (
            Atom(0, 30, "Harbour"), Atom(60, 90, "Salt"))

    def test_a_scene_behind_the_film_goes_on_with_the_chapter_before_it(self):
        assert multicut.atoms([(0.0, 25.0), (90.0, 95.0), (40.0, 90.0)], self.MARKS, 90.0)[:3] == (
            Atom(0, 25, "Harbour"), Atom(90, 95, "Harbour", True), Atom(40, 60, "Storm"))

    def test_a_film_without_chapters(self):
        assert multicut.atoms([(0.0, 30.0), (60.0, 90.0)], ()) == (
            Atom(0, 30, "", True), Atom(60, 90, "", True))


@pytest.mark.parametrize("names,said", [
    (["Extended", "Theatrical"], ["Extended", "Theatrical"]),
    (["Extended", ""], ["Extended", "Shorter cut"]),
    (["", "", ""], ["Longer cut", "Shorter cut", "Shorter cut (2)"])])
def test_what_the_editions_are_called(names, said):
    assert multicut.edition_names(names) == said


def test_the_files_written(tmp_path):
    film = tmp_path / "Harbour Tales & Salt.mkv"
    film.write_bytes(b"1234")
    plays = [Play("Extended", ((0, 48),), (Atom(0, 2, "Tide & Mud"),)),
             Play("Shorter cut", ((0, 24),), (Atom(0, 1, "Tide & Mud"), Atom(1, 2, "", True)))]
    chapters = multicut.chapters_xml(plays)
    assert chapters.count("<EditionFlagOrdered>1<") == 2
    assert chapters.count("<EditionFlagDefault>1<") == 1
    assert "Tide &amp; Mud" in chapters and chapters.count("<ChapterFlagHidden>1<") == 1
    tags = multicut.tags_xml(plays, [str(film)], "Harbour Tales & Salt")
    # The film's own title comes last.
    assert tags.rindex("Harbour Tales &amp; Salt</String>") > tags.rindex("Shorter cut</String>")
    for uid in {line.split("<")[0] for line in chapters.split("<EditionUID>")[1:]}:
        assert "<EditionUID>%s<" % uid in tags
    assert multicut.identity(str(film))[:2] == ["Harbour Tales & Salt.mkv", 4]


class TestTheSoundAtAJoin:
    """Two cuts of sixty and forty seconds: twenty seconds are left out."""

    FOUND = _map(((0, 1440), (0, 1440)), ((1920, 3360), (1440, 2880)))

    @staticmethod
    def _films(change=None):
        np = pytest.importorskip("numpy")
        rng = np.random.default_rng(3)
        whole = np.repeat(rng.normal(0, 1, 1400), 10).astype(np.float32)
        short = np.concatenate([whole[:6000], whole[8000:]]) + 0.7
        if change:
            change(short, rng)
        return [cutmap.Film(name, None, None, sound) for name, sound in
                (("long", whole), ("short", short))]

    def test_the_same_at_another_level(self):
        assert multicut.other_at_joins(self.FOUND, *self._films()) == []

    def test_the_same_a_little_later_all_the_way_through(self):
        np = pytest.importorskip("numpy")
        long, short = self._films()
        later = short._replace(loudness=np.concatenate([np.zeros(21), short.loudness]))
        assert multicut.other_at_joins(self.FOUND, long, later) == []

    def test_later_after_the_join_only(self):
        np = pytest.importorskip("numpy")
        found = _map(((0, 1440), (0, 1440)), ((1920, 2400), (1440, 1920)),
                     ((2400, 3360), (1920, 2880)))
        long, short = self._films()
        sound = short.loudness
        later = np.concatenate([sound[:6000], sound[5990:8000], sound[8010:]])
        assert multicut.other_at_joins(found, long, short) == []
        assert multicut.other_at_joins(
            found, long, short._replace(loudness=later)) == [60.0]

    def test_music_that_runs_on_over_the_scene(self):
        def change(short, rng):
            short[6000:6500] = rng.normal(0, 1, 50).repeat(10)
        assert multicut.other_at_joins(self.FOUND, *self._films(change)) == [60.0]

    def test_another_language_everywhere(self):
        def change(short, rng):
            short[:] = rng.normal(0, 1, len(short) // 10).repeat(10)
        assert multicut.other_at_joins(self.FOUND, *self._films(change)) is None

    def test_silence_in_both_is_the_same(self):
        long, short = self._films()
        long.loudness[5500:6000] = long.loudness[8000:8500] = -5.0
        short.loudness[5500:6500] = -4.3
        assert multicut.other_at_joins(self.FOUND, long, short) == []


def test_a_fade_graded_apart_is_the_cuts_own_and_another_shot_is_not():
    np = pytest.importorskip("numpy")
    size = cutmap.WIDTH * cutmap.HEIGHT
    rng = np.random.default_rng(3)
    shot, another, faded = (rng.normal(110, 30, size) for _ in range(3))
    frames = np.tile(shot, (300, 1))
    # As the other master has it: it turns into something else and back, bit by bit.
    turned = frames.copy()
    share = np.interp(np.arange(300), (100, 130, 150, 180), (0, 1, 1, 0))[:, None]
    turned = turned * (1 - share) + faded * share
    swapped = frames.copy()
    swapped[100:150] = another
    times = np.arange(300) / 24

    def film(name, pictures):
        return cutmap.Film(name, pictures.clip(0, 255).astype(np.uint8), times, None)

    found = _map(((0, 300), (0, 300)))
    own, numbers = film("own", frames), np.arange(300)
    assert multicut._picture_wrong(film("made", turned), numbers, own, found) == ""
    assert multicut._picture_wrong(film("made", swapped), numbers, own, found) \
        == "50 frames at 00:00:04.166 are not the cut's own"
