"""Tests for medialib.lib.plexcarry - what a film takes from its copy in the
Plex library, and what it does not and why.

The profiles are written out here; what makes them is pinned in
tests/lib/test_plexcompare.py."""

import pytest

from medialib.lib import acrosscuts, chapterdb, cutmap
from medialib.lib import plexcarry as pcy
from medialib.lib import plexcompare as pc

pytestmark = pytest.mark.pure

STEADY = pc.Timing(7.9, 1.0)
DRIFTING = pc.Timing(7.9, 1 / 1.001)


def _audio(language="fre", channels=6, name="", track=1, lossless=False,
           ietf=""):
    return pc.Audio(track - 1, language, channels, lossless, False, name,
                    track, ietf, 48000)


def _profile(audio=None, commentaries=(), others=(), chapters=0, named=False,
             edition="", path="new.mkv", width=3840):
    return pc.Profile(path, 5955.0, width, 1600, "SDR",
                      tuple(audio if audio is not None else (_audio(),)),
                      tuple(commentaries), tuple(others), chapters, named,
                      edition)


def _plan(new, old, timing=STEADY, untimed="", keeps=lambda _a: True,
          transcripts=lambda _a: (), chapters=None, keep_audio=False,
          keep_tracks=False, subtitle_timing=None, same=None, **more):
    return pcy.plan(new, old, timing, untimed, keeps, transcripts, chapters,
                    keep_audio, keep_tracks, subtitle_timing=subtitle_timing,
                    same=lambda _mine, _theirs: same, **more)


NAMED = chapterdb.Existing(5942.0, ("Prologue", "Opening credits", "Harbour"),
                           (0.0, 199.2, 288.6))
NUMBERED = chapterdb.Existing(5942.0, ("Chapter 01", "Chapter 02", "Chapter 03"),
                              (0.0, 433.7, 1056.8))


class TestCommentaryNames:

    def test_a_numbered_commentary_takes_the_librarys_name(self):
        """The case that started it: the same commentary, numbered in the new
        copy and named in the library's."""
        new = _profile(commentaries=[_audio(channels=2, name="Commentary 1",
                                            track=2)])
        old = _profile(path="old.mkv", width=1920, commentaries=[
            _audio(channels=2, name="French commentary with the director",
                   track=2)])
        found = _plan(new, old)
        assert found.names == ((2, "French commentary with the director"),)
        assert found.audio == ()

    def test_names_need_no_sync(self):
        new = _profile(commentaries=[_audio(channels=2, name="Commentary",
                                            track=2)])
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2)])
        found = _plan(new, old, timing=None, untimed="cut differently")
        assert found.names == ((2, "With the director"),)

    @pytest.mark.parametrize("old_names, old_language", [
        (("With the director", "With the cast"), "fre"),
        (("With the director",), "eng")])
    def test_counts_or_languages_that_differ_name_nothing(self, old_names,
                                                          old_language):
        new = _profile(commentaries=[_audio(channels=2, name="Commentary 1",
                                            track=2)])
        old = _profile(path="old.mkv", commentaries=[
            _audio(old_language, 2, name, track=2 + index)
            for index, name in enumerate(old_names)])
        assert _plan(new, old).names == ()

    def test_a_named_commentary_keeps_its_name(self):
        new = _profile(commentaries=[_audio(channels=2, name="Cast commentary",
                                            track=2)])
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="Director's commentary", track=2)])
        assert _plan(new, old).names == ()


class TestCarriedAudio:

    def test_commentaries_the_new_copy_lacks_come_with_their_transcripts(self):
        commentary = _audio(channels=2, name="With the director", track=2)
        old = _profile(path="old.mkv", commentaries=[commentary])
        found = _plan(_profile(), old,
                      transcripts=lambda audio: (("old 2 With.en.srt", "en"),))
        assert [(item.kind, item.audio, item.transcripts)
                for item in found.audio] == [
            ("commentary", commentary, (("old 2 With.en.srt", "en"),))]
        assert found.carried == (
            'the commentary "With the director", with its transcripts',)

    def test_lower_resolution_and_a_cut_inside_stays_mixed_and_says_why(self):
        old = _profile(path="old.mkv", width=1920, commentaries=[
            _audio(channels=2, name="With the director", track=2)])
        found = _plan(_profile(), old, timing=None,
                      untimed="the offset changes along the film")
        assert found.audio == ()
        assert found.left == (
            'the commentary "With the director", whisper transcribing it: '
            "the two cannot be put in sync (the offset changes along the "
            "film)",)

    def test_a_lossy_soundtrack_at_another_speed_is_left(self):
        old = _profile(path="old.mkv", audio=[_audio("ger", 6, track=2)])
        found = _plan(_profile(), old, timing=DRIFTING)
        assert found.audio == ()
        assert "a lossy track cannot be put to the new one's" in found.left[0]

    def test_a_lossy_commentary_at_another_speed_is_put_to_it_in_opus(self):
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2)])
        found = _plan(_profile(), old, timing=DRIFTING, lossless_target="flac")
        (item,) = found.audio
        assert item.encode and item.stretch
        assert "(to opus, put to the new file's speed)" in found.carried[0]

    def test_a_lossy_commentary_in_step_goes_across_as_it_is(self):
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2)])
        (item,) = _plan(_profile(), old).audio
        assert not item.encode and not item.stretch

    def test_the_audio_part_leaves_a_lossy_commentary_at_another_speed(self):
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2)])
        found = _plan(_profile(), old, timing=DRIFTING, keep_audio=True)
        assert found.audio == ()

    def test_a_lossless_track_at_another_speed_is_put_to_it_in_opus(self):
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2,
                   lossless=True)])
        (item,) = _plan(_profile(), old, timing=DRIFTING).audio
        assert item.encode and item.stretch

    def test_the_audio_part_takes_a_lossless_track_as_it_is(self):
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2,
                   lossless=True)])
        (item,) = _plan(_profile(), old, keep_audio=True).audio
        assert not item.encode and not item.stretch
        assert "to opus" not in _plan(_profile(), old,
                                      keep_audio=True).carried[0]

    def test_and_the_other_parts_encode_it(self):
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2,
                   lossless=True)])
        (item,) = _plan(_profile(), old, keep_tracks=True).audio
        assert item.encode and not item.stretch

    def test_the_audio_part_leaves_a_lossless_track_at_another_speed(
            self):
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2,
                   lossless=True)])
        found = _plan(_profile(), old, timing=DRIFTING, keep_audio=True)
        assert found.audio == ()
        assert "a lossless track cannot be put to the new one's" \
            in found.left[0]

    def test_numbered_commentaries_against_more_named_ones_are_left(self):
        new = _profile(commentaries=[_audio(channels=2, name="Commentary 1",
                                            track=2)])
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2),
            _audio(channels=2, name="With the cast", track=3)])
        found = _plan(new, old)
        assert found.audio == () and found.names == ()
        assert found.left == ("2 commentaries against the new file's 1, which "
                              "are only numbered: which of them it lacks "
                              "cannot be told",)

    def test_named_commentaries_take_the_ones_they_lack(self):
        new = _profile(commentaries=[_audio(channels=2, name="With the cast",
                                            track=2)])
        old = _profile(path="old.mkv", commentaries=[
            _audio(channels=2, name="With the director", track=2),
            _audio(channels=2, name="With the cast", track=3)])
        (item,) = _plan(new, old).audio
        assert item.audio.name == "With the director"

    def test_a_language_the_new_copy_lacks_and_keeps(self):
        german = _audio("ger", 6, track=2)
        old = _profile(path="old.mkv", audio=[_audio(), german])
        (item,) = _plan(_profile(), old).audio
        assert (item.kind, item.audio) == ("soundtrack", german)

    def test_a_language_the_improved_copy_drops_is_left_and_said(self):
        old = _profile(path="old.mkv", audio=[_audio(), _audio("ger", track=2)])
        found = _plan(_profile(), old,
                      keeps=lambda audio: audio.language == "fre")
        assert found.audio == ()
        assert found.left == ("the ger soundtrack (5.1): not a language the "
                              "improved copy keeps",)

    @pytest.mark.parametrize("same, timing, said", [
        (True, DRIFTING, "without encoding it again"),
        (True, None, "the two cannot be put in sync ()")])
    def test_a_better_soundtrack_out_of_step_is_left_and_said(
            self, same, timing, said):
        old = _profile(path="old.mkv", audio=[_audio(channels=8)])
        found = _plan(_profile(), old, timing=timing, same=same)
        assert found.audio == () and len(found.left) == 1
        assert found.left[0].startswith("the fre soundtrack 7.1 (better than")
        assert found.left[0].endswith(said)

    def test_one_in_a_language_the_improved_copy_drops_is_not(self):
        old = _profile(path="old.mkv", audio=[_audio(channels=8)])
        found = _plan(_profile(), old, keeps=lambda _a: False)
        assert (found.left, found.audio) == ((), ())

    @pytest.mark.parametrize("more", [
        {"same": None}, {"same": True, "keep_tracks": True},
        {"same": True, "better_audio": "add"}])
    def test_one_not_to_go_in_its_place_is_added(self, more):
        better = _audio(channels=8, name="The library's")
        (item,) = _plan(_profile(), _profile(path="old.mkv", audio=[better]),
                        **more).audio
        assert (item.kind, item.audio, item.encode) == (
            "soundtrack", better, False)

    def test_a_better_one_of_the_same_recording_replaces_the_films_own(self):
        own, better = _audio(name="Mine"), _audio(channels=8, track=3)
        found = _plan(_profile([own]), _profile(path="old.mkv", audio=[better]),
                      same=True)
        (item,) = found.audio
        assert (item.audio, item.over) == (better, own)
        assert found.carried == (
            "the fre soundtrack 7.1 (better than the film's 5.1) in place of "
            'its own "Mine"',)

    def test_a_lossless_one_is_encoded_on_its_way(self):
        old = _profile(path="old.mkv", audio=[_audio(channels=8, lossless=True)])
        found = _plan(_profile(), old, timing=DRIFTING)
        (item,) = found.audio
        assert item.encode and item.stretch
        assert "(to opus, put to the new file's speed)" in found.carried[0]

    def test_with_the_setting_off_it_is_neither_measured_nor_said(self):
        def asked(*_pair):
            raise AssertionError("measured")
        old = _profile(path="old.mkv", audio=[_audio(channels=8)])
        found = pcy.plan(_profile(), old, STEADY, "", lambda _a: True,
                         lambda _a: (), same=asked, in_step=asked,
                         better_audio="off")
        assert (found.audio, found.left) == ((), ())

    def test_one_with_a_timing_of_its_own_goes_by_that(self):
        old = _profile(path="old.mkv", audio=[_audio(channels=8)])
        (item,) = _plan(_profile(), old,
                        in_step=lambda _track, _timing: DRIFTING._replace(
                            speed=1.0, start=3.0)).audio
        assert item.timing == pc.Timing(3.0, 1.0)

    def test_one_cut_differently_from_the_film_is_left(self):
        old = _profile(path="old.mkv", audio=[_audio(channels=8)])
        found = _plan(_profile(), old, in_step=lambda _track, _timing: None)
        assert found.audio == ()
        assert found.left[0].endswith(
            "it does not follow the film's own from start to end")

    def test_bonus_audio_of_a_kind_the_new_copy_lacks(self):
        score = _audio("zxx", 2, "Isolated Score", track=3)
        old = _profile(path="old.mkv", others=[score])
        (item,) = _plan(_profile(), old).audio
        assert (item.kind, item.audio) == ("other", score)

    def test_no_audio_description_beside_a_soundtrack_in_its_language(self):
        """The improved copy would drop it again."""
        described = _audio("fre", 2, "Audio Description", track=3)
        old = _profile(path="old.mkv", others=[described])
        found = _plan(_profile(), old)
        assert found.audio == ()
        assert found.left == (
            'the audio description track "Audio Description": the improved '
            "copy keeps no audio description beside a soundtrack in its "
            "language",)

    def test_an_audio_description_in_a_language_without_one_is_taken(self):
        described = _audio("ger", 2, "Audio Description", track=3)
        old = _profile(path="old.mkv", others=[described])
        (item,) = _plan(_profile(), old).audio
        assert (item.kind, item.audio) == ("other", described)

    def test_the_tracks_part_takes_it_beside_a_soundtrack_in_its_language(
            self):
        """The part takes away the drop, so the description goes across."""
        described = _audio("fre", 2, "Audio Description", track=3)
        old = _profile(path="old.mkv", others=[described])
        (item,) = _plan(_profile(), old, keep_tracks=True).audio
        assert (item.kind, item.audio) == ("other", described)


class TestChapters:

    def test_named_chapters_are_carried_into_the_new_time(self):
        found = _plan(_profile(chapters=12), _profile(path="old.mkv"),
                      timing=DRIFTING, chapters=NAMED)
        assert found.chapters is not None
        starts = [start for start, _name in found.chapters.chapters]
        assert starts[0] == 0.0
        assert starts[1] == pytest.approx(7.9 + 199.2 / 1.001, abs=0.001)
        assert [name for _start, name in found.chapters.chapters] == list(
            NAMED.names)

    def test_named_chapters_of_its_own_are_kept(self):
        found = _plan(_profile(chapters=12, named=True),
                      _profile(path="old.mkv"), chapters=NAMED)
        assert found.chapters is None

    def test_chapters_need_the_two_in_sync(self):
        found = _plan(_profile(), _profile(path="old.mkv"), timing=None,
                      untimed="no stretch of the two soundtracks matched",
                      chapters=NAMED)
        assert found.chapters is None
        assert found.left == ("the 3 named chapters: the two cannot be put in "
                              "sync (no stretch of the two soundtracks "
                              "matched)",)


    def test_numbered_chapters_are_carried_where_it_has_none(self):
        """The case that started it: a new copy with no chapters at all, the
        library's numbered, and more logos in front of the new one."""
        found = _plan(_profile(), _profile(path="old.mkv"),
                      timing=pc.Timing(21.6, 1.0), chapters=NUMBERED)
        assert found.chapters is not None
        assert [start for start, _name in found.chapters.chapters] == [
            0.0, pytest.approx(455.3), pytest.approx(1078.4)]
        assert found.carried == ("the 3 numbered chapters, to the new file's "
                                 "time",)

    def test_numbered_chapters_of_its_own_are_kept(self):
        found = _plan(_profile(chapters=12), _profile(path="old.mkv"),
                      chapters=NUMBERED)
        assert found.chapters is None
        assert found.carried == found.left == ()

    def test_the_subtitles_time_them_where_the_soundtracks_cannot(self):
        asked = []

        def by_subtitles():
            asked.append(True)
            return pc.Timing(21.6, 1.0), ""

        found = _plan(_profile(), _profile(path="old.mkv"), timing=None,
                      untimed="one of them has no soundtrack",
                      chapters=NUMBERED, subtitle_timing=by_subtitles)
        assert asked == [True]
        assert found.chapters.chapters[1][0] == pytest.approx(455.3)
        assert found.carried == ("the 3 numbered chapters, to the new file's "
                                 "time (timed by their subtitles)",)

    def test_the_subtitles_are_not_asked_when_the_soundtracks_answered(self):
        def by_subtitles():
            raise AssertionError("asked")

        found = _plan(_profile(), _profile(path="old.mkv"), chapters=NAMED,
                      subtitle_timing=by_subtitles)
        assert found.chapters is not None

    def test_neither_in_sync_says_both_why(self):
        found = _plan(_profile(), _profile(path="old.mkv"), timing=None,
                      untimed="one of them has no soundtrack", chapters=NAMED,
                      subtitle_timing=lambda: (
                          None, "nor do their subtitles line up"))
        assert found.chapters is None
        assert found.left == ("the 3 named chapters: the two cannot be put in "
                              "sync (one of them has no soundtrack; nor do "
                              "their subtitles line up)",)


def test_a_different_edition_carries_nothing():
    found = _plan(_profile(edition="Extended"), _profile(
        path="old.mkv", commentaries=[_audio(channels=2, name="Commentary")]), None,
        chapters=NAMED)
    assert not found.anything
    assert found.left == ("nothing: a different edition (editions differ: "
                          "Extended vs no edition), kept beside it",)


@pytest.mark.parametrize("timing, one_cut", [(STEADY, False), (None, True)])
def test_an_edition_only_one_names_carries_where_the_audio_shows_one_cut(
        timing, one_cut):
    found = _plan(_profile(edition="Extended"), _profile(path="old.mkv"), timing,
                  chapters=NAMED, one_cut=one_cut,
                  subtitle_timing=lambda: (STEADY, ""))
    assert found.chapters is not None and found.left == ()


def test_chapters_are_not_carried_into_a_file_holding_several_cuts():
    """Its own are what makes the cuts; one list would replace them all."""
    new = _profile()._replace(editions=2, chapters=3, named_chapters=False)
    found = _plan(new, _profile(path="old.mkv"), chapters=NAMED)
    assert found.chapters is None
    assert found.carried == ()
    assert found.left == (
        "the 3 named chapters: the new file holds several cuts, each with "
        "chapters of its own",)


class TestFromAnotherCut:
    """The library's copy is another cut of the film, and mapped."""

    COVERS = acrosscuts.Across((acrosscuts.Passage(0, 100, 0),
                                acrosscuts.Passage(160, 6000, 100)), ())
    LACKS = COVERS._replace(missing=(cutmap.Span(0, 2160, 0.0, 90.0),))
    SPOKEN = _audio(channels=2, name="With the director", track=2)
    OLD = _profile(path="old.mkv", edition="Extended", commentaries=[SPOKEN],
                   audio=[_audio(), _audio("ger", track=3, lossless=True)])

    def _found(self, across, **more):
        return _plan(_profile(), self.OLD, None, "cut differently inside",
                     across=across, **more)

    def test_without_a_map_nothing_is_taken(self):
        assert not self._found(None, chapters=NAMED).anything

    def test_tracks_that_only_have_to_be_cut_are_named_after_it(self):
        found = self._found(self.COVERS)
        assert [(item.audio.name, item.kind, item.encode) for item in found.audio] == [
            ("With the director (Extended Cut)", "commentary", False),
            ("(Extended Cut)", "soundtrack", True)]
        assert found.across is self.COVERS and not found.left

    def test_one_that_lacks_a_scene_is_left_and_the_chapters_are_not(self):
        found = self._found(self.LACKS, chapters=NAMED)
        assert found.audio == ()
        assert all("no sound for 0:01:30 of the new file" in line for line in found.left)
        assert [name for _start, name in found.chapters.chapters] == list(NAMED.names)
        assert found.chapters.chapters[1][0] == pytest.approx(199.2 - 60)

    def test_what_it_lacks_is_filled_where_that_is_asked_for(self):
        found = self._found(self.LACKS, fill=True)
        assert [(item.audio.name, item.filling) for item in found.audio] == [
            ("With the director (Extended Cut, padded)", _profile().audio[0]),
            ("(Extended Cut, padded)", _profile().audio[0])]
        assert "with the film's own fre sound in 0:01:30 it lacks" in found.carried[0]

    def test_what_lacks_nothing_is_not_called_filled(self):
        found = self._found(self.COVERS, fill=True)
        assert [item.audio.name for item in found.audio] == [
            "With the director (Extended Cut)", "(Extended Cut)"]

    def test_the_films_default_sound_fills_it(self):
        spoken = _audio("fre", track=4)._replace(default=True)
        found = _plan(_profile(audio=[_audio(), spoken]), self.OLD, None, "",
                      across=self.LACKS, fill=True)
        assert {item.filling for item in found.audio} == {spoken}

    @pytest.mark.parametrize("missing,keep_audio,why", [
        (4000.0, False, "too much to fill"), (90.0, True, "may need encoding")])
    def test_what_is_not_filled(self, missing, keep_audio, why):
        lacks = self.COVERS._replace(missing=(cutmap.Span(0, 1, 0.0, missing),))
        found = self._found(lacks, fill=True, keep_audio=keep_audio)
        assert found.audio == () and all(why in line for line in found.left)

    def test_a_filled_track_is_not_taken_to_another_cut(self):
        old = self.OLD._replace(audio=(_audio("ger")._replace(padded=True),),
                                commentaries=(self.SPOKEN._replace(padded=True),))
        assert not _plan(_profile(), old, None, "", across=self.COVERS,
                         fill=True).audio

    def test_a_complete_one_replaces_a_filled_one(self):
        german = _audio("ger", track=5, name="(Extended Cut, padded)")._replace(
            padded=True)
        spoken = _audio(name="With the director (Extended Cut, padded)",
                        track=6)._replace(padded=True)
        new = _profile(audio=[_audio(), german], commentaries=[spoken])
        for across, timing in ((self.COVERS, None), (None, STEADY)):
            old = self.OLD if across else self.OLD._replace(edition="")
            found = _plan(new, old, timing, "", across=across)
            assert [(item.kind, item.over) for item in found.audio] == [
                ("commentary", spoken), ("soundtrack", german)]
        found = _plan(new, self.OLD, None, "", across=self.LACKS, fill=True)
        assert found.audio == ()

    def test_the_same_cuts_filled_track_goes_with_the_film(self):
        filled = _audio("ger", track=3, name="(Extended Cut, padded)")._replace(
            padded=True)
        old = _profile(path="old.mkv", audio=[_audio(), filled])
        assert [item.audio for item in _plan(_profile(), old, STEADY, "").audio] == [filled]
        whole = _audio("ger", track=4)
        both = old._replace(audio=(_audio(), filled, whole))
        assert [item.audio for item in _plan(_profile(), both, STEADY, "").audio] == [whole]

    def test_with_keep_audio_a_lossless_one_is_left(self):
        found = self._found(self.COVERS, keep_audio=True)
        assert [item.kind for item in found.audio] == ["commentary"]
        assert "cannot be cut without encoding" in found.left[0]

    def test_names_and_better_soundtracks_are_not_taken(self):
        new = _profile(audio=[_audio(channels=2)], commentaries=[
            _audio(channels=2, name="Commentary 1", track=2)])
        old = self.OLD._replace(audio=(_audio(),))
        found = _plan(new, old, None, "", across=self.COVERS)
        assert found.names == () and found.audio == ()

    def test_a_second_run_finds_it_already_there(self):
        new = _profile(audio=self.OLD.audio, commentaries=[
            _audio(channels=2, name="With the director (Extended Cut)", track=2)])
        old = self.OLD._replace(commentaries=(self.SPOKEN, _audio(
            channels=2, name="With the cast", track=4)))
        found = _plan(new, old, None, "", across=self.COVERS)
        assert [item.audio.name for item in found.audio] == ["With the cast (Extended Cut)"]


@pytest.mark.parametrize("old,worth", [
    (_profile(), False),
    (_profile(audio=[_audio("ger")]), True),
    (_profile(commentaries=[_audio(name="With the director")]), True),
    (_profile(chapters=3, named=True), True)])
def test_what_makes_it_worth_mapping_another_cut(old, worth):
    assert pcy.worth_mapping(_profile(), old) is worth
