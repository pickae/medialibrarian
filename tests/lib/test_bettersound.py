"""Which soundtrack of a library's copy is worth having beside or in place of
the film's own - medialib.lib.bettersound."""

import pytest

from medialib.lib import bettersound as bs
from medialib.lib.plexcompare import Audio

pytestmark = pytest.mark.pure


def _audio(codec, channels=6, lossless=False, objects=False, name="",
           language="eng", ex=False):
    return Audio(0, language, channels, lossless, objects, name, 1, "", 48000,
                 codec, ex)


AC3 = _audio("A_AC3")
EAC3 = _audio("A_EAC3")
EAC3_ATMOS = _audio("A_EAC3", objects=True)
TRUEHD_ATMOS = _audio("A_TRUEHD", 8, lossless=True, objects=True)
DTS = _audio("A_DTS")
DTS_HD = _audio("A_DTS", 8, lossless=True)
AAC = _audio("A_AAC")
STEREO = _audio("A_AAC", 2)
MONO = _audio("A_FLAC", 1, lossless=True)
OPUS = _audio("A_OPUS")


def _decided(mine, theirs, same: "bool | None" = True, **how):
    return [(better.action, better.track, better.over) for better in bs.decide(
        tuple(mine), tuple(theirs), lambda _mine, _theirs: same, **how)]


@pytest.mark.parametrize("mine, theirs, wanted", [
    (AC3, EAC3_ATMOS, (bs.REPLACE, EAC3_ATMOS, AC3)),
    # Converted, the film's own has no objects left.
    (TRUEHD_ATMOS, EAC3_ATMOS, (bs.ADD, EAC3_ATMOS, None)),
    (DTS, DTS_HD, (bs.REPLACE, DTS_HD, DTS)),
    (MONO, DTS, (bs.ADD, DTS, None)),
    (MONO, AC3, (bs.ADD, AC3, None)),
    (EAC3, AC3, None),
    (EAC3, EAC3, None),
    # A place the film has nothing in.
    (EAC3, DTS_HD, (bs.ADD, DTS_HD, None)),
    (DTS, AC3, (bs.ADD, AC3, None)),
    (DTS_HD, AC3, (bs.ADD, AC3, None)),
    # The same channels from a lossless source, as it is or converted before.
    (AAC, _audio("A_TRUEHD", lossless=True),
     (bs.REPLACE, _audio("A_TRUEHD", lossless=True), AAC)),
    (AAC, OPUS, (bs.REPLACE, OPUS, AAC)),
    (_audio("A_TRUEHD", lossless=True), OPUS, None),
    (AC3, _audio("A_AC3", ex=True), (bs.REPLACE, _audio("A_AC3", ex=True), AC3)),
    # Its own sound in fewer channels.
    (EAC3, STEREO, None),
])
def test_one_recording(mine, theirs, wanted):
    assert _decided([mine], [theirs]) == ([wanted] if wanted else [])


@pytest.mark.parametrize("mine, theirs", [
    (EAC3, EAC3), (EAC3, AC3), (AC3, EAC3_ATMOS), (EAC3, MONO), (DTS, DTS)])
def test_another_recording_is_added(mine, theirs):
    assert _decided([mine], [theirs], same=False) == [(bs.ADD, theirs, None)]


def test_another_recording_the_film_has_too_is_not_added_again():
    """As after a run that added it, below the film's own."""
    own, added = DTS, _audio("A_DTS", name="The other mix")
    assert bs.decide((own, added), (added,),
                     lambda mine, theirs: mine == theirs) == []


def test_one_not_known_to_be_the_same_never_takes_the_place():
    assert _decided([AC3], [EAC3_ATMOS], same=None) == [
        (bs.ADD, EAC3_ATMOS, None)]
    assert _decided([EAC3], [AC3], same=None) == []


class TestPadded:
    PADDED = _audio("A_EAC3", 8, name="Surround 7.1 (padded)")

    def test_a_complete_one_takes_its_place(self):
        assert _decided([self.PADDED], [AC3]) == [(bs.REPLACE, AC3, self.PADDED)]

    def test_it_is_never_taken_itself(self):
        assert _decided([AC3], [self.PADDED]) == []


def test_each_kind_has_its_own():
    assert _decided([AC3, DTS], [EAC3_ATMOS, DTS_HD]) == [
        (bs.REPLACE, DTS_HD, DTS), (bs.REPLACE, EAC3_ATMOS, AC3)]


def test_the_best_of_the_film_s_own_is_what_counts():
    assert _decided([AC3, EAC3_ATMOS], [EAC3]) == []


def test_where_nothing_is_converted_objects_stay():
    assert _decided([DTS_HD], [TRUEHD_ATMOS], keep_audio=True) == [
        (bs.REPLACE, TRUEHD_ATMOS, DTS_HD)]
    assert _decided([DTS_HD], [TRUEHD_ATMOS]) == []


def test_told_not_to_replace_it_adds():
    assert _decided([DTS], [DTS_HD], replace=False)[0][:2] == (bs.ADD, DTS_HD)


def test_only_languages_the_film_has():
    assert _decided([AC3], [_audio("A_EAC3", objects=True, language="ger")]) == []


@pytest.mark.parametrize("track, said", [
    (EAC3_ATMOS, "E-AC-3 5.1 with objects"), (DTS_HD, "DTS-HD MA 7.1"),
    (_audio("A_AC3", ex=True), "AC-3 5.1 EX"), (MONO, "FLAC mono"),
    (_audio("", 7, lossless=True), "7ch lossless")])
def test_what_a_track_is_called(track, said):
    assert bs.describe(track) == said
