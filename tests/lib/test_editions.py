"""Tests for medialib.lib.editions - the shipped vocabulary of what counts
as an edition of a film.

What is pinned here is the boundary in both directions: the labels Plex's own
documents, the community inventories of alternate cuts and this library's own
shelves use settle, and the things a download says about its file - plus
punctuation, bare numbers and stray prose - do not. The matcher is a
word-boundary search over the shipped list, so the inflected forms are
pinned as words in their own right ("cut" must not be claimed to reach
"cutting"), and the known gaps are pinned too: a rule that cannot see a cut
is worse than useless when it guesses.
"""

import pytest

from medialib.lib import editions

pytestmark = pytest.mark.pure


class TestWhatSettles:
    @pytest.mark.parametrize("text", [
        # Plex's own examples.
        "Theatrical Release", "Director's Cut", "Extended Edition",
        "Unrated", "Final Cut",
        # Community inventories of alternate cuts.
        "Alternate Cut", "Workprint Version", "Uncut", "Recut",
        "International Version", "Producer's Cut", "Broadcast Version",
        "Censored", "Unedited", "TV Version",
        # Restorations and remasters, with the year a library carries them by.
        "2001 Restoration", "Remastered", "Restored", "Reconstructed",
        # Commemoratives and collector wording.
        "50th Anniv", "Anniversary Edition", "Special Edition",
        "Collector's Edition", "Pre-Release Version",
        # Presentation of the film itself.
        "Colorized", "Silent version", "IMAX", "3D", "Mono",
        "Original Mono Track", "Reissue 1936 soundtrack",
        "Hand-Colored", "Black-and-White", "Black and White",
        # Language versions.
        "English", "German", "Spanish", "Dutch", "French", "Italian",
        # Abbreviations the library's own shelves use.
        "DC", "SE",
        # The catalogues' favourites, and plurals carried by their
        # qualifiers - a bare plural is a title word like a bare noun.
        # Digits and possessives qualify as much as words do, and the
        # accents fold the way the bonus categories fold theirs.
        "Alternative Versions", "Redux", "Ultimate Cut", "Definitive",
        "Radio Edit", "1984 Edition", "Special Édition",
        # The wider research: editing stages carry "cut", borders and
        # censors impose cuts, and a film re-scored or re-dubbed carries a
        # cut of its own. "4K Restoration" settles HERE - the download-
        # details strip takes the "4K" off before the tag is written.
        "Assembly Cut", "Rough Cut", "Fine Cut", "European Version",
        "Widescreen", "Wide Screen", "Alternate Score", "Dubbed Version",
        "4K Restoration", "Special Wide Screen Edition",
    ])
    def test_these_settle(self, text):
        assert editions.settles_as_edition(text)


class TestADirectorsCutInEverySpelling:
    """The label Plex's own documents lead with, settled however a library
    writes it: with or without the possessive, hyphenated, capitalised, or
    carrying whose cut it was."""

    @pytest.mark.parametrize("text", [
        "Director's Cut", "Directors Cut", "directors-cut", "director's cut",
        "DIRECTOR'S CUT", "The Director's Cut", "The Halvor Cut",
        "Unrated Director's Cut",
    ])
    def test_it_settles(self, text):
        assert editions.settles_as_edition(text)

    @pytest.mark.parametrize("text", [
        # What a download says about its own file.
        "1080p", "WEB-DL x265", "DVD", "BluRay", "NTSC", "2160p HDR",
        "ESub ~ RemxDoc", "Dual Audio",
        # Punctuation, bare numbers and years.
        "", "-", ".", "|", "( )", "2001",
        # Words that merely look like a listed one, or lean on it without
        # naming a cut: the bounds hold, and the bare marketing words are
        # no cut either ("Special EDITION" settles on the noun, not here).
        "cutting", "versioning", "special", "collector", "completion",
        "enhanced",
        # The bare-noun guard: a cut, an edition, a version, an edit or a
        # release settles only where a qualifier carries it. Articles
        # carry nothing, so the film's own title words stay out of the
        # tag however they are spelled.
        "cut", "Cut", "The Cut", "An Edition", "edition", "versions",
        "Release", "Edit",
        # An accent folds away and a folded bare noun is still bare.
        "Édition",
        # A known gap, pinned on purpose: a score replacement named after
        # its composer settles on no word, and the model path is where such
        # a cut gets named - a rule guessing here would be worse than none.
        "1984 Marek Halvor",
    ])
    def test_these_do_not(self, text):
        assert not editions.settles_as_edition(text)


class TestTheListItself:
    def test_the_words_are_shipped_lowercase_and_unique(self):
        words = editions.EDITION_WORDS
        assert words
        assert len(words) == len(set(words))
        assert all(word == word.lower() for word in words)

    def test_a_settling_name_reads_the_same_in_any_case_or_spacing(self):
        assert editions.settles_as_edition("DIRECTOR'S   CUT")
        assert editions.settles_as_edition("extended edition")