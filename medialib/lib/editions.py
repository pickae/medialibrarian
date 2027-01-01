"""What an edition of a film is called: the words a name may carry that say
WHICH CUT OR VERSION of the film a file holds, and nothing else.

Shipped with the code as the ceiling of the renaming rules' trust. A rename
writes an ``{edition-...}`` tag out of a file's leftover words only where
they settle as an edition here; words past this list are not guessed at by
rules. With ``-A`` a model is asked instead (:mod:`medialib.lib.aieditions`),
and without one the words stay on the name for a person or the fragments
list to deal with. A wrong edition name is worse than none.

The list is researched, not invented. Plex's own documents name "Theatrical
release, Director's Cut, Extended Edition, Unrated" as the editions, and
draw exactly the line this module enforces against versions: an edition is
a different CUT of a film, while 1080p against 4K or H.264 against HEVC are
the same cut in different encodings and are no edition at all
(support.plex.tv: "Naming and organizing your Movie files", "Multiple
Editions - Movies", "Multi-Version Movies"). Beyond those: the community
shelf inventories of alternate cuts (the Filmogs list via ctlgs.org -
Alternate Cut, Censored/Uncensored, Director's and Producer's Cut,
Edited/Unedited, Extended Cut, International and Original Version,
Rated/Unrated, Recut, Restored, Theatrical, TV Version, Uncut, Workprint
Version), version catalogues (Letterboxd's alternate-version lists -
Redux, Final and Ultimate Cut, Workprint Prototype, Broadcast Version,
Anniversary Editions; StudioBinder's cuts guide - workprints, assembly and
editor's cuts, Extreme Editions; the film-lab glossaries of Kodak, NARA and
filmsite.org, whose editing stages all carry "cut"), Criterion's own
wording for director-approved restorations and collector editions, and this
library's own shelves (Colorized, Silent version, Original Mono Track, DC,
SE, IMAX, language versions, year-and-Restoration names).

Bare nouns carry a guard, the device bonus-category recognition uses for
its own risky short words (:mod:`medialib.lib.bonuscategories` anchors
"short" and blanks "Spotlight" out from under "spot"): a cut, an edition,
a version, an edit or a release settles only where a qualifier carries
it - "Director's Cut", "Final Cut", "Radio Edit" - because alone they
are title words too: "The Cut", "An Edition". An article qualifies
nothing.

The words themselves are recognised the way the bonus keywords are: in
any case and with or without their accents
(:func:`medialib.lib.languages.unaccented`).

Known gaps stay gaps on purpose: a score replacement named after its
composer settles on no word here, and neither does
anything else a rule cannot see - which is what the model path is for.
Extend the groups below when a real library shows a cut the list misses. A
word earns its place by naming a cut of the film, never by naming the file
it sits in; what a download says about its own file is
:mod:`medialib.lib.plexnames`' download-details vocabulary, a different
question answered a different way.

Episodes carry no edition tag in either server's naming - Plex supports
none for TV shows or episodes - so today's consumer is film naming alone.
The module lives here, neutral, for :mod:`medialib.lib.seriesnames` to
import should episode version labels ever be written. This is not
:mod:`medialib.lib.editionchapters`, which reads the ordered Matroska
editions a multi-cut FILE holds: chapters of one file, not names of films.
"""

from __future__ import annotations

import re

from medialib.lib import languages

__all__ = ["EDITION_WORDS", "settles_as_edition"]

# The nouns that name an edition only when something qualifies them: a
# cut, an edition, a version, an edit, a release. Bare, they are title
# words too - "The Cut", "An Edition" - so the guard below recognises
# them the way bonus-category recognition keeps its own risky short words
# ("short", "epk", and BONUS_EXCLUSIONS' blanked superstrings): carried by
# a qualifier they settle, alone they do not.
_QUALIFIED_NOUNS = (
    "cut", "cuts", "edition", "editions", "version", "versions", "edit",
    "release",
)

# Labels that stand for a cut on their own word. The matcher needs each
# inflected form written out: "cut" does not reach "recut" or "uncut"
# through its bounds, any more than "edit" reaches "unedited". The editing
# stages - assembly, rough, fine, editor's - all carry "cut" and settle on
# it; "european" joins international and regional among the cuts imposed
# by borders and censors.
_STANDING_LABELS = (
    "theatrical", "extended", "workprint", "international", "regional",
    "european", "broadcast", "redux", "ultimate", "definitive", "revised",
    "reissue", "recut", "uncut", "unrated", "censored", "uncensored",
    "edited", "unedited", "restored", "restoration", "remaster",
    "remastered", "reconstructed", "anniversary", "anniv",
)

# Presentation of the film itself rather than of its file: a colouring or a
# silence is a version audiences are told of; a resolution is not. Plex
# counts 2D against 3D as editions too, and a film re-scored or re-dubbed
# carries a cut of its own - "4K Restoration" is the pair working together:
# the download-details strip takes the "4K" off, and "Restoration" settles
# here.
_PRESENTATION = (
    "colorized", "colored", "colourized", "coloured", "silent", "imax",
    "2d", "3d", "black-and-white", "black and white", "mono", "stereo",
    "surround", "soundtrack", "widescreen", "wide screen", "score", "dubbed",
)

# Languages and language cuts, the ones a library keeps a film under: the
# six the subtitle phases fetch, and the common others.
_LANGUAGES = (
    "english", "german", "french", "spanish", "italian", "dutch",
    "russian", "japanese", "chinese", "mandarin", "cantonese", "korean",
    "hindi", "tamil", "portuguese", "swedish", "danish", "norwegian",
    "finnish", "polish", "turkish", "arabic",
)

# Abbreviations this library's own shelves use for the labels above: DC for
# a director's cut, SE for a special edition. Bounds keep them standalone
# tokens only.
_ABBREVIATIONS = ("dc", "se")

# Every word, in the order the groups give, each once.
EDITION_WORDS = tuple(dict.fromkeys(
    _QUALIFIED_NOUNS + _STANDING_LABELS + _PRESENTATION + _LANGUAGES
    + _ABBREVIATIONS))

# The standing words, folded the way bonus-category recognition folds its
# keywords (:mod:`medialib.lib.languages`: lower case, without accents),
# and matched only whole, alphanumerics on either side stopping them, so
# "se" reaches "SE" but not "scene". Sorted longest first so a
# phrase-shaped entry is never shadowed by a shorter one beside it.
_SETTLING_WORDS = tuple(dict.fromkeys(
    languages.unaccented(word) for word in
    _STANDING_LABELS + _PRESENTATION + _LANGUAGES + _ABBREVIATIONS))

_STANDING_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    + "|".join(re.escape(word) for word in
               sorted(_SETTLING_WORDS, key=len, reverse=True))
    + r")(?![a-z0-9])",
    re.IGNORECASE)

# How a qualified noun is recognised: the text tokenised, and the noun
# counted as settling only where a word stands before it that is not an
# article. Apostrophes stay inside their token, so "Director's" carries
# its own qualifier.
_TOKEN_SPLIT = re.compile(r"[^a-z0-9']+")
_ARTICLES = frozenset({"the", "a", "an"})


def settles_as_edition(text: str) -> bool:
    """Whether ``text`` - a file's or a folder's leftover words, however
    spaced, cased or accented - says which cut or version of a film it
    is.

    True where a standing word occurs in it whole, or where a qualified
    noun ("cut", "edition", "version", "edit", "release") occurs with a
    qualifier before it; False for punctuation, bare numbers, years, bare
    nouns and title words, proper names no word covers, and everything a
    download says about the file it sits in.
    """
    normalized = " ".join(languages.unaccented(text).split())
    if _STANDING_RE.search(normalized):
        return True
    tokens = [token for token in _TOKEN_SPLIT.split(normalized) if token]
    for index, token in enumerate(tokens):
        if token in _QUALIFIED_NOUNS and any(
                before not in _ARTICLES and len(before) > 1
                for before in tokens[:index]):
            return True
    return False