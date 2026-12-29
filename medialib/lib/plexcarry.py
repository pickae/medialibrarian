"""What of a Plex library's copy of a film is carried into the copy being
ingested, and what is not and why.

The comparison (:mod:`medialib.lib.plexcompare`) says what each file has that
the other lacks. This turns what the library's copy has into what the new copy
can take from it:

- its commentaries' NAMES, where the new copy's are only numbered and the two
  have as many commentaries in the same languages - a header edit, which needs
  the two in sync no more than a track name does;
- its CHAPTERS: named ones where the new copy's are numbered or missing,
  numbered ones where it has none - their times carried over the measured
  timing, so the two must be one cut. Where the soundtracks cannot measure
  it, their subtitles may (:mod:`medialib.lib.subtiming`);
- the audio the new copy LACKS: a soundtrack in a language the improved copy
  keeps, the commentaries (with their transcripts), an isolated score or an
  audio description in a language neither copy has a soundtrack in. Muxed
  across at the measured offset; a copy that runs at another speed is only
  bridged where the track is being encoded anyway - a lossless one, on its
  way to the target codec - or is speech, which another encode does not hurt:
  a commentary. Any other lossy one is left where it is.

- a better soundtrack in a language the new copy has, beside its own or in
  place of it (:mod:`medialib.lib.bettersound`), in step by that language's own
  pair of soundtracks.

From another cut of the film (:mod:`medialib.lib.acrosscuts`) only its chapters
and the audio the new copy lacks: what has a sound for every scene of the new
copy, so that it just has to be cut, and where that is asked for, what lacks some
scenes too, filled with the new copy's own sound (:mod:`medialib.lib.padding`).
Such a filled track ranks below any complete one: one the new copy has is replaced
by the library's complete one, and the library's is not taken to another cut.

Never the picture, and never the subtitles.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from medialib.lib import (
    acrosscuts,
    bettersound,
    chapterdb,
    commentarynames,
    languages,
    padding,
)
from medialib.lib.plexcompare import (
    Audio,
    Profile,
    Timing,
    _best_per_language,
    _other_kind,
    _sound,
    editions_differ,
)

__all__ = ["Carried", "Plan", "plan", "NOTHING", "filling", "worth_mapping"]


class Carried(NamedTuple):
    """One audio track of the library's copy, carried into the new one.

    ``kind`` is "soundtrack", "commentary" or "other"; ``encode`` that it is
    encoded on its way in, a lossless one to the run's lossless audio target
    and a lossy one to opus, ``stretch`` that it is put to the new copy's
    speed while it does.
    ``transcripts`` are the commentary's
    transcripts beside the library's copy, as ``(srt, two-letter language)``
    - an ``.ass`` with its speakers beside its ``.srt`` among them - none for
    a commentary whisper is to transcribe. ``timing`` is the track's own, where
    it was measured on another soundtrack than the plan's, and ``over`` the
    new copy's own track it takes the place of. ``filling`` is the new copy's
    soundtrack that is heard where another cut lacks a scene."""

    audio: Audio
    kind: str
    encode: bool
    stretch: bool
    transcripts: tuple = ()
    timing: Timing | None = None
    over: Audio | None = None
    filling: Audio | None = None


class Plan(NamedTuple):
    """What is taken from the library's copy at ``library``: the ``audio``
    tracks (:class:`Carried`), the ``names`` the new copy's numbered
    commentaries are given, as ``(their track id, name)``, and the ``chapters``
    in the new copy's time. ``carried`` and ``left`` are said in words: what
    is taken, and what the library's copy has that is not, with why. ``across``
    is how the library's copy goes into the new one where it is another cut."""

    library: str
    timing: Timing | None
    audio: tuple
    names: tuple
    chapters: chapterdb.ChapterSet | None
    carried: tuple
    left: tuple
    across: acrosscuts.Across | None = None

    @property
    def anything(self) -> bool:
        return bool(self.audio or self.names or self.chapters)


NOTHING = Plan("", None, (), (), None, (), ())

# What a soundtrack's language is judged by: the improved copy keeps it.
Keeps = Callable[[Audio], bool]
# The transcripts of a commentary of the library's copy, beside it.
Transcripts = Callable[[Audio], tuple]
# The timing of one soundtrack of the library's copy, given the two files'; None
# where the track was found not to follow the film.
InStep = Callable[[Audio, Timing], "Timing | None"]


def _language(audio: Audio) -> str:
    return languages.track_language(audio.language, audio.ietf) \
        or audio.language


def _said(audio: Audio) -> str:
    return '"%s"' % audio.name if audio.name else "(%s)" % audio.language


def plan(new: Profile, old: Profile, timing: Timing | None, untimed: str,
         keeps: Keeps, transcripts: Transcripts,
         old_chapters: chapterdb.Existing | None = None,
         keep_audio: bool = False, keep_tracks: bool = False,
         lossless_target: str = "opus",
         subtitle_timing: Callable[[], tuple] | None = None,
         same: bettersound.Recording = lambda _mine, _theirs: None,
         in_step: InStep = lambda _theirs, timing: timing,
         better_audio: str = "on",
         across: acrosscuts.Across | None = None,
         fill: bool = False, one_cut: bool = False) -> Plan:
    """What the new copy takes from ``old``. ``timing`` is the measured line
    between the two, None with ``untimed`` saying why there is none; ``keeps``
    says whether the improved copy keeps a soundtrack's language;
    ``transcripts`` finds a commentary's beside the library's copy; and
    ``old_chapters`` are its chapters as :func:`chapterdb.existing_chapters`
    reads them. ``lossless_target`` is the codec the carried lossless tracks
    are encoded to on the way. With ``keep_audio`` nothing is encoded: a
    lossless track goes across as it is, and one at another speed, which only
    encoding could bridge, is left. With ``keep_tracks`` an audio description
    is taken whatever the soundtracks. ``subtitle_timing`` measures the two
    by their subtitles, ``(Timing, "")`` or ``(None, why)``: asked only for
    the chapters, and only where ``timing`` is None. ``same`` says whether two
    soundtracks in one language are one recording, and ``in_step`` times one of
    them by its own language's pair. ``better_audio`` is the
    ``carryBetterAudio`` setting. ``across`` is how another cut goes into the
    new copy, None where the two are one cut or are not to be mapped, and
    ``fill`` whether what it lacks may be filled with the new copy's sound.
    ``one_cut`` says that the soundtracks show one cut even without a ``timing``."""
    edition = editions_differ(new, old, one_cut or timing is not None)
    if edition and across is None:
        return NOTHING._replace(library=old.path, left=(
            "nothing: a different edition (%s), kept beside it" % edition,))
    audio: list = []
    carried: list = []
    left: list = []

    def needs_sync(what: str) -> bool:
        if timing is None:
            left.append("%s: the two cannot be put in sync (%s)"
                        % (what, untimed))
            return False
        return True

    def take(track: Audio, kind: str, what: str, found=(),
             own: Timing | None = None, over: Audio | None = None) -> None:
        if across is not None:
            cut(track, kind, what, found, over)
            return
        if timing is None:
            needs_sync(what)
            return
        steady = (own or timing).steady(new.seconds)
        if not steady and (keep_audio or not (
                track.lossless or kind == "commentary")):
            left.append("%s: the existing file runs at another speed, and a "
                        "%s track cannot be put to the new one's without "
                        "encoding it again" % (
                            what, "lossless" if track.lossless else "lossy"))
            return
        encode = not keep_audio and (track.lossless or not steady)
        audio.append(Carried(track, kind, encode, not steady, found, own,
                             over))
        carried.append(what + (" (to %s%s)" % (
            lossless_target if track.lossless else "opus",
            "" if steady else ", put to the new file's speed")
            if encode else ""))

    def cut(track: Audio, kind: str, what: str, found,
            over: Audio | None) -> None:
        """A track of another cut, taken where it only has to be cut, or may be
        filled."""
        assert across is not None
        lacks = "%s: it has no sound for %s of the new file, scenes only this cut has" % (
            what, _clock(across.missing_seconds))
        filled_with = None
        if not across.covered:
            filled_with = filling(new)
            why = ("" if not fill else
                   "which is too much to fill"
                   if padding.covers(across, new.seconds) < padding.LEAST else
                   "and filling them may need encoding it again" if keep_audio else
                   "and there is no complete soundtrack to fill them with"
                   if filled_with is None else
                   "and it would take a filled track's place" if over else None)
            if why is not None:
                left.append(", ".join(filter(None, (lacks, why))))
                return
        if track.lossless and keep_audio:
            left.append("%s: a lossless track cannot be cut without encoding it "
                        "again" % what)
            return
        name = "%s (%s)" % (track.name, acrosscuts.cut_name(old.edition)) \
            if filled_with is None else padding.padded_name(track.name, old.edition)
        audio.append(Carried(track._replace(name=name.strip()), kind, track.lossless,
                             False, found, over=over, filling=filled_with))
        carried.append("%s, cut to the new file's scenes%s%s" % (
            what, "" if filled_with is None else
            ", with the film's own %s sound in %s it lacks" % (
                filled_with.language, _clock(across.missing_seconds)),
            " (to %s)" % lossless_target if track.lossless else ""))

    # Another cut's commentary need not be the one that is only numbered here.
    names = _names(new, old) if across is None else []
    for track_id, name in names:
        carried.append('commentary name: track %d "%s" -> "%s"' % (
            track_id, next(mine.name for mine in new.commentaries
                           if mine.track == track_id), name))

    theirs = _without_filled(old, across is not None)
    for track in _commentaries_to_carry(new, theirs, left):
        found = transcripts(track)
        take(track, "commentary", "the commentary %s%s" % (
            _said(track), ", with its transcripts" if found
            else ", whisper transcribing it"), found,
            over=_filled_of(track, new.commentaries, by_name=True))

    mine = {_language(track) for track in new.audio if not track.padded}
    filled = {_language(track) for track in new.audio if track.padded}
    for _tag, (_score, track) in sorted(_best_per_language(theirs.audio).items()):
        if _language(track) in mine or (track.padded and _language(track) in filled):
            continue
        what = "the %s soundtrack (%s)" % (track.language, _sound(track))
        if not keeps(track):
            left.append("%s: not a language the improved copy keeps" % what)
            continue
        take(track, "soundtrack", what, over=_filled_of(track, new.audio))
    if better_audio != "off" and across is None:
        # Out of sync there is nothing to do about them, and nothing to measure.
        for better in bettersound.decide(
                tuple(track for track in new.audio if not track.padded),
                tuple(track for track in theirs.audio
                      if keeps(track) and not track.padded),
                same if timing is not None else (lambda _mine, _theirs: None),
                keep_audio, better_audio == "on" and not keep_tracks):
            track = better.track
            what = "the %s soundtrack %s (%s)" % (
                track.language, bettersound.describe(track), better.why)
            own = in_step(track, timing) if timing is not None else None
            if timing is not None and own is None:
                left.append("%s: it does not follow the film's own from start "
                            "to end" % what)
            else:
                if better.over is not None:
                    what += " in place of its own" + (
                        ' "%s"' % better.over.name if better.over.name else "")
                take(track, "soundtrack", what, own=own, over=better.over)

    new_kinds = {_other_kind(track.name) or "audio description": track
                 for track in sorted(new.others, key=lambda track: not track.padded)}
    for track in theirs.others:
        kind = _other_kind(track.name) or "audio description"
        own_kind = new_kinds.get(kind)
        if own_kind is not None and (track.padded or not own_kind.padded):
            continue
        what = "the %s track %s" % (kind, _said(track))
        spoken = mine | {_language(item.audio) for item in audio
                         if item.kind == "soundtrack"}
        if (kind == "audio description" and not keep_tracks
                and _language(track) in spoken):
            left.append("%s: the improved copy keeps no audio description "
                        "beside a soundtrack in its language" % what)
            continue
        if not keeps(track):
            left.append("%s: not a language the improved copy keeps" % what)
            continue
        take(track, "other", what, over=own_kind)

    chapters = None
    wanted = _chapters_wanted(new, old_chapters)
    if wanted and new.editions > 1:
        left.append("%s: the new file holds several cuts, each with chapters "
                    "of its own" % wanted)
    elif wanted and old_chapters is not None and across is not None:
        chapters = acrosscuts.chapters(old_chapters, across.passages, new.seconds)
        carried.append("%s, to the new file's scenes" % wanted)
    elif wanted and old_chapters is not None:
        chapter_timing, by_subtitles, why = timing, False, untimed
        if chapter_timing is None and subtitle_timing is not None:
            chapter_timing, also = subtitle_timing()
            by_subtitles = chapter_timing is not None
            why = "%s; %s" % (untimed, also) if also else untimed
        if chapter_timing is None:
            left.append("%s: the two cannot be put in sync (%s)"
                        % (wanted, why))
        else:
            chapters = _chapters_in_new_time(old_chapters, chapter_timing,
                                             new.seconds)
            carried.append("%s, to the new file's time%s" % (
                wanted, " (timed by their subtitles)" if by_subtitles else ""))

    return Plan(old.path, timing, tuple(audio), tuple(names), chapters,
                tuple(carried), tuple(left), across)


def worth_mapping(new: Profile, old: Profile) -> bool:
    """Whether another cut has anything the new copy might take, before the two are
    read whole to be mapped: the new copy's commentaries may not be known yet."""
    mine = {_language(track) for track in new.audio if not track.padded}
    old = _without_filled(old, True)
    return bool(old.commentaries or old.others
                or (old.chapters and old.named_chapters and not new.named_chapters)
                or (old.chapters and not new.chapters)
                or any(_language(track) not in mine for track in old.audio))


def _without_filled(old: Profile, other_cut: bool) -> Profile:
    """The library's copy without its filled tracks: all of them where it is another
    cut, and otherwise those with a complete one beside them."""
    def kept(tracks: tuple, same) -> tuple:
        whole = {same(track) for track in tracks if not track.padded}
        return tuple(track for track in tracks if not track.padded
                     or not (other_cut or same(track) in whole))

    return old._replace(
        audio=kept(old.audio, _language), others=kept(old.others, _other_kind_of),
        commentaries=kept(old.commentaries, _plain))


def _other_kind_of(track: Audio) -> str:
    return _other_kind(track.name)


def _plain(track: Audio) -> str:
    return acrosscuts.plain_name(track.name).casefold().strip()


def _filled_of(track: Audio, own: tuple, by_name: bool = False) -> Audio | None:
    """The new copy's filled track that the library's complete ``track`` replaces:
    the one in its language, or ``by_name`` the one called the same."""
    same = _plain if by_name else _language
    if track.padded:
        return None
    return next((mine for mine in own if mine.padded and same(mine) == same(track)),
                None)


def filling(new: Profile) -> Audio | None:
    """The new copy's sound to fill a track of another cut with: its default one."""
    whole = [track for track in new.audio if not track.padded]
    return next((track for track in whole if track.default),
                whole[0] if whole else None)


def _clock(seconds: float) -> str:
    whole = round(seconds)
    return "%d:%02d:%02d" % (whole // 3600, whole % 3600 // 60, whole % 60)


def _numbered(track: Audio) -> bool:
    return commentarynames.generic_number(track.name) is not None


def _names(new: Profile, old: Profile) -> list:
    """The names the new copy's numbered commentaries take from the
    library's: one for one, in order, where every one of the new copy's is
    only numbered, every one of the library's named, and the two have as
    many in the same languages."""
    if not new.commentaries or len(new.commentaries) != len(old.commentaries):
        return []
    pairs = list(zip(new.commentaries, old.commentaries, strict=True))
    if not all(_numbered(mine) and not _numbered(theirs)
               and _language(mine) == _language(theirs)
               for mine, theirs in pairs):
        return []
    return [(mine.track, theirs.name) for mine, theirs in pairs]


def _commentaries_to_carry(new: Profile, old: Profile, left: list) -> list:
    """The library's commentaries the new copy lacks: every one of them where
    it has none, and where it has some, the ones whose names none of its own
    have - which needs its own to be named rather than numbered."""
    if not new.commentaries:
        return list(old.commentaries)
    whole = [track for track in new.commentaries if not track.padded]
    if len(old.commentaries) <= len(whole):
        return []
    if any(_numbered(track) for track in new.commentaries):
        left.append("%d commentaries against the new file's %d, which are only "
                    "numbered: which of them it lacks cannot be told"
                    % (len(old.commentaries), len(new.commentaries)))
        return []
    have = {_plain(track) for track in whole}
    filled = {_plain(track) for track in new.commentaries if track.padded}
    return [track for track in old.commentaries if _plain(track) not in have
            and not (track.padded and _plain(track) in filled)]


def _chapters_wanted(new: Profile,
                     old_chapters: chapterdb.Existing | None) -> str:
    """The library's chapters the new copy takes, in words, or "": named ones
    over numbered or none, numbered ones over none."""
    if old_chapters is None:
        return ""
    count = len(old_chapters.names)
    if old_chapters.kind == "named" and not (new.chapters and new.named_chapters):
        return "the %d named chapters" % count
    if old_chapters.kind == "numbered" and not new.chapters:
        return "the %d numbered chapters" % count
    return ""


def _chapters_in_new_time(existing: chapterdb.Existing, timing: Timing,
                          seconds: float) -> chapterdb.ChapterSet:
    """The library's chapters with their starts carried over ``timing``: the
    first one starting the film whatever is in front of it now, and any the
    new copy ends before dropped."""
    chapters: list[tuple[float, str]] = []
    for start, name in zip(existing.starts, existing.names, strict=True):
        moved = 0.0 if not chapters else round(timing.to_new(start), 3)
        if seconds and moved >= seconds:
            break
        if chapters and moved <= chapters[-1][0]:
            continue
        chapters.append((max(0.0, moved), name))
    return chapterdb.ChapterSet("", "", "the library's copy", "", 0, seconds,
                                tuple(chapters))
