"""ingest-movies's Matroska pass and tags: every video that is not Matroska yet
remuxed into it once the layout is done, and each film's title and track
flags refreshed from its track layout in one mkvpropedit call - the default,
commentary, forced, hearing-impaired and original flags. With the subtitle
roles measured, a subtitle whose forced or SDH flag the file has wrong is put
right in that same call; -O roles does only that.

A film's main movie that is not Matroska is left to its improved-copy remux,
which writes it into Matroska as part of the one copy it makes, and its tags
are refreshed once that is done. The rules the flags are read from - which
track is the original version, what role a subtitle was measured to have -
are :mod:`medialib.cli.ingest_movies`' and
:mod:`medialib.cli.ingest_movies_tracks`'.
"""

import json
import os
import shutil

from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import (
    enums,
    filmrecord,
    languages,
    plexnames,
    ramscratch,
    runlog,
    safety,
    toolcapture,
)
from medialib.lib.runlog import log


def mkv_mux(root: str, leave=()) -> None:
    """``mkvMux``: every non-Matroska video remuxed into one.

    What makes a video non-Matroska is its first bytes, not its extension, so a
    file already named ".mkv" is read too: an MP4 shipped under that name would
    otherwise skip this pass and fail every mkvtoolnix call after it.

    ``leave`` are the videos the improve remux is going to write into Matroska
    anyway, as part of the one copy it makes: muxing them here as well would
    write each of them out twice.
    """
    left = {os.path.normpath(path) for path in leave}
    for path in rules._files_below(root, matches=_could_need_mux):
        # A kept original is the film as it arrived, whatever it arrived as.
        if os.path.normpath(path) in left or plexnames.is_kept_copy(path):
            continue
        matroska = rules._is_matroska(path)
        if matroska:
            continue
        relative = os.path.relpath(path, root)
        if matroska is None:
            log("WARNING: could not be read at all, left as it is: ./"
                + relative)
            continue
        log("Muxing into Matroska: ./" + relative)

        # A remux writes the whole film out again, and a 4K release is tens of
        # gigabytes, which is more than a tmpfs can be asked for.
        size = rules._size_of(path)
        scratch, on_disk, status = ramscratch.ram_scratch_dir_for(
            str(size) if size else "", "mkvMux", os.path.dirname(path))
        if status != 0:
            log("WARNING: no scratch directory could be made, left as it is: "
                "./" + relative)
            continue
        ramscratch.add_exit_cleanup([scratch])
        if on_disk:
            log("  Too large for the RAM scratch, working on disk instead")

        try:
            target = os.path.join(scratch, "muxed.mkv")
            # The source keeps its own name until a Matroska actually exists,
            # so that a failed mux leaves no MP4 called ".mkv" behind, and is
            # removed only once the Matroska is in place under the new one.
            status = rules._run(["mkvmerge", "-q", "-o", target, path])
            if toolcapture.warnings_at_most(status) \
                    and rules._is_matroska(target) is True:
                as_mkv = os.path.splitext(path)[0] + ".mkv"
                if as_mkv != path and os.path.lexists(as_mkv):
                    log("WARNING: %s is already there, left as it is: ./%s"
                        % (os.path.basename(as_mkv), relative))
                    continue
                failure = safety.replace_file(target, as_mkv)
                filmrecord.forget(as_mkv)
                if failure:
                    log("WARNING: the remux could not be put in place (%s), "
                        "left as it is: ./%s" % (failure, relative))
                elif as_mkv != path:
                    safety.remove_quietly(path)
            else:
                log("WARNING: could not remux into Matroska, left as it is: "
                    "./" + relative)
        finally:
            ramscratch.release_exit_cleanup([scratch])


def _could_need_mux(name: str) -> bool:
    """The cheap half of the test, on the name alone, so that only the handful
    of files that could be video are opened."""
    extension = enums.lower_extension_of(name)
    return extension in enums.SOURCE_VIDEO_EXTENSIONS or extension == "mkv"


def update_tags(root: str, roles: bool = True, original_of=None,
                remux_ahead: bool = False) -> None:
    """``updateTags``: the mkv title and every track's flags, refreshed from the
    track layout in ONE mkvpropedit call per file.

    Each mkvpropedit call rewrites the file header, so batching turns dozens of
    rewrites into one. With ``roles`` the subtitles are measured as well, and
    the forced and SDH flags of each the file says wrong are put right in the
    same call (:func:`rules._measured_role_edits`). ``original_of`` answers a
    film's original language for its path, "" when unknown, and the original flags
    are put right from it too; without it they are left alone.

    ``remux_ahead`` is a run whose improve remux is still to come: a film that
    is not Matroska yet is then one it will write into Matroska, and tag
    there (:func:`refresh_tags`), rather than one to warn about.
    """
    for movie in rules._files_below(root, matches=lambda name:
                                    name.endswith("mkv")):
        directory = os.path.dirname(movie)
        # A kept original is finished; retitling it would hand it the living
        # film's title, " (old)" and all.
        if rules.is_bonus_folder(directory) or plexnames.is_kept_copy(movie):
            continue

        # Said plainly, because mkvpropedit's own answer for one of these is
        # "not a Matroska file or it could not be found".
        if not rules._is_matroska(movie):
            if remux_ahead:
                runlog.detail("Not Matroska yet, tagged once the improve "
                              "remux has written it: ./"
                              + os.path.relpath(movie, root))
            else:
                log("WARNING: not a Matroska file despite its name, tags "
                    "left alone: ./" + os.path.relpath(movie, root))
            continue

        log("Tagging tracks: ./" + os.path.relpath(movie, root))
        refresh_tags(movie, roles, original_of)


def retitle(root: str) -> None:
    """Every film whose title is not its file name given it, in place: what
    the renames made since :func:`update_tags` leave behind. Only the header
    is written, and a film whose title is right is not written to at all."""
    for movie in rules._files_below(root, matches=lambda name:
                                    name.endswith("mkv")):
        _retitle_film(movie, "./" + os.path.relpath(movie, root))


def retitle_renamed(skips: safety.SkipLog) -> None:
    """:func:`retitle` for the films ``skips`` says were renamed and no
    others: a library is not read through for the few a run names."""
    movies = [path for path in skips.now_at()
              if path.endswith(".mkv") and os.path.isfile(path)]
    if not movies:
        return
    if not all(map(shutil.which, ("mkvmerge", "mkvpropedit"))):
        log("WARNING: mkvtoolnix is not installed, the titles inside the "
            "renamed files are left as they are")
        return
    for movie in movies:
        _retitle_film(movie, movie)


def _retitle_film(movie: str, shown: str) -> None:
    if rules.is_bonus_folder(os.path.dirname(movie)) \
            or plexnames.is_kept_copy(movie) \
            or not rules._is_matroska(movie):
        return
    # None is a file mkvmerge could not read, not one without a title.
    if _title_of(movie) in (None, _title_for(movie)):
        return
    log("Setting the title to the new name: " + shown)
    try:
        original = os.stat(movie).st_mtime
    except OSError:
        original = None
    _set_title(movie)
    if original is not None:
        try:
            os.utime(movie, (original, original))
        except OSError:
            pass


def _title_for(movie: str) -> str:
    """The title a film is given: its file name without the extension."""
    return os.path.splitext(os.path.basename(movie))[0]


def _title_of(movie: str) -> str | None:
    """The title the file carries, "" for none, None when it cannot be read."""
    try:
        done = filmrecord.output(["mkvmerge", "-J", movie], movie)
        document = json.loads(done.stdout.decode("utf-8", "surrogateescape"))
        return document["container"]["properties"].get("title", "")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _set_title(movie: str) -> None:
    """The film's title and its video track's name, both its file name."""
    title = _title_for(movie)
    if rules._run(["mkvpropedit", movie, "--edit", "info", "--set",
                   "title=" + title, "--edit", "track:v1", "--set",
                   "name=" + title]) >= 2:
        log("WARNING: mkvpropedit could not set title/video-track name: "
            + movie)
    filmrecord.forget(movie)


def refresh_tags(movie: str, roles: bool = True, original_of=None) -> None:
    """:func:`update_tags` for ONE Matroska film: its title, its video track's
    name and its tracks' flags, in place. A film that was not yet Matroska when
    the tags were refreshed is given this once the improve remux has written
    it into Matroska."""
    # Remembered so that adjusting the tags does not count as editing the
    # file.
    try:
        original = os.stat(movie).st_mtime
    except OSError:
        original = None

    # Done before reading the track info, so the names read back reflect the
    # freshly written video-track name.
    _set_title(movie)

    tracks = rules._identify(movie)
    edits = rules._measured_role_edits(movie, tracks) if roles else {}
    arguments = _tag_arguments(
        tracks, edits, original_of(movie) if original_of else "")
    if arguments:
        failure = rules._run_capture(["mkvpropedit", movie] + arguments)
        if failure:
            log("WARNING: mkvpropedit could not apply all track flags: %s "
                ":: %s" % (movie, failure.replace("\n", " | ")))

    filmrecord.forget(movie)
    if original is not None:
        try:
            os.utime(movie, (original, original))
        except OSError:
            pass


def update_roles(root: str) -> int:
    """The subtitle and audio roles of every film under ``root``, measured
    and the flags of each the file says wrong put right - forced and SDH, a
    commentary and an audio description - and nothing else of what
    :func:`update_tags` does: no title, no track name, no other flag. One
    mkvpropedit call per film that needs one. Answers how many films were
    changed."""
    changed = 0
    for movie in rules._files_below(root, matches=lambda name:
                                    name.endswith("mkv")):
        if rules.is_bonus_folder(os.path.dirname(movie)) \
                or plexnames.is_kept_copy(movie):
            continue
        if not rules._is_matroska(movie):
            log("WARNING: not a Matroska file despite its name, roles left "
                "alone: ./" + os.path.relpath(movie, root))
            continue
        tracks = rules._identify(movie)
        if not any(track.is_subtitle or track.is_audio for track in tracks):
            continue
        log("Measuring track roles: ./" + os.path.relpath(movie, root))
        edits = rules._measured_role_edits(movie, tracks)
        arguments: list = []
        for position, track in enumerate(tracks, start=1):
            if track.id in edits:
                arguments += (["--edit", "track:%d" % position]
                              + rules.role_edit_arguments(track,
                                                          *edits[track.id]))
        if not arguments:
            continue
        try:
            original = os.stat(movie).st_mtime
        except OSError:
            original = None
        failure = rules._run_capture(["mkvpropedit", movie] + arguments)
        filmrecord.forget(movie)
        if failure:
            log("WARNING: mkvpropedit could not apply the role flags: "
                "%s :: %s" % (movie, failure.replace("\n", " | ")))
            continue
        changed += 1
        if original is not None:
            try:
                os.utime(movie, (original, original))
            except OSError:
                pass
    return changed


def _tag_arguments(tracks: list, role_edits=None, original: str = "") -> list:
    """One ``--edit`` scope per track, bundling every ``--set`` for it together.

    ``role_edits`` is :func:`rules._measured_role_edits`' answer: a subtitle
    in it is given the flags of the role it was measured to have, and one
    measured not to be forced is not flagged forced again for its name; an
    audio track the flags of the role a model read it as, and one that is
    not the film's own mix is never its default.

    ``original`` is the film's original language as TMDb says it, "" when
    unknown. When the file has a soundtrack in it, every audio and subtitle
    track has its original flag set or cleared by
    :func:`trackmodel.is_original_version`, as the remux sets it; otherwise
    the flag is left as the file has it.

    Always the same numeric selector: addressing a track as ``track:$i`` here and
    as ``track:v1`` there makes mkvpropedit warn that the two resolve to the same
    track and exit non-zero, so every movie logged a spurious failure even though
    the tags were written.
    """
    # The default audio track is the first soundtrack - the first audio track
    # that is not a commentary, an audio description, a score or other bonus
    # audio - falling back to the first audio track when there is none.
    def role(track) -> str:
        edit = (role_edits or {}).get(track.id)
        return edit[1] if edit else track.audio_role

    first_video = first_audio = default_audio = None
    for position, track in enumerate(tracks, start=1):
        if first_video is None and track.is_video:
            first_video = position
        if first_audio is None and track.is_audio:
            first_audio = position
        if (default_audio is None and track.is_audio
                and role(track) == "main"):
            default_audio = position
    if default_audio is None:
        default_audio = first_audio
    if not trackmodel.original_on_disc(tracks, original):
        original = ""

    arguments = []
    for position, track in enumerate(tracks, start=1):
        sets = ["--set", "flag-default=%d"
                % (1 if position in (first_video, default_audio) else 0)]

        folded = enums.shell_lower(track.name)
        edit = (role_edits or {}).get(track.id)
        # A video track is often named after the film, and a film's title may
        # hold any of the words.
        if (not track.is_video
                and languages.is_commentary_name(track.name)):
            sets += ["--set", "flag-commentary=1"]
        if languages.is_forced_name(track.name) and not (
                edit and edit[0] == "forced"):
            sets += ["--set", "flag-forced=1"]
        if languages.is_sdh_name(track.name):
            sets += ["--set", "flag-hearing-impaired=1"]
        if edit:
            sets += rules.role_edit_arguments(track, *edit)

        # One language tag, the highest-priority one the name names:
        # mkvpropedit would keep the last of several.
        spoken = next((row for row in languages.recognised()
                       if any(keyword in folded for keyword in row.keywords)),
                      None)
        if spoken is not None:
            sets += ["--set", "language=" + spoken.code3]

        # A commentary track whose name names no language is defaulted to
        # English, which most commentaries are - but ONLY when the file says
        # nothing itself. Overwriting a real tag here both mislabels the track
        # and destroys the only cheap hint the transcription has about which
        # language to work in.
        if (spoken is None and not languages.is_real_language_tag(track.language)
                and track.is_commentary):
            sets += ["--set", "language=eng"]

        # Music with no words in it has no language to be in.
        if track.is_audio and role(track) in ("score", "effects"):
            sets += ["--set", "language=zxx"]

        # Judged on the language tag just set and the role just measured, so
        # the flag says what the track is once this call is done.
        if original and (track.is_audio or track.is_subtitle):
            sets += ["--set", "flag-original=%d" % trackmodel.is_original_version(
                track, original,
                language=spoken.code3 if spoken is not None else "",
                role=edit[1] if edit else "")]

        arguments += ["--edit", "track:%d" % position] + sets
    return arguments
