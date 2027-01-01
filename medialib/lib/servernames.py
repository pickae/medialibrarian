"""How a library named for one media server has to be renamed so that another
reads it.

Only what the other server would misread is renamed. Jellyfin 12 reads the names
Plex reads, but for a film kept in several versions: it takes them for one film
only where the name of each goes on from the folder's with a separator, and any
one that does not makes a film of every file in the folder. Plex reads an id only
in curly brackets, which Jellyfin reads as well, so nothing is ever written in
square ones here.

Everything here is worked out from names alone: a folder's name and the names in
it go in, and what to rename comes out.
"""

from __future__ import annotations

import collections
import re
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from medialib.lib import plexnames, seriesnames
from medialib.lib.enums import shell_lower

__all__ = ["Layout", "Renames", "JELLYFIN", "PLEX", "reads_as_one", "to_jellyfin",
           "to_plex"]

# How long the name of an edition may be on Plex.
# https://support.plex.tv/articles/multiple-editions/
PLEX_EDITION_MAX = 32

# The folders of extras Jellyfin reads and Plex does not, in lower case, and the
# one of Plex's that says as little.
_JELLYFIN_EXTRAS = frozenset({"extras", "extra", "clips"})
_PLEX_EXTRAS = "Other"

# A version told apart by its size, which no server takes for an edition.
_RESOLUTION = re.compile(r"^(?:[0-9]{3,4}[pi]|[248]k|sd|hd|uhd)$", re.I)


class Renames(NamedTuple):
    """What is to be renamed in one film's folder: its files, as (from, to), and
    the ``folder`` itself where that is not the name it has. ``why`` says why
    nothing is, where something would have to be, and ``notes`` what stays as it
    is and may not be read as meant."""

    folder: str
    files: Sequence = ()
    why: str = ""
    notes: Sequence = ()


class Layout(NamedTuple):
    """What one server needs of the names in a library."""

    # A film's folder and the names in it; whether to write version labels as
    # editions, where the server has those; and whether the names are to be read
    # by the other server as well.
    film: Callable[[str, Sequence[str], bool, bool], Renames]
    # A show's folder, as the server reads it.
    show: Callable[[str], str]
    # What is wrong with an episode's name that no rename puts right, "" for
    # nothing.
    episode: Callable[[str], str]
    # A folder in a film's, a show's or a season's, as the server reads it.
    inner: Callable[[str], str]
    # It has editions, which a version label can be written as.
    editions: bool = False


class _Version(NamedTuple):
    edition: str
    part: str
    kept: bool                  # the original an improved film was made from


def reads_as_one(folder: str, stems: Iterable[str]) -> bool:
    """Whether Jellyfin takes the videos of a folder for versions of one film.

    It leaves out words a release says about itself first, which is not done
    here: at worst, a file it could have read is renamed.
    """
    for stem in stems:
        if not stem.lower().startswith(folder.lower()):
            return False
        rest = stem[len(folder):].strip()
        if rest and rest[0] not in "-_." and not re.match(r"\[[^\]]*\]", rest):
            return False
    return True


def _versions(base: str, videos: Sequence[str]) -> dict[str, _Version] | None:
    """What each video is of the film ``base``, or None where one is of another."""
    found = {}
    for name in videos:
        kept = plexnames.kept_copy_stem(name)
        stem = kept or plexnames.video_stem(name)
        if not (stem == base or stem.startswith(base + " ")):
            return None
        edition, part = plexnames.read_stem(base, stem)
        found[name] = _Version(edition, part, bool(kept))
    return found


def _several(versions: dict[str, _Version]) -> bool:
    return len({(one.edition, one.kept) for one in versions.values()}) > 1


def _taken_along(names: Sequence[str], stems: dict[str, str]) -> tuple[list, str]:
    """The renames that give each video in ``stems`` its new stem and its
    sidecars the same, and why they cannot be made, or ""."""
    owner: dict[str, str] = {}
    for video in filter(plexnames.is_video_name, names):
        for name in (video, *plexnames.sidecar_names(names, video)):
            # Two videos may both begin a sidecar's name: the longer is its own.
            if len(plexnames.video_stem(video)) > len(
                    plexnames.video_stem(owner.get(name, ""))) or name == video:
                owner[name] = video
    result, becomes = [], []
    for name in names:
        video = owner.get(name, "")
        target = name
        if video in stems:
            tail = name[len(plexnames.video_stem(video)):]
            target = stems[video] + tail
            if not plexnames.fits_name(target):
                target = plexnames.crop_commentary(stems[video], tail)
                if not target:
                    return [], 'the name of "%s" would be too long' % name
        becomes.append(target)
        if target != name:
            result.append((name, target))
    twice = [name for name, count in collections.Counter(
        map(str.casefold, becomes)).items() if count > 1]
    if result and twice:
        return [], 'several files would be named "%s"' % next(
            name for name in becomes if name.casefold() == twice[0])
    return result, ""


def to_jellyfin(folder: str, names: Sequence[str],
                _editions: bool = False, both: bool = False) -> Renames:
    """The renames after which Jellyfin takes the versions in a film's folder
    for versions of one film: none where it does already, or where there is
    only one. With ``both`` an edition keeps Plex's tag, which Plex reads after a
    dash as well, and which Jellyfin shows as it is written."""
    videos = [name for name in names if plexnames.is_video_name(name)]
    base, tag = plexnames.untagged_base(folder)
    if not tag:
        ids = plexnames.ids_in(names)
        tag = ids.pop() if len(ids) == 1 else ""
    if len(videos) < 2 or reads_as_one(folder, map(plexnames.video_stem, videos)):
        return Renames(folder)
    versions = _versions(base, videos)
    if versions is None:
        return Renames(folder, why="not every video in it is named for the folder")
    if not _several(versions):
        return Renames(folder)
    head = plexnames.folder_name(base, tag)

    def written(name: str, one: _Version) -> str:
        tag = plexnames.EDITION_RE.search(name) if both else None
        words = "".join(" - " + word for word in (
            tag.group(0) if tag else one.edition, one.part) if word)
        kept = plexnames.OLD_LABEL if one.kept else ""
        if words:
            return head + words + kept
        # Neither an edition nor a part reads off the name, and what the
        # name said besides is no cut of the film either (" - 1080p"): it
        # stays as it was written rather than dropping the file onto a
        # sibling's name. The kept copy's own stem is what reads, as in
        # _versions above, so its "- old" is not said twice.
        stem = plexnames.kept_copy_stem(name) or plexnames.video_stem(name)
        rest = " ".join(plexnames.ID_TAG_RE.sub(
            " ", stem[len(base):]).split()) if stem.startswith(base) else ""
        if not rest:
            return head + kept
        if rest[:1] in "-–—":
            return head + " " + rest + kept
        return head + " - " + rest + kept

    files, why = _taken_along(names, {
        name: written(name, one) for name, one in versions.items()})
    return Renames(folder, why=why) if why else Renames(head, files)


def _curly(name: str) -> str:
    return plexnames.ID_TAG_RE.sub(
        lambda match: plexnames.canonical_id(match.group(0)), name)


def _is_edition(label: str) -> bool:
    """Whether a version label says which cut of the film it is, rather than
    how it was encoded."""
    return bool(label) and label != plexnames.CONVERTED_EDITION \
        and not _RESOLUTION.match(label)


def to_plex(folder: str, names: Sequence[str], editions: bool = False,
            both: bool = False) -> Renames:
    """The renames after which Plex reads the id of a film's folder and files,
    and with ``editions`` its versions as editions, where it has several. With
    ``both`` these keep the dashes that Jellyfin tells them by."""
    stems = {name: _curly(plexnames.video_stem(name)) for name in names
             if plexnames.is_video_name(name)}
    notes = []
    base, _tag = plexnames.untagged_base(folder)
    versions = _versions(base, list(stems)) if editions else None
    if editions and versions is None:
        notes.append("its version labels stay as they are: not every video in it "
                     "is named for the folder")
    for name, one in (versions or {}).items():
        if one.kept or not _several(versions or {}) or not _is_edition(one.edition) \
                or plexnames.EDITION_RE.search(name):
            continue
        if len(one.edition) > PLEX_EDITION_MAX:
            notes.append('"%s" stays a version label: an edition has at most %d '
                         "characters" % (one.edition, PLEX_EDITION_MAX))
            continue
        tag = "".join(plexnames.ID_TAG_RE.findall(stems[name])[:1])
        stems[name] = (" - " if both else " ").join(filter(None, (
            " ".join(filter(None, (base, tag))), "{edition-%s}" % one.edition, one.part)))
    files, why = _taken_along(names, stems)
    return Renames(folder, why=why) if why \
        else Renames(_curly(folder), files, notes=notes)


def _split_and_converted(name: str) -> str:
    read = seriesnames.read_episode_name(name)
    if read is None or not (read.part and read.version):
        return ""
    return "the parts of a converted copy are read as versions of their own"


def _same(name: str) -> str:
    return name


JELLYFIN = Layout(to_jellyfin, _same, _split_and_converted, _same)
PLEX = Layout(to_plex, _curly, lambda _name: "",
              lambda name: _PLEX_EXTRAS if shell_lower(name) in _JELLYFIN_EXTRAS
              else name, editions=True)
