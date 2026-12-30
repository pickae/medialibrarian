"""ingest-movies's layout: the junk a release ships with taken out, each loose
film given a folder of its own, the folder and movie names cleaned, a mangled
movie name conformed to its folder's, and the bonus material sorted into the
folders Plex reads - what a full ingest does first, -O layout does on its own,
and every later phase leans on.

The name cleaning itself is here too (:func:`rename`): what a folder or file
name cleans to, which the commentary naming asks of a track's name as well.
The rules the layout is carried out by - what is junk or a sample, which
folder is bonus material, which category an extra belongs in - stay in
:mod:`medialib.cli.ingest_movies`, with the file walks every phase shares.
"""

import fnmatch
import os
import re
import shutil

from medialib.cli import ingest_movies as rules
from medialib.lib import (
    aibonuscategory,
    bonuscategories,
    cleannamesindividually,
    dvdcompare,
    enums,
    languages,
    llmroster,
    mediafacts,
    phaselog,
    plexnames,
    releaseyear,
    runlog,
    safety,
    seriesnames,
    standin,
    treewalk,
)
from medialib.lib.runlog import log

_YEAR = re.compile(r"[1-2][0-9][0-9][0-9]")
_SETTLED = re.compile(r" \([12][0-9]{3}\)$")


def rename(name: str, fragments_file: str = "") -> str:
    """``rename``: the naming rules, for folders, movies and commentary tracks.

    The generic first pass is the shared cleaner; everything after it is this
    script's own - dots and underscores to spaces, an empty bracket pair dropped,
    whitespace collapsed, and a trailing year put in parentheses with any dash
    before it dropped - only one a film can have: "The Movie 2099" keeps its
    number as part of the title.
    """
    # Separate any directory part so the cleaner only sees the actual name, then
    # recombine, so the movie-specific rules below act on a full path.
    directory, _slash, base = name.rpartition("/")
    directory = directory + "/" if _slash else ""
    # The Plex tags are held back from every rule below: they are a convention
    # rather than a release's noise, and cleaning one changes what it means.
    base, tags = plexnames.split_tags(base)
    # Tagged already, so its title is the catalogue's own: "Harbour's End...
    # (1975) {imdb-tt0000002}" has nothing to clean, only its spelling to lose.
    if _SETTLED.search(base) and plexnames.ID_TAG_RE.search(tags):
        return directory + base + " " + tags

    prefix, cleaned = cleannamesindividually.clean_names_individually(
        base, fragments_file or None)
    name = directory + (prefix + " " + cleaned if prefix else cleaned)

    if name[:2] == "./":
        name = "./" + name[2:].replace(".", " ")
    else:
        name = name.replace(".", " ")
    name = name.replace("_", " ")

    # Drop an empty trailing bracket pair, in either spelling: a film whose year
    # was removed by an earlier pass is otherwise left with a bare "()" hanging
    # off it. Each spelling is compared against a slice of its OWN length, since
    # one shared four-character slice can never equal the shorter of the two.
    # The removal leaves the separating space for the trim below.
    if name[-4:] == " ( )":
        name = name[:-3]
    elif name[-3:] == " ()":
        name = name[:-2]

    # Collapse whitespace runs and trim, which is what word-splitting on the
    # default IFS does.
    name = " ".join(name.split())

    trailing = name[-4:]
    if _YEAR.search(trailing) and releaseyear.plausible(trailing):
        # A dash that only separated the year from the title ("Title-2004")
        # gives way to the space the parentheses are set off by.
        head = re.sub(r"\s*-\s*$", " ", name[:-4])
        name = head + "(" + trailing + ")"
    return name + " " + tags if tags else name


def cleanup(root: str) -> None:
    """The junk a release ships with, and the folders left empty by removing
    it."""
    junk = tuple(enums.shell_lower(part) for part in os.environ.get(
        "movieJunkExtensions", " ".join(rules.JUNK_EXTENSIONS)).split())
    for parent, dirs, names in os.walk(root):
        rules._prune_held_out(parent, dirs)
        for name in names:
            path = os.path.join(parent, name)
            extension = enums.lower_extension_of(name) if "." in name else ""
            if extension in junk or name in rules.SAMPLE_NAMES:
                safety.remove_quietly(path)
                continue
            # The sample clips are not always NAMED sample: a video this small
            # holds seconds of it, so it is one of those rather than a movie,
            # whatever it is called. Among the extras it is one of them: a
            # deleted scene runs for seconds.
            if plexnames.is_video_name(name) \
                    and not _is_among_extras(root, parent) \
                    and not seriesnames.INLINE_EXTRA.search(os.path.splitext(name)[0]) \
                    and rules._size_of(path) < rules.MIN_MOVIE_BYTES:
                safety.remove_quietly(path)

    for parent, dirs, _names in os.walk(root):
        rules._prune_held_out(parent, dirs)
        if rules.UNWANTED_FOLDER in dirs:
            dirs.remove(rules.UNWANTED_FOLDER)
            shutil.rmtree(os.path.join(parent, rules.UNWANTED_FOLDER),
                          ignore_errors=True)
            phaselog.worked()

    _remove_empty_below(root)


def _is_among_extras(root: str, folder: str) -> bool:
    """Whether ``folder``, somewhere under ``root``, is an extras folder or
    inside one."""
    return any(plexnames.is_bonus_folder_name(part)
               or enums.shell_lower(part).endswith(
                   ("extras", "bonus", "specials", "featurettes", "clips"))
               for part in os.path.relpath(folder, root).split(os.sep))


def _remove_empty_below(root: str) -> None:
    """``find -mindepth 1 -type d -empty -delete``: never the folder we were
    pointed at, only empties inside it - nor one the run holds out, such as
    a disc folder's empty AUDIO_TS."""
    for parent, dirs, _names in os.walk(root, topdown=False):
        for name in dirs:
            path = os.path.join(parent, name)
            if treewalk.is_held_out(path):
                continue
            try:
                if not os.listdir(path):
                    os.rmdir(path)
                    phaselog.worked()
            except OSError:
                continue


def movies_into_subfolders(root: str) -> None:
    """``moviesIntoSubfolders``: a movie that arrived as a loose file gets a
    folder of its own, which is the layout Plex wants, and its sidecars
    (:func:`plexnames.sidecar_names`) go into it with it.

    Named for the FILM and not for the file: a file says which cut it is and
    which of a split film's halves it is, and a folder holds every cut and both
    halves. So a "<film> (1999) Extended Edition.mkv" is given a "<film>
    (1999)" - it keeps its own words, where Plex reads the edition off - and
    the theatrical copy beside it is given that same folder rather than a
    second one naming the same film.

    Which is why the folder is only MADE when it is missing: two files of one
    film want one folder, and the second of them is joining a folder rather
    than failing to create it. A film already there under the name this one
    would take is left loose - that is a collision
    to look at, not one to resolve by overwriting.
    """
    for name in sorted(rules._names_in(root)):
        path = os.path.join(root, name)
        if not (os.path.isfile(path) and plexnames.is_video_name(name)):
            continue
        folder = os.path.join(root, plexnames.folder_for(
            plexnames.video_stem(name)))
        target = os.path.join(folder, name)
        if os.path.exists(target):
            continue
        try:
            os.makedirs(folder, exist_ok=True)
            os.rename(path, target)
        except OSError:
            continue
        phaselog.worked()
        for other in plexnames.sidecar_names(
                sorted(rules._names_in(root)), name):
            if os.path.isfile(os.path.join(root, other)):
                safety.safe_rename(os.path.join(root, other),
                                   os.path.join(folder, other))


def rename_folders(root: str, fragments_file: str, skips) -> int:
    """``renameFolders``: each top-level folder renamed once, answering how many
    actually moved so the caller can repeat until the names stabilise."""
    renamed = 0
    for name in sorted(rules._names_in(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        new_name = rename(name, fragments_file)
        if new_name == name:
            continue
        target = os.path.join(root, new_name)
        if safety.would_hide(target):
            skips.record(path, target)
            continue
        if os.path.exists(target):
            skips.record(path, target)
            continue
        try:
            os.rename(path, target)
            renamed += 1
        except OSError:
            continue
        phaselog.worked()
    return renamed


def rename_movies(root: str, fragments_file: str, skips) -> int:
    """``renameMovies``: each movie renamed once, carrying its subtitles and
    its commentary transcripts along.

    A bare ".srt" belongs to the English track - the assumption the whole
    subtitle convention rests on.
    """
    renamed = 0
    for movie in rules._movies_one_level_down(root):
        directory = os.path.dirname(movie)
        base, extension = os.path.splitext(os.path.basename(movie))
        new_base = rename(base, fragments_file)
        new_movie = os.path.join(directory, new_base + extension)

        if new_movie != movie:
            if safety.would_hide(new_movie) or os.path.exists(new_movie):
                skips.record(movie, new_movie)
                new_movie = movie
            else:
                try:
                    os.rename(movie, new_movie)
                    renamed += 1
                    phaselog.worked()
                except OSError:
                    new_movie = movie

        old_stem = os.path.join(directory, base)
        plain = old_stem + ".srt"
        if os.path.isfile(plain):
            english = old_stem + ".en.srt"
            if os.path.exists(english):
                skips.record(plain, english)
            else:
                rules._rename_quiet(plain, english)

        new_stem = os.path.splitext(new_movie)[0]
        for row in languages.recognised():
            source = "%s.%s.srt" % (old_stem, row.code2)
            target = "%s.%s.srt" % (new_stem, row.code2)
            if not os.path.isfile(source) or source == target:
                continue
            if os.path.exists(target):
                skips.record(source, target)
            else:
                rules._rename_quiet(source, target)
        # Everything else that goes by the film's stem goes with it - the
        # commentary transcripts above all ("<film> 2 <commentary>.en.srt"),
        # which the transcription would otherwise not know for this film's
        # and make again.
        if new_movie != movie:
            _follow_sidecars(directory, base, new_base, skips)
    return renamed


def conform_movie_names(root: str, skips) -> int:
    """``conformMovieNames``: a movie whose name never got the dot before its
    mkv is renamed to the spelling its folder spells it, so the name is a proper
    ``.mkv`` again and the transcription can read the film's stem off it.

    The folder is the anchor, and a file is only ever the folder's own film when
    it carries the folder's own id tag. It is conformed only when nothing is left
    of it once the folder's words, a year said a second time, and a stacking token
    are accounted for - which is to say only when the mangle can be undone without
    a guess. A name that says more than that (a word of its own, a year the folder
    does not carry) is left where it is, for the phase that reads the tracks to
    report as left untranscribed rather than renamed to a guess. A sidecar that
    goes by the film's old stem is moved along with the film.
    """
    conformed = 0
    for folder in rules._folders_below(root):
        if rules.is_bonus_folder(folder):
            continue
        base, tag = plexnames.untagged_base(os.path.basename(folder))
        if not tag or not plexnames.year_of(base):
            continue
        for name in sorted(rules._names_in(folder)):
            if not (fnmatch.fnmatchcase(name, "*mkv")
                    or plexnames.is_video_name(name)):
                continue
            path = os.path.join(folder, name)
            if not os.path.isfile(path) or plexnames.is_kept_copy(name):
                continue
            if plexnames.is_video_name(name):
                stem, extension = os.path.splitext(name)
            else:
                stem, extension = name[:-3], ".mkv"
            target, _unfixable = plexnames.conform_to_folder(base, tag, stem)
            if not target or target + extension == name:
                continue
            if not safety.safe_rename(
                    path, os.path.join(folder, target + extension), skips):
                continue
            conformed += 1
            log("Conformed the movie's name to its folder's: ./"
                + os.path.relpath(os.path.join(folder, target + extension),
                                  root))
            _follow_sidecars(folder, stem, target, skips)
    return conformed


def _follow_sidecars(folder: str, old_stem: str, new_stem: str, skips) -> None:
    """A renamed film's sidecars, moved with it.

    A transcript and a subtitle are named by the film's stem, so every sibling
    that goes by the film's old stem is renamed to go by its new one, the tail
    unchanged. Movies are not sidecars and are left to the phases that rename
    them.
    """
    for entry in sorted(rules._names_in(folder)):
        if fnmatch.fnmatchcase(entry, "*mkv") or plexnames.is_video_name(entry):
            continue
        if not (entry.startswith(old_stem + " ")
                or entry.startswith(old_stem + ".")
                or entry.startswith(old_stem + "_")):
            continue
        path = os.path.join(folder, entry)
        if not os.path.isfile(path):
            continue
        safety.safe_rename(path,
                           os.path.join(folder, new_stem + entry[len(old_stem):]),
                           skips)


def extras_into_subfolders(root: str, skips, *, script_dir: str = "",
                           meter_file: str = "", models=None) -> None:
    """``extrasIntoSubfolders``: bonus material sorted into the folders Plex
    recognises.

    Only a sub-folder INSIDE a movie folder holds bonus material, and what tells
    one apart from a FILM called "Bonus" is its parent: an extras folder's parent
    is the movie folder and holds the film itself, while a movie folder's parent
    is a library or box-set folder and holds no film directly. That also keeps a
    box set working, which a fixed depth would not.

    Each file is classified first by :func:`rules.bonus_category_for`. Only
    when no keyword matches is a light model asked, as an optional fallback, about a
    folder's unmatched extras together (:func:`aibonuscategory.classify_many`),
    using cached dvdcompare listings when already on disk under
    ``script_dir``.
    """
    root = root.rstrip("/")
    categories = tuple(name for name, _keywords in rules.BONUS_CATEGORIES)
    dvd_dir = dvdcompare.directory(script_dir) if script_dir else ""
    resolved_models = models
    models_checked = models is not None
    for folder in rules._folders_below(root, min_depth=2):
        parent = os.path.dirname(folder)
        if not any(plexnames.is_video_name(name)
                   and os.path.isfile(os.path.join(parent, name))
                   for name in rules._names_in(parent)):
            continue

        folded = enums.shell_lower(folder)
        if folded.endswith(("extras", "specials", "bonus")):
            target = os.path.join(parent, "Featurettes")
            if folder != target:
                if os.path.exists(target):
                    skips.record(folder, target)
                    continue
                try:
                    os.rename(folder, target)
                except OSError:
                    continue
                phaselog.worked()
                folder = target

        if not folder.endswith("Featurettes"):
            continue

        # Nested folders are flattened into Featurettes first, so the
        # classification below sees one level of files.
        for nested in rules._files_below(folder, min_depth=2):
            destination = safety.unique_suffix_path(
                os.path.join(folder, os.path.basename(nested)))
            rules._rename_quiet(nested, destination)
        _remove_empty_below(folder)

        names = sorted(rules._names_in(folder))
        subfolders = {name: rules.bonus_category_for(name) for name in names}
        unmatched = [name for name in names if not subfolders[name]]
        film_title, film_year = ("", "")
        disc_extras: list[str] = []
        if unmatched:
            film_title, film_year = rules._film_title_year(parent)
            if dvd_dir and film_title and film_year:
                disc_extras = dvdcompare.cached_extras(
                    dvd_dir, film_title, film_year)
            if disc_extras:
                for name in list(unmatched):
                    matched = bonuscategories.match_from_dvdcompare(
                        name, disc_extras)
                    if matched:
                        subfolders[name] = matched
                unmatched = [name for name in names if not subfolders[name]]
        if unmatched and aibonuscategory.enabled():
            if not models_checked:
                resolved_models, why_none = llmroster.optional(
                    llmroster.BONUS_CATEGORY)
                models_checked = True
                if not resolved_models:
                    runlog.detail(
                        "  No model asked for unmatched extras: %s" % why_none)
            if resolved_models:
                # The film and its disc listing are the same for every
                # extra of the folder, so they are asked about together.
                facts_map = {
                    name: mediafacts.probe(os.path.join(folder, name))
                    for name in unmatched
                }
                answered = aibonuscategory.classify_many(
                    unmatched,
                    film_title=film_title,
                    film_year=film_year,
                    disc_extras=disc_extras,
                    categories=categories,
                    media_facts_map=facts_map,
                    allow_search=True,
                    models=resolved_models,
                    meter_file=meter_file,
                )
                subfolders.update(zip(unmatched, answered, strict=True))
        for name in names:
            subfolder = subfolders[name]
            if not subfolder:
                continue
            category_dir = os.path.join(parent, subfolder)
            os.makedirs(category_dir, exist_ok=True)
            destination = safety.unique_suffix_path(
                os.path.join(category_dir, name))
            rules._rename_quiet(os.path.join(folder, name), destination)
            if name in unmatched:
                standin.remark(destination, "sorted by the model")
