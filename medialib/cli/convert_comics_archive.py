"""convert-comics' archives: a book's pages unpacked out of the container
they arrived in, and packed into a .cbz again once they are converted.

Unpacking is more than running the unpacker. A comic container is a zip, a
rar, a 7z, a tar or an ace under another name and is told apart by its contents; a book
asking to write outside its own folder is refused before anything is
unpacked; the archive's sub-folders are flattened without one page
overwriting another; whatever is not a page is pruned; and a page the book
holds twice, in two formats, is dropped when the two are the same picture.
Packing stores the pages rather than deflating them, builds the archive in
scratch so a run that stops never leaves half a book where a finished one
belongs, and writes the archive the book came from into the zip's comment.

What the run does with a book between the two - whether it is starved, how
its pages are converted - is `medialib/cli/convert_comics.py`.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from medialib.lib import (
    archives,
    comicchapters,
    comicpdf,
    enums,
    imagecodecs,
    imagemagick,
    runlog,
    safety,
    toolcapture,
)
from medialib.lib.pageorder import is_cover_name, page_key
from medialib.lib.runlog import log

if TYPE_CHECKING:
    from medialib.cli.convert_comics import Counters

# Two files under one page name are one page only below this RMSE, as a share
# of full scale. A scan's JPEG export against its own PSD measured 0.011, two
# neighbouring pages of the same book 0.43.
SAME_PICTURE_RMSE = 0.03

# Which archive each comic container really is, for the member check below.
_COMIC_CONTAINERS = enums.COMIC_ARCHIVE_EQUIVALENTS
_COMIC_EXTENSION_OF = {kind: ext for ext, kind in _COMIC_CONTAINERS.items()}

# What a plain archive has to hold to be taken as a comic: this many
# images, and this percentage of its files being images. The rest is room for
# the text file, the ComicInfo.xml and the thumbnail database that travel with
# the pages; a program or a web page with pictures in it falls well below.
MIN_PLAIN_ARCHIVE_PAGES = 5
PLAIN_ARCHIVE_PAGE_PERCENT = 80


def comic_container(path: str) -> str:
    """The archive a comic container is - by its first bytes, and by its
    extension only when those match no archive - or ``""`` for one that is not
    a comic container at all (a PDF). A plain archive's extension counts as the
    comic one it is equivalent to."""
    ext = path.rsplit(".", 1)[-1].lower()
    named = ext if ext in _COMIC_EXTENSION_OF else _COMIC_CONTAINERS.get(ext)
    if not named:
        return ""
    return archives.archive_type_by_content(path) or named


def plain_archive_verdict(path: str) -> tuple[bool, str]:
    """``(comic, why)`` for a plain .zip, .rar, .7z or .tar: whether its listing is
    a comic book's, and the figures that say so. Nothing is unpacked."""
    if _is_split(path):
        return False, "one volume of a split archive"
    container = comic_container(path)
    members = archives.member_names(path, container)
    if members is None:
        return False, "its contents could not be listed"
    if _is_protected_zip(path):
        return False, "it is password-protected"
    files = [name.replace("\\", "/") for name, kind in members
             if kind == "file"]
    # What a Mac adds beside every file is no page, and no evidence against one.
    files = [name for name in files
             if "__MACOSX" not in name.split("/")
             and not name.endswith("/")
             and not name.rsplit("/", 1)[-1].startswith("._")]
    pages = sum(enums.lower_extension_of(name) in enums.IMAGE_EXTENSIONS
                for name in files)
    comic = (pages >= MIN_PLAIN_ARCHIVE_PAGES
             and pages * 100 >= PLAIN_ARCHIVE_PAGE_PERCENT * len(files))
    return comic, "%d of %d file(s) are images" % (pages, len(files))


def _is_protected_zip(path: str) -> bool:
    """Whether a zip's members need a password, which unzip would stop the run
    to ask the terminal for."""
    try:
        with zipfile.ZipFile(path) as book:
            return any(member.flag_bits & 1 for member in book.infolist())
    except (OSError, zipfile.BadZipFile):
        return False


def _is_split(path: str) -> bool:
    """Whether the archive is one volume of several, by the names volumes are
    given. Each is read into RAM alone, where the unpacker finds no other, and
    every volume would be taken for a book of its own."""
    stem = os.path.splitext(path)[0]
    return (re.search(r"\.part\d+$", stem, re.IGNORECASE) is not None
            or any(os.path.exists(stem + volume)
                   for volume in (".r00", ".R00", ".z01", ".Z01")))


# What each plain archive turned out to be, by the file itself rather than its
# path: the run asks again once its names are cleaned, and listing a large
# archive on a slow drive twice is worth avoiding.
_plain_verdicts: dict[tuple, tuple[bool, str]] = {}


def _is_plain_comic(path: str, *, root: str = "", say: bool = False) -> bool:
    try:
        found = os.stat(path)
    except OSError:
        return False
    key = (found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns)
    if key not in _plain_verdicts:
        _plain_verdicts[key] = plain_archive_verdict(path)
    comic, why = _plain_verdicts[key]
    if not comic and say:
        label = os.path.relpath(path, root) if root else os.path.basename(path)
        runlog.say("Not a comic, skipped: %s (%s)\n" % (label, why))
    return comic


@dataclass
class DiscoveredInputs:
    """Comic inputs discovered under one or more files or folders.

    Shared by full ``convert-comics`` runs and ``-O`` sweeps so any change to
    which archives, plain archives, PDFs or loose page folders count as comic
    inputs applies identically to both.
    """
    archives: list[str]
    plain_archives: list[str]
    pdfs: list[str]
    folders: list[str]
    container_dirs: list[str]

    @property
    def all_archives(self) -> list[str]:
        return self.archives + self.plain_archives

    @property
    def has_any(self) -> bool:
        return bool(self.archives or self.plain_archives
                    or self.pdfs or self.folders)


def _ext_suffixes(extensions, exact_case: bool) -> tuple[str, ...]:
    if exact_case:
        return tuple("." + ext for ext in extensions)
    return tuple("." + ext.lower() for ext in extensions)


def _is_loose_book_folder(directory: str) -> bool:
    """Whether <directory> is a single loose comic book (folder of page images).

    A folder counts as a loose book when there are no comic archives, plain
    archives, or PDFs anywhere below it and either:
    - it directly holds image files (flat book), or
    - it directly holds a ``ComicInfo.xml`` and images in its subfolders
      (chaptered loose book).
    """
    archive_exts = _ext_suffixes(enums.COMIC_EXTENSIONS, False)
    plain_exts = _ext_suffixes(_COMIC_EXTENSION_OF, False)
    pdf_exts = _ext_suffixes(enums.COMIC_DOCUMENT_EXTENSIONS, False)
    image_exts = _ext_suffixes(enums.IMAGE_EXTENSIONS, False)

    direct_images = False
    direct_comicinfo = False
    any_images = False

    for parent, dirs, names in os.walk(directory):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]
        for name in names:
            if name.startswith("._"):
                continue
            low = name.lower()
            if (low.endswith(archive_exts) or low.endswith(plain_exts)
                    or low.endswith(pdf_exts)):
                return False
            if low.endswith(image_exts):
                any_images = True
                if parent == directory:
                    direct_images = True
            elif parent == directory and low == "comicinfo.xml":
                direct_comicinfo = True

    return direct_images or (direct_comicinfo and any_images)


def discover_comic_inputs(
    paths, *, exact_case: bool = False, include_folders: bool = False,
    include_plain: bool = True, say_skipped_plain: bool = False,
) -> DiscoveredInputs:
    """Discover comic archives, plain comic archives, PDFs, and (optionally)
    loose page folders.

    Each element of <paths> may be a single comic file or a directory. When
    <include_folders> is True, directories that hold loose page images rather
    than archives are returned in ``folders`` instead of being descended into
    as containers.
    """
    archive_exts = _ext_suffixes(enums.COMIC_EXTENSIONS, exact_case)
    plain_exts = _ext_suffixes(_COMIC_EXTENSION_OF, exact_case)
    pdf_exts = _ext_suffixes(enums.COMIC_DOCUMENT_EXTENSIONS, exact_case)

    found_archives: list[str] = []
    found_plain: list[str] = []
    found_pdfs: list[str] = []
    found_folders: list[str] = []
    container_dirs: list[str] = []
    seen: set[str] = set()

    def _add(target: list[str], path: str) -> None:
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            target.append(path)

    for raw in paths:
        if os.path.isfile(raw):
            name = os.path.basename(raw)
            if name.startswith("._"):
                continue
            cand = name if exact_case else name.lower()
            if cand.endswith(archive_exts):
                _add(found_archives, raw)
            elif include_plain and cand.endswith(plain_exts):
                if _is_plain_comic(raw, say=say_skipped_plain):
                    _add(found_plain, raw)
            elif cand.endswith(pdf_exts):
                _add(found_pdfs, raw)
            continue

        if not os.path.isdir(raw):
            continue

        if include_folders and _is_loose_book_folder(raw):
            _add(found_folders, raw)
            continue

        container_dirs.append(raw)
        for parent, dirs, names in os.walk(raw):
            dirs[:] = sorted(d for d in dirs if d != "__MACOSX")
            if include_folders and parent != raw and _is_loose_book_folder(parent):
                _add(found_folders, parent)
                dirs[:] = []
                continue
            for name in sorted(names):
                if name.startswith("._"):
                    continue
                cand = name if exact_case else name.lower()
                full = os.path.join(parent, name)
                if cand.endswith(archive_exts):
                    _add(found_archives, full)
                elif include_plain and cand.endswith(plain_exts):
                    if _is_plain_comic(full, root=raw, say=say_skipped_plain):
                        _add(found_plain, full)
                elif cand.endswith(pdf_exts):
                    _add(found_pdfs, full)

    return DiscoveredInputs(
        archives=found_archives,
        plain_archives=found_plain,
        pdfs=found_pdfs,
        folders=found_folders,
        container_dirs=container_dirs,
    )


def extract(archive: str, destination: str, max_res: int | str, source: str = "",
            *, threads: int, record: str = ""):
    """One book's pages into <destination>, whatever container they arrived in.

    Every extractor's output is kept rather than shown, stdout included: each
    is chatty in its own way, and several books unpack at once so the lines
    would arrive interleaved and unattributed. What matters is whether pages
    appeared, which is decided by looking at the folder afterwards - so an
    extractor that fails lands the book in the "no pages" case, exactly where a
    corrupt archive lands, and the unpacker's run is handed back for the caller
    to replay - there, or beside the pages it did get out. None when no
    unpacker tool ran - a .cbz the threads unpacked whole included.

    <threads> is how many threads a .cbz is unpacked across: the run's
    PREPARE_THREADS, which it hands in.

    With <record>, what the archive said of itself before it was flattened -
    its ComicInfo.xml and the folders its pages were in - is kept there
    (comicchapters.source_record), for the book's packaging.
    """
    unpacked = None

    # A comic container is a zip, a rar, a 7z, a tar or an ace under another
    # name, and is held to the same rule: a book asking to write outside its own folder is
    # read before an unpacker starts, and not unpacked at all - a tar by the
    # filter it is unpacked through. Which of them it is comes from its
    # contents, not its name. A refused book gets no folder,
    # which is what stops it here rather than at an empty conversion.
    container = comic_container(archive)
    if container:
        refused = archives.unsafe_members(archive, container)
        if refused:
            # Left alone to keep the library safe, which -q still says.
            runlog.error('not unpacking "%s": %s (%s)'
                         % (os.path.basename(archive), refused[0][1],
                            refused[0][0]), files=[source or archive])
            return None
    os.makedirs(destination, exist_ok=True)

    if container == "rar":
        # x, not e, for the same reason as 7-Zip below: e drops the folders, so
        # two chapters' same-named pages meet in one place and unrar stops to
        # ask whether to overwrite - with nobody to answer, it aborts the book.
        # -o+ only ever meets a name the archive itself holds twice. The
        # trailing slash makes unrar read the destination as a folder, and -p-
        # fails a protected archive instead of asking for its password.
        unpacked = toolcapture.run(
            ["unrar", "x", "-o+", "-p-", "--", archive, destination + "/"],
            report=False)
    elif container == "zip":
        if not _unzip_in_threads(archive, destination, threads):
            unpacked = toolcapture.run(
                ["unzip", "-o", "-P", "", "-d", destination, "--", archive],
                report=False)
    elif container == "7z":
        # 7-Zip's binary has three names in the wild - 7z from p7zip, 7zz in the
        # official build, 7za where only the reduced package is installed. None
        # present leaves the last name to fail on its own, which lands the book in
        # the "no pages" case rather than anywhere worse.
        seven = "7za"
        for candidate in ("7z", "7zz", "7za"):
            if shutil.which(candidate):
                seven = candidate
                break
        # x, not e: the archive's own folders are kept and flattened below,
        # together with the name collisions that flattening can produce.
        unpacked = toolcapture.run(
            [seven, "x", "-y", "-p", "-o" + destination, "--", archive],
            report=False)
    elif container == "ace":
        # Run from inside the destination rather than told of it: unace 1
        # takes no folder to unpack into.
        unpacked = toolcapture.run(
            ["unace", "x", "-y", os.path.abspath(archive)],
            cwd=destination, report=False)
    elif container == "tar":
        unpacked = _untar(archive, destination)
    elif enums.lower_extension_of(archive) in enums.COMIC_DOCUMENT_EXTENSIONS:
        comicpdf.render_comic_pdf_pages(archive, destination, str(max_res))
    elif os.path.isdir(archive):
        for parent, dirs, names in os.walk(archive):
            dirs[:] = [d for d in dirs if d != "__MACOSX"]
            rel_parent = os.path.relpath(parent, archive)
            for name in names:
                if name.startswith("._"):
                    continue
                dst_dir = (destination if rel_parent == "."
                           else os.path.join(destination, rel_parent))
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(os.path.join(parent, name),
                             os.path.join(dst_dir, name))

    # The links an archive was allowed to carry, gone before the flattening
    # walks the tree: a page that is a link is somebody else's file.
    archives.prune_irregular(destination)
    metadata, marked, fields = (
        comicchapters.read_unpacked(destination)
        if record and os.path.isdir(destination) else ({}, {}, []))
    flattened = _flatten(destination)
    if record and os.path.isdir(destination):
        comicchapters.write_source(record, comicchapters.source_record(
            metadata, marked, flattened, fields))
    if os.path.isdir(destination):
        # One line per book rather than per page: a scanner's working files
        # left beside every export would otherwise be a line for every page.
        dropped = drop_alternate_formats(destination)
        if dropped:
            log('  "%s": dropped %d page(s), the same picture(s) also there in '
                "another format: %s" % (os.path.basename(archive),
                                        len(dropped), ", ".join(dropped)))
    return unpacked


# The exit status each of these keeps for a write that failed.
_WRITE_FAILED_STATUS = {"unzip": 50, "unrar": 5}


def ran_out_of_space(unpacked: toolcapture.ToolRun) -> bool:
    """Whether an unpacker stopped because there was no room for the pages,
    by its exit status or by what it said."""
    if unpacked.ok:
        return False
    return (_WRITE_FAILED_STATUS.get(os.path.basename(unpacked.argv[0]))
            == unpacked.returncode
            or any(key == "disk-full" for key, _line in
                   unpacked.output.notable))


def _untar(archive: str, destination: str) -> toolcapture.ToolRun:
    """A .cbt unpacked by tarfile, its outcome told as a tool's run would be,
    so a damaged one is reported like any other book."""
    failure = archives.extract_tar(archive, destination)
    output = toolcapture.ToolOutput()
    if failure:
        output.feed("%s\n" % failure)
    return toolcapture.finished(["tar", "-x", "-f", archive],
                                2 if failure else 0, output)


def _unzip_in_threads(archive: str, destination: str, threads: int) -> bool:
    """A .cbz unpacked across <threads>, or False with <destination>
    left empty for unzip to do it instead.

    Anything out of the ordinary goes to unzip - a damaged or encrypted
    member, a format zipfile does not read - because unzip's status and words
    are what the run reports a damaged book with. A link member is left out,
    as the unzip path prunes it afterwards: zipfile would write it as a file
    holding the link's target, and that file would pass for a page.
    """
    try:
        with zipfile.ZipFile(archive) as book:
            members = [member for member in book.infolist()
                       if not member.is_dir()
                       and not stat.S_ISLNK(member.external_attr >> 16)]
        if not members:
            return False

        def unpack(share: list) -> None:
            with zipfile.ZipFile(archive) as book:
                for member in share:
                    try:
                        book.extract(member, destination)
                    except FileExistsError:
                        # Before Python 3.13 zipfile checks for the member's
                        # folder and then makes it without exist_ok, so a
                        # thread that loses the race to another thread
                        # unpacking the same folder fails. The folder exists
                        # now, so the second try skips making it.
                        book.extract(member, destination)

        threads = min(threads, len(members))
        with ThreadPoolExecutor(threads) as pool:
            for _ in pool.map(unpack, [members[n::threads]
                                       for n in range(threads)]):
                pass
        return True
    except Exception:  # noqa: BLE001 - any failure is unzip's to report
        shutil.rmtree(destination, ignore_errors=True)
        os.makedirs(destination, exist_ok=True)
        return False


def _flatten(destination: str) -> dict[str, str]:
    """The archive's nested layout flattened, then everything that is not a page
    pruned. Two same-named pages from different sub-folders would clobber each
    other, so a colliding file is given a " (N)" suffix instead - and where two
    folders number their pages alike, every page is named by its place in the
    book, which its own name no longer tells (:func:`_places`).

    The resource forks a Mac leaves in an archive - ``__MACOSX/`` and ``._``
    files, which carry a page's name and none of its picture - go first and
    without a word: they are not pages, and no encoder can read one.

    Where each file came from: its name now to its path in the archive, for
    the chapters its folders were (comicchapters)."""
    _drop_apple_double(destination)
    flattened: dict[str, str] = {}
    places = _places(destination)
    for parent, _dirs, names in os.walk(destination):
        at_top = os.path.abspath(parent) == os.path.abspath(destination)
        for name in names:
            source = os.path.join(parent, name)
            relative = os.path.relpath(source, destination).replace(os.sep, "/")
            if at_top and relative not in places:
                flattened.setdefault(name, relative)
                continue
            target = os.path.join(destination, places.get(relative, name))
            if os.path.exists(target):
                target = safety.unique_suffix_path(target)
            try:
                shutil.move(source, target)
            except (OSError, shutil.Error):
                continue
            flattened[os.path.basename(target)] = relative

    safety.lower_case_extensions(destination)

    wanted = tuple("." + extension for extension in enums.IMAGE_EXTENSIONS)
    for parent, _dirs, names in os.walk(destination):
        for name in names:
            if not name.endswith(wanted):
                try:
                    os.remove(os.path.join(parent, name))
                except OSError:
                    pass
    # No minimum depth on purpose: this is our own RAM work folder, not a path the
    # user gave us, and an archive that held no page should leave nothing behind.
    for parent, _dirs, _names in os.walk(destination, topdown=False):
        try:
            os.rmdir(parent)
        except OSError:
            pass
    return flattened


def _places(destination: str) -> dict[str, str]:
    """The names that keep an archive's pages in their reading order once its
    folders are gone, by their path in it: each page's place, then its own
    name. Empty where no two folders hold a page of one name, whose names
    tell the order themselves. The book's own named cover keeps its name."""
    wanted = tuple("." + extension for extension in enums.IMAGE_EXTENSIONS)
    pages = [os.path.relpath(os.path.join(parent, name),
                             destination).replace(os.sep, "/")
             for parent, _dirs, names in os.walk(destination)
             for name in names if name.lower().endswith(wanted)]
    held: dict[str, str] = {}
    for page in pages:
        folder, _slash, name = page.rpartition("/")
        if held.setdefault(os.path.splitext(name)[0].casefold(), folder) != folder:
            break
    else:
        return {}
    pages.sort(key=page_key)
    width = len(str(len(pages)))
    return {page: "%0*d %s" % (width, at, page.rpartition("/")[2])
            for at, page in enumerate(pages, 1)
            if at > 1 or not is_cover_name(page)}


def _drop_apple_double(destination: str) -> None:
    for parent, dirs, names in os.walk(destination):
        for name in [name for name in dirs if name == "__MACOSX"]:
            shutil.rmtree(os.path.join(parent, name), ignore_errors=True)
            dirs.remove(name)
        for name in names:
            if name.startswith("._"):
                try:
                    os.remove(os.path.join(parent, name))
                except OSError:
                    pass


def same_picture(first: str, second: str) -> bool:
    """Whether two page files hold the same picture, as far as can be shown.

    The same size in pixels, and a root-mean-square difference under
    SAME_PICTURE_RMSE of full scale. Anything that cannot be measured is a
    difference, so a page is only ever dropped on evidence.
    """
    # Each read by the coder its name or bytes promise, never one its
    # content picks: a page that is really SVG is not drawn.
    first, second = (imagecodecs.coder_prefixed(first),
                     imagecodecs.coder_prefixed(second))
    sizes = set()
    for path in (first, second):
        done = subprocess.run(
            imagemagick.identify_argv(["-format", "%w %h", path + "[0]"]),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if done.returncode != 0 or not done.stdout.strip():
            return False
        sizes.add(done.stdout.strip())
    if len(sizes) != 1:
        return False
    # compare answers 0 for identical, 1 for different and 2 for failed, and
    # prints the metric on stderr as "absolute (normalised)".
    done = subprocess.run(
        imagemagick.compare_argv(["-metric", "RMSE", first + "[0]",
                                  second + "[0]", "null:"]),
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if done.returncode not in (0, 1):
        return False
    text = done.stderr.decode("utf-8", "replace")
    try:
        normalised = float(text[text.index("(") + 1:text.index(")")])
    except ValueError:
        return False
    return normalised < SAME_PICTURE_RMSE


def drop_alternate_formats(book_dir: str) -> list[str]:
    """The second copy dropped of every page the book holds in two formats, and
    the names dropped returned.

    A scanner's working file left beside its export - 015.psd next to 015.jpg -
    is the same page twice, and a reader opening the archive shows the one it can
    read. Converted, both become pages and the book repeats itself. Only a
    shared NAME makes two files candidates, and only same_picture() makes them
    duplicates: two different pictures under one name are both kept. The copy
    kept is the one in the format most of the book's pages are in, because that
    is the book's own; a tie goes to the earlier format in enums.IMAGE_EXTENSIONS.
    """
    pages = [entry.name for entry in os.scandir(book_dir) if entry.is_file()]
    by_stem: dict[str, list[str]] = {}
    tally: dict[str, int] = {}
    for name in pages:
        stem, extension = os.path.splitext(name)
        by_stem.setdefault(stem.casefold(), []).append(name)
        tally[extension] = tally.get(extension, 0) + 1
    order = ["." + extension for extension in enums.IMAGE_EXTENSIONS]

    def rank(name: str) -> tuple:
        extension = os.path.splitext(name)[1]
        return (-tally[extension],
                order.index(extension) if extension in order else len(order))

    dropped = []
    for names in by_stem.values():
        if len(names) < 2:
            continue
        kept, *others = sorted(names, key=rank)
        for name in others:
            path = os.path.join(book_dir, name)
            if not same_picture(os.path.join(book_dir, kept), path):
                continue
            try:
                os.remove(path)
            except OSError:
                continue
            dropped.append(name)
    return sorted(dropped)


def package_book(book_dir: str, out_path: str, out_rel: str,
                 source_archive: str, stage_root: str,
                 counters: Counters, over: bool = False) -> bool:
    """One finished book folder of AVIF pages into a single .cbz.

    The folder itself does NOT appear in the output: it becomes the archive in its
    own parent folder, so the output tree has the same depth as the input tree of
    archives. Stored rather than deflated - AVIF is already compressed, so
    re-compressing buys nothing and costs CPU.

    An archive already there is left as it is, unless this one goes ``over``
    it: it is then replaced once the new one is whole.
    """
    book_name = os.path.basename(out_rel)[:-len(".cbz")] \
        if out_rel.endswith(".cbz") else os.path.basename(out_rel)
    cbz = os.path.join(out_path, out_rel)

    # Resume: a finished archive from a PREVIOUS run is left alone rather than
    # rewritten. This is the name the book will ALWAYS be given, worked out before
    # any conversion started, which is what makes the check meaningful.
    if not over and os.path.exists(cbz):
        counters.note("Skip (exists): %s.cbz" % book_name)
        counters.bump("existing")
        return True

    # Every file under the book's folder, the chapter folders' pages and a
    # ComicInfo.xml included (comicchapters), at its path inside the archive.
    pages = sorted(
        "./" + os.path.relpath(os.path.join(parent, name),
                               book_dir).replace(os.sep, "/")
        for parent, _dirs, names in os.walk(book_dir) for name in names)
    if not pages:
        return False

    # Built in RAM, copied beside its place and renamed into it, so an interrupted
    # run never leaves a truncated .cbz the resume check would take for a whole book.
    import tempfile
    stage = tempfile.mkdtemp(prefix=".pack.", dir=stage_root)
    staged = os.path.join(stage, book_name + ".cbz")
    try:
        done = toolcapture.run(["zip", "-0", "-q", "-X", "-D", staged] + pages,
                               cwd=book_dir,
                               warning="could not pack %s" % book_name)
        if not done.ok:
            return False

        # Which archive this came from, in the zip's own comment. The name is
        # decided collectively, so re-running over a folder that has since grown
        # can compute a different name for a book already converted, and matching
        # on names would then write a second copy. A comment lives in the central
        # directory: it survives a rename, costs about 30 bytes, and is not an
        # entry, so no reader shows it as a page.
        toolcapture.watched(["zip", "-z", "-q", staged],
                            input=(source_archive + "\n").encode(),
                            stdout=subprocess.DEVNULL,
                            skipped="the archive it came from could not be "
                                    "written into %s" % os.path.basename(cbz))

        destination = os.path.dirname(cbz) or out_path
        os.makedirs(destination, exist_ok=True)
        failure = safety.replace_file(staged, cbz)
        if failure:
            runlog.error("could not write %s: %s" % (out_rel, failure),
                         files=[source_archive, cbz])
            return False
        return True
    finally:
        shutil.rmtree(stage, ignore_errors=True)
