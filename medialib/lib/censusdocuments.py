"""The books and comics census rows.

Two content types, measured on completely different things. A book is measured on
its TEXT, which means converting it first (``booktext``), because a word count of
an epub's XHTML would count markup and of a mobi's record stream would count
nothing; a .txt is already that text and is counted where it lies. A comic is
measured on its PAGES, which means reading the archive's index, decoding exactly
ONE member - the first page in natural sort order, the order the comic
conversion numbers pages in - to a pipe, never to disk, and reading the header of
every other for its size (``comicpixels``).

Both row builders answer with a row, or with a reason the file could not be read
as what its suffix claims.
"""

import os
import subprocess
import tarfile
import tempfile

from medialib.lib import archives, census, comicpixels, enums, imagemagick, safety
from medialib.lib.booktext import book_text_counts, book_to_text
from medialib.lib.enums import lower_extension_of, shell_lower
from medialib.lib.formatting import awk_number
from medialib.lib.pageorder import page_key

__all__ = [
    "census_book_row",
    "census_comic_row",
    "census_comic_pdf_row",
    "census_comic_archive_row",
    "census_first_page",
    "census_zip_pattern",
    "extension_list",
]

# The suffix lists the caller settles (census_init) and this module only reads.
# The defaults are what that init computes on a stock checkout, so a caller that
# never ran it still gets the answers the module would have given.
_COMIC_PDF_EXTENSIONS = "pdf"
_PAGE_EXTENSIONS = "jpg jpeg webp png svg tiff tif bmp avif"

# The scratch file the text conversion writes, rewritten per book and never kept.
_TEXT_SCRATCH = "censusBook.txt"


def _config(name, default):
    return os.environ.get(name, default)


def _flag(name):
    """A CENSUS_HAVE_* answer: whether the named tool is present."""
    return os.environ.get(name, "") != ""


def _extensions(name, default):
    return _config(name, default).split()


def extension_list(extensions):
    """``"jpg jpeg png"`` -> ``".jpg / .jpeg / .png"`` - which the no-page skip
    reason spells the looked-for suffixes with."""
    out = ""
    for extension in extensions:
        out += (" / " if out else "") + "." + extension
    return out


def _first_word(text):
    """The first whitespace-separated word, or an empty string when there is
    none."""
    fields = text.split()
    return fields[0] if fields else ""


def _capture(argv):
    """A tool's stdout WHATEVER it exited with - the status is discarded on
    purpose, because a pipeline's status is only its last stage's.

    A tool that exits non-zero yet still printed its answer is read for what it
    printed: pdfimages exiting non-zero on a PDF it still described, and an
    extractor that wrote the page and then complained, both count. An absent
    tool is the empty answer.
    """
    try:
        proc = subprocess.run(list(argv), stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL,
                              stdin=subprocess.DEVNULL)
    except (OSError, ValueError):
        return b""
    return proc.stdout


def _capture_or_empty(argv):
    """A tool's stdout, or b"" when it failed - the status is what decides
    whether the archive opened at all."""
    try:
        proc = subprocess.run(list(argv), stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL,
                              stdin=subprocess.DEVNULL)
    except (OSError, ValueError):
        return b""
    if proc.returncode != 0:
        return b""
    return proc.stdout


# --- books ---------------------------------------------------------------------


def census_book_row(file, pdf_stats="", log=None):
    """The books report's row for <file> - path, size, pages, words, characters -
    or ``(None, reason)`` for a file that cannot be read as what its suffix
    claims.

    Pages are a PDF-only column, because only a PDF has any; the number is the
    first word of <pdf_stats>, the line the classifier's pdfinfo probe already
    printed, so no PDF is opened twice.
    Words and characters come from the text conversion, and stay EMPTY rather
    than skipping the row when the tool that would read this format is not
    installed: the path and size of every book in the library are worth having on
    their own.
    """
    extension = lower_extension_of(file)
    comic_pdf = _extensions("comicPdfExtensions", _COMIC_PDF_EXTENSIONS)
    pages = ""
    words = ""
    chars = ""
    can_convert = False

    if census.extension_in(extension, comic_pdf):
        if _flag("CENSUS_HAVE_POPPLER"):
            pages = census.to_int(_first_word(pdf_stats))
            if pages == "" or pages == "0":
                return None, "pdfinfo could not read it as a PDF"

    if census.extension_in(extension, comic_pdf):
        # A PDF is convertible when EITHER tool is installed: pdftotext reads a
        # PDF and ebook-convert reads everything else, so a host with poppler and
        # no Calibre counts its PDFs and leaves only its epubs and mobis blank.
        can_convert = (_flag("CENSUS_HAVE_PDFTOTEXT")
                       or _flag("CENSUS_HAVE_EBOOK_CONVERT"))
    else:
        can_convert = _flag("CENSUS_HAVE_EBOOK_CONVERT")

    if extension == "txt":
        words, chars = book_text_counts(file)
    elif can_convert:
        scratch = (_config("CENSUS_SCRATCH", "") or _config("TMPDIR", "")
                   or tempfile.gettempdir())
        text_file = os.path.join(scratch, _TEXT_SCRATCH)
        safety.remove_quietly(text_file)
        if book_to_text(file, text_file) != 0:
            safety.remove_quietly(text_file)
            return None, ("its text could not be read (it may be encrypted or "
                          "truncated)")
        words, chars = book_text_counts(text_file)
        safety.remove_quietly(text_file)

    words = census.to_int(words)
    chars = census.to_int(chars)
    row = census.join([file, census.file_size(file), pages, words, chars],
                      _config("CENSUS_SEP", census.DEFAULT_SEPARATOR))
    return row, None


# --- comics --------------------------------------------------------------------


def census_comic_row(file, pdf_stats="", log=None):
    """The comics report's row for <file> - path, size, pages, first page
    resolution, container, image codec, the pixels of all pages. Two shapes of
    comic, one row: an archive and a PDF holding one image per page, and the
    container column says which."""
    extension = lower_extension_of(file)
    if census.extension_in(extension,
                           _extensions("comicPdfExtensions",
                                       _COMIC_PDF_EXTENSIONS)):
        return census_comic_pdf_row(file, pdf_stats)
    return census_comic_archive_row(file, extension, log)


def census_comic_pdf_row(file, pdf_stats=""):
    """The comics row for a comic PDF. The page count is the first word of
    <pdf_stats>, the line the classifier's probe already printed; the first
    page's pixel size and encoding, and the pixels of all of them, come from
    pdfimages' listing."""
    pages = census.to_int(_first_word(pdf_stats))
    resolution, codec, pixels = _pdf_images(file)
    row = census.join([file, census.file_size(file), pages, resolution, "pdf",
                       codec, pixels],
                      _config("CENSUS_SEP", census.DEFAULT_SEPARATOR))
    return row, None


def _pdf_images(file):
    """What pdfimages lists, as ``(WxH, codec, pixels)``: the first image of page
    1, with poppler's name for the stream filter lowercased, and the pixels of
    every image on every page.

    A row counts when its first field is a number and its type is image or
    stencil - a "smask" row is that image's alpha channel, not a second image.
    Anything else, including a tool that is not there, leaves all three empty.
    """
    resolution = codec = ""
    pixels = 0
    listing = _capture(["pdfimages", "-list", file])
    text = listing.decode("utf-8", "replace").replace("\r", "")
    for line in text.split("\n"):
        fields = line.split()
        if len(fields) < 9:
            continue
        if not fields[0].isdigit():
            continue
        if fields[2] not in ("image", "stencil"):
            continue
        # Truncated toward zero rather than rounded half to even. A width of
        # "12.7" is 12 columns here.
        width = int(awk_number(fields[3]))
        height = int(awk_number(fields[4]))
        pixels += width * height
        if not resolution and int(fields[0]) == 1:
            resolution = "%dx%d" % (width, height)
            codec = shell_lower(fields[8])
    return resolution, codec, str(pixels) if pixels else ""


# The container the row records is the one the suffix names. An archive that
# will not open with its own extractor is skipped: a .cbz that is really a RAR
# would otherwise be recorded with a container it does not have.
_CONTAINERS = enums.COMIC_ARCHIVE_EQUIVALENTS


def _archive_listing(file, extension):
    """The archive's member names, one per line, or "" when it would not open."""
    if extension == "cbz":
        return _capture_or_empty(["unzip", "-Z1", "--", file])
    if extension == "cbr":
        return _capture_or_empty(["unrar", "lb", file])
    if extension == "cb7":
        sevenzip = _config("CENSUS_SEVENZIP", "")
        if not sevenzip:
            return b""
        out = _capture_or_empty([sevenzip, "l", "-ba", "-slt", file])
        kept = []
        for line in out.decode("utf-8", "replace").split("\n"):
            if line.startswith("Path = "):
                kept.append(line[len("Path = "):])
        return ("\n".join(kept) + "\n").encode("utf-8") if kept else b""
    if extension in ("cbt", "cba"):
        names = [name for name, kind
                 in archives.member_names(file, _CONTAINERS[extension]) or []
                 if kind == "file"]
        return "".join(name + "\n" for name in names).encode("utf-8", "replace")
    return b""


def census_comic_archive_row(file, extension, log=None):
    """The comics row for a comic archive."""
    if log is None:
        def log(_message):
            return None
    container = _CONTAINERS.get(extension, "")
    listing = _archive_listing(file, extension)
    if not listing:
        return None, "it could not be opened as a %s archive" % container

    page_extensions = _extensions("censusPageExtensions", _PAGE_EXTENSIONS)
    pages = 0
    first_page = ""
    # The image members, in the order the pages would be numbered in, so "9"
    # precedes "10".
    text = listing.decode("utf-8", "replace")
    names = text.split("\n")
    if names and names[-1] == "":
        names.pop()
    for member in sorted(names, key=page_key):
        if not member:
            continue
        member_extension = member.rpartition("/")[2]
        dot = member_extension.rfind(".")
        # ?*.* - a name whose only dot is its first character has no suffix
        if dot < 1:
            continue
        member_extension = member_extension[dot + 1:]
        if not census.extension_in(shell_lower(member_extension),
                                   page_extensions):
            continue
        pages += 1
        if not first_page:
            first_page = member

    if pages == 0:
        return None, ("it holds no image page (looked for %s)"
                      % extension_list(page_extensions))

    pixels = comicpixels.archive_pixels(file, container, page_extensions, pages,
                                        _config("CENSUS_SCRATCH", ""))

    # The one page that is decoded. An archive whose first page ImageMagick
    # cannot read is NOT skipped - its page count and container are facts - but
    # the two columns that stay empty are said out loud, because an empty cell
    # nobody mentioned reads like a tool that was never run.
    codec, resolution = _identify(file, extension, first_page)
    if not resolution:
        log('  WARNING: "%s": its first page (%s) could not be read, so' % (
            file, first_page))
        log("           the page resolution and image codec columns stay empty")
    elif not pixels:
        log('  WARNING: "%s": not every page says its size, so the pixels '
            "column stays empty" % file)

    row = census.join([file, census.file_size(file), str(pages), resolution,
                       container, shell_lower(codec), pixels],
                      _config("CENSUS_SEP", census.DEFAULT_SEPARATOR))
    return row, None


def _identify(file, extension, member):
    """ImageMagick's format and pixel size for that one member, as
    ``(codec, WxH)``.

    The format is ``%m %wx%h\\n`` - a backslash and an n, which ``identify``
    turns into a line break. Passing a real newline would be a different
    argument.

    The member is extracted to a PIPE, so nothing is decoded past the first page
    and nothing is written into the library being censused. The carriage returns
    come off because a CR that rode along from a tool built for CRLF would end up
    inside the resolution column - and, being a line break, would then have to be
    quoted or replaced by the row's own joiner.
    """
    page = census_first_page(file, extension, member)
    try:
        proc = subprocess.run(
            imagemagick.identify_argv(["-format", "%m %wx%h\\n", "-"]),
            input=page, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
    except (OSError, ValueError):
        return "", ""
    text = proc.stdout.decode("utf-8", "replace").replace("\r", "")
    line = text.split("\n")[0] if text else ""
    fields = line.split()
    codec = fields[0] if fields else ""
    resolution = fields[1] if len(fields) > 1 else ""
    return codec, resolution


def census_first_page(file, extension, member):
    """That ONE archive member's bytes. Extracted to a pipe, never to disk:
    ImageMagick reads the header and answers from it."""
    if extension == "cbz":
        return _capture(["unzip", "-P", "", "-p", "--", file, census_zip_pattern(member)])
    if extension == "cbr":
        return _capture(["unrar", "p", "-inul", "-p-", file, member])
    if extension == "cb7":
        sevenzip = _config("CENSUS_SEVENZIP", "")
        if not sevenzip:
            return b""
        return _capture([sevenzip, "x", "-so", "-p", file, member])
    if extension == "cbt":
        return _tar_member(file, member)
    return b""


def _tar_member(file, member):
    try:
        with tarfile.open(file, "r:*") as archive:
            page = archive.extractfile(member)
            return page.read() if page else b""
    except (OSError, EOFError, KeyError, tarfile.TarError):
        return b""


def census_zip_pattern(name):
    """An archive member name turned into an unzip pattern that matches only
    itself.

    unzip has no "literal name" option - every name on its command line is a
    glob pattern - so a page called "01 [scan].jpg" would be asked for as a
    character class and not found. The three metacharacters are each wrapped in a
    one-element class, which is unzip's own way of quoting them, and "[" goes
    first because the replacements for "*" and "?" introduce brackets of their
    own.
    """
    name = name.replace("[", "[[]")
    name = name.replace("*", "[*]")
    name = name.replace("?", "[?]")
    return name
