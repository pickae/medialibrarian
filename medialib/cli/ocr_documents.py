"""ocr-documents: a tree of scanned documents, or one, each made into a
searchable PDF or DjVu, or, with -f, recreated as a LaTeX project, HTML page
or EPUB 3 book. With -O ads, PDFs only lose their advertisement pages.

A document is a PDF, a DjVu, a folder of page images, or an archive of them -
or of PDFs or DjVu files, each then a document of its own. Images are first
bound into a PDF with no pixel changed (medialib/lib/imagepdf.py), and DjVu
files decoded to one (medialib/lib/djvu.py), so that there is one kind of
document from there on. A searchable PDF is medialib/lib/pdfocr.py's, with the
engines, extras and picture storage its settings name; with -f djvu that
finished PDF is then encoded to DjVu (medialib/lib/djvu.py). A LaTeX project,
HTML page or EPUB book is medialib/lib/ailatex.py's, which a vision model reads
for, so only under -A. For all of them, medialib/lib/scanprep.py first covers
the specks, makes two pages of a sheet that shows two, and puts crooked ones
straight; then, under -A, the ad pages go.

Several documents are worked on at once: a short one does not keep a model or
the cores busy by itself. Each is made in a scratch folder and moved into the
output whole, so a run cut short leaves no half of one, and a rerun takes up
what is missing.
"""

import os
import shutil
import sys
import threading
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from medialib.launch import launch
from medialib.lib import (
    aiads,
    aidocumentads,
    ailatex,
    aiscansheets,
    archives,
    clioptions,
    console,
    djvu,
    enums,
    imagemagick,
    imagepdf,
    instructions,
    keepparts,
    latexbuild,
    llmclient,
    llmroster,
    modelmeter,
    pageorder,
    pdfocr,
    pdfpictures,
    ramscratch,
    redo,
    resolutionlimit,
    runcontext,
    runlog,
    safety,
    scancrop,
    scanprep,
    statusline,
    tooldeps,
)

CREDITS = "searchable PDFs and DjVu, LaTeX, HTML and EPUB from scanned documents"

USAGE_HEAD = """Usage:
    {program} [options] <input> <outputDir>

Each scanned document in <input>, a folder, gets a searchable PDF (or DjVu
with -f djvu) in <outputDir>, in the same sub-folder structure:
    <input>/a/report.pdf         ->   <outputDir>/a/report.pdf
    <input>/a/manual.djvu        ->   <outputDir>/a/manual.pdf
    <input>/a/letter/*.jpg       ->   <outputDir>/a/letter.pdf
    <input>/a/book.zip           ->   <outputDir>/a/book.pdf
A document is a PDF, a DjVu, a folder of page images, or an archive of page
images, PDFs or DjVu files. <input> can also be one PDF, DjVu or archive.
With -f tex each document gets a folder with its LaTeX project instead:
    <input>/a/report.pdf         ->   <outputDir>/a/report/main.tex
                                      <outputDir>/a/report/main.pdf
With -f html or -f epub it gets a folder with an HTML page or an EPUB 3 book
instead, the formulas as MathML and never pictures; any comma-separated mix
of pdf, djvu, tex, html and epub writes all of them (e.g. -f djvu,epub or
-f tex,html,epub):
    <input>/a/report.pdf         ->   <outputDir>/a/report/index.html
                                      <outputDir>/a/report/report.epub

Options:"""

# What -R does again: the documents that are in the output already.
REDO_PARTS = (redo.OUTPUT,)

# What -O runs on its own.
ADS = "ads"
ONLY_PHASES = (ADS,)

OPT_SPEC = """
h |  | Print this help page.
f | <formats> | What to write for each document, comma-separated: pdf (a
                    searchable PDF, the default without -f), djvu (a
                    searchable DjVu), tex or latex (a recreated LaTeX
                    project), html (a recreated page with the formulas as
                    MathML, as arXiv's papers carry them) and epub (a
                    recreated EPUB 3 book with the formulas MathML
                    natively). Recreating (tex, html, epub) puts text,
                    formulas, tables, headings and references as source,
                    figures cut out of the scan, and needs -A with a
                    vision model that can read a page (docs/models.md)
                    and a TeX.
t |  | Redraw the drawings and plots in TikZ as well, where the
                    result matches the scan; the rest stay pictures.
                    Needs tex or latex among what -f names; with no -f it
                    asks for tex.
m | <maxRes> | The largest a scan is kept; larger ones are scaled down,
                    none is scaled up: a page's height in pixels (2960h or
                    2960) or width (2000w), a resolution (300dpi), or none
                    for no limit. The text is read at full resolution first.
                    With -f tex/html/epub it is the figures that are limited.
                    Default: the documentMaxResolution setting, 300dpi as
                    shipped.
c |  | Crop: hide the paper around the print, so that the pages of
                    a document show the same, tight area. No pixel changes
                    and the file gets no smaller: what is hidden is still in
                    it, so this is no way to black something out. Needs pdf
                    or djvu output. Default: off, unless the documentScanPrep
                    setting names crop.
O | <phases> | Only these phases: ads writes each PDF without its
                    advertisement pages, which a vision model finds, and
                    changes nothing else: no text is added, no picture
                    touched. One without any is copied. Page images and DjVu
                    files are left out. Needs -A; not with -f, -t, -m or -c.
P | <text> | With -A: your own instructions, e.g. "keep the price list
                    at the end, only chapters as bookmarks". For which pages
                    are ads: they can keep any page, and lose only what they
                    name as unwanted. For which headings of a scan become
                    bookmarks, and on which level. With -f tex/html/epub: for
                    how the LaTeX is written. Not used for reading the text,
                    describing pictures or redrawing with -t.
{redo}
""".format(redo=redo.option(REDO_PARTS))

OPT_CHECKS = """
m | resolution | maximum resolution
"""

# The setting -m overrides.
MAX_RESOLUTION_VARIABLE = "documentMaxResolution"

# What -f may name: searchable scans (pdf, djvu) and recreated forms.
_SCAN_FORMATS = ("pdf", "djvu")
_RECREATE_FORMATS = ("tex", "html", "epub")
_FORMATS = (*_SCAN_FORMATS, *_RECREATE_FORMATS)
# Another word for the LaTeX project, settled to "tex" where a value is read.
_FORMAT_ALIASES = {"latex": "tex"}
# How a refusal names the accepted words, the alias beside its own.
_FORMAT_WORDS = "pdf, djvu, tex/latex, html, epub"

OPT_VARS = "f:formats t:tikz c:crop m:maxRes O:onlyPhases P:instructions R:redo"
OPT_COLUMN = 20
OPT_LONG = ("h:help f:format t:tikz c:crop m:max-resolution O:only P:prompt "
            "R:redo")

_IMAGES = frozenset(enums.IMAGE_EXTENSIONS)
_COMICS = frozenset(enums.COMIC_EXTENSIONS)
_DJVU = frozenset(djvu.EXTENSIONS)
# Extras pdf2djvu carries into DjVu; PDF structure tags and PDF/A are PDF-only.
_DJVU_EXTRAS = frozenset(("bookmarks", "links", "pagenumbers"))
# The most documents worked on at once, and the requests each should have to
# itself before another is begun beside it. With 16 requests at once, eight
# papers of eight pages took 83 seconds and three at a time 119.
_AT_ONCE = 8
_LANES_EACH = 2
_PDFS_AT_ONCE = 2


class Document(NamedTuple):
    """One document: the PDF, folder or archive it is read from, its pages'
    images or, in an archive, its members, and where it goes in the output,
    without an extension."""

    source: str
    members: tuple[str, ...]
    archived: bool
    target: str


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
        credits=CREDITS,
        tail="\n",
    ))


def _chosen_formats(wanted: str) -> list[str]:
    """What -f names, settled: its comma-separated words each one of
    ``_FORMATS`` - ``latex`` being another name for ``tex`` - without
    repeats, in the order given. Nothing named is an empty list."""
    wanted = wanted.strip()
    if not wanted:
        return []
    formats: list[str] = []
    for word in wanted.split(","):
        typed = word.strip()
        word = _FORMAT_ALIASES.get(typed, typed)
        if word not in _FORMATS:
            raise clioptions.UsageError(
                'The -f format(s) must be among: %s (got "%s").'
                % (_FORMAT_WORDS, typed))
        if word not in formats:
            formats.append(word)
    return formats


def main(argv: list, program: str = "ocr-documents", script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status

    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1
    tikz = "t" in result.given
    only_ads = "O" in result.given
    if tikz or "f" in result.given:
        try:
            chosen = _chosen_formats(result.values.get("formats") or "")
        except clioptions.UsageError as error:
            clioptions.refuse_usage(declaration, error.message)
            return 1
        if not chosen:
            if "f" in result.given:
                clioptions.refuse_usage(
                    declaration, "The -f format(s) must name at least one "
                    "form: %s." % _FORMAT_WORDS)
                return 1
            # -t on its own asks for the project it draws into.
            chosen = ["tex"]
        formats = tuple(chosen)
    else:
        formats = ("pdf",)
    wants_scan = any(one in _SCAN_FORMATS for one in formats)
    wants_recreate = any(one in _RECREATE_FORMATS for one in formats)
    if only_ads and not _ads_can_be_all(declaration, result):
        return 1
    if clioptions.refuse_instructions(declaration, result,
                                      "A" in result.given, "needs -A"):
        return 1
    if wants_recreate and not runcontext.get(runcontext.AI_VARIABLE):
        clioptions.refuse_usage(
            declaration, "Option -%s needs -A: a language model reads the pages"
            % ("t" if tikz else "f"))
        return 1
    if not wants_scan and "c" in result.given:
        clioptions.refuse_usage(
            declaration, "Option -c hides a scan's margins, and what -%s makes has "
            "none.\nDrop one." % ("t" if tikz else "f"))
        return 1
    if tikz and "tex" not in formats:
        clioptions.refuse_usage(
            declaration, "-t redraws the drawings into the LaTeX project,\n"
            "which -f %s does not ask for. Name tex or latex, or drop -t."
            % ", ".join(formats))
        return 1
    input_dir, output_dir = paths
    if not (os.path.isdir(input_dir) or _is_a_file_to_read(input_dir)):
        clioptions.refuse_missing_dir(declaration, result.positionals[0])
        return 1
    folder = os.path.dirname(os.path.abspath(input_dir))
    beside = os.path.isfile(input_dir) \
        and os.path.realpath(folder) == os.path.realpath(output_dir)
    if safety.require_separate_output(folder if beside else input_dir, output_dir):
        return 1
    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None:
        return 1
    try:
        return _run(program, input_dir, output_dir, tikz, only_ads, formats,
                    redo.Redo(program, script_dir, parts, (
                        input_dir, output_dir,
                        ADS if only_ads else ",".join(formats))),
                    resolutionlimit.asked(result.values["maxRes"],
                                          MAX_RESOLUTION_VARIABLE),
                    "c" in result.given or scanprep.crop_wanted())
    finally:
        ramscratch.run_exit_cleanup()


def _ads_can_be_all(declaration: clioptions.Spec, result) -> bool:
    """Whether -O can be done as it was given; if not, says why."""
    why = ""
    try:
        keepparts.parse(result.values["onlyPhases"] or "", ONLY_PHASES, flag="-O",
                        word="phase")
    except clioptions.UsageError as error:
        why = error.message
    clash = next((letter for letter in "ftmc" if letter in result.given), "")
    if not why and clash:
        why = "-O ads changes nothing but the pages, and -%s does.\nDrop one." % clash
    if not why and not runcontext.get(runcontext.AI_VARIABLE):
        why = "Option -O ads needs -A: a language model looks at the pages"
    if why:
        clioptions.refuse_usage(declaration, why)
    return not why


# --- what there is to do

def _is_a_file_to_read(path: str) -> bool:
    return os.path.isfile(path) and (
        _extension(path) == "pdf" or _extension(path) in _DJVU
        or _extension(path) in _COMICS or archives.is_archive_file(path))


def documents(input_dir: str) -> list[Document]:
    """Every document below the input, in path order, each with a place of its
    own in the output. The input can be one file as well."""
    found: list[Document] = []
    taken: set[str] = set()

    def add(source: str, members: Sequence[str], archived: bool,
            target: str) -> None:
        name, count = target, 2
        while name.lower() in taken:
            name, count = "%s-%d" % (target, count), count + 1
        taken.add(name.lower())
        found.append(Document(source, tuple(members), archived, name))

    walk: Iterable[tuple[str, list[str], list[str]]] = os.walk(input_dir)
    if os.path.isfile(input_dir):
        input_dir, name = os.path.split(input_dir)
        walk = [(input_dir, [], [name])]
    for parent, folders, names in walk:
        folders[:] = sorted(one for one in folders if not _hidden(one))
        names = sorted(one for one in names if not _hidden(one))
        inside = os.path.relpath(parent, input_dir)
        inside = "" if inside == "." else inside
        images = [name for name in names if _extension(name) in _IMAGES]
        if images:
            add(parent, [os.path.join(parent, name) for name in
                         sorted(images, key=pageorder.page_key)], False,
                inside or os.path.basename(input_dir) or "document")
        for name in names:
            path = os.path.join(parent, name)
            if _extension(name) == "pdf" or _extension(name) in _DJVU:
                add(path, (), False, os.path.join(inside, os.path.splitext(name)[0]))
            elif archives.is_archive_file(name) or _extension(name) in _COMICS:
                _of_an_archive(path, os.path.join(inside, _stem(name)), add)
    return found


def _of_an_archive(path: str, target: str, add) -> None:
    """The documents in an archive: its PDFs and DjVu files, and its images as
    one."""
    listed = archives.member_names(path, _archive_type(path))
    if listed is None:
        runlog.error("%s: cannot be listed, so it is left out" % path,
                     files=[path])
        return
    names = sorted((name for name, kind in listed if kind == "file"
                    and not any(map(_hidden, name.replace("\\", "/").split("/")))),
                   key=pageorder.page_key)
    images = [name for name in names if _extension(name) in _IMAGES]
    if images:
        add(path, images, True, target)
    docs = [name for name in names
            if _extension(name) == "pdf" or _extension(name) in _DJVU]
    for name in docs:
        stem = os.path.splitext(name)[0]
        add(path, (name,), True, target if len(docs) == 1 and not images
            else os.path.join(target, *stem.replace("\\", "/").split("/")))


def _is_pdf(document: Document) -> bool:
    """Whether it is a PDF already, rather than DjVu or images to be bound."""
    return _extension((document.members or (document.source,))[0]) == "pdf"


def _is_djvu(document: Document) -> bool:
    """Whether it is a DjVu document."""
    return _extension((document.members or (document.source,))[0]) in _DJVU


def _is_images(document: Document) -> bool:
    """Whether it is a folder or archive of page images."""
    return not _is_pdf(document) and not _is_djvu(document)


def _archive_type(path: str) -> str:
    return archives.archive_type_by_content(path) \
        or archives.archive_extension_of(path)


def _extension(name: str) -> str:
    return enums.shell_lower(os.path.splitext(name)[1].lstrip("."))


def _stem(name: str) -> str:
    return archives.archive_base_name(name) if archives.is_archive_file(name) \
        else os.path.splitext(name)[0]


def _hidden(name: str) -> bool:
    """Whether a file or folder is a system's own: a Mac's archives hold a
    second, empty file for each."""
    return name.startswith(".") or name == "__MACOSX"


def _steered(formats: Sequence[str], only_ads: bool) -> list[llmroster.Task]:
    """What this run does that -P has a say in."""
    ads = [llmroster.DOCUMENT_ADS] if aiads.enabled(aidocumentads.KIND) else []
    if only_ads:
        return ads
    tasks = list(ads)
    if any(one in _SCAN_FORMATS for one in formats):
        tasks.append(llmroster.PDF_STRUCTURE)
    if any(one in _RECREATE_FORMATS for one in formats):
        tasks.append(llmroster.DOCUMENT_LATEX)
    return tasks


def _made(output_dir: str, document: Document,
          formats: Sequence[str]) -> list[str]:
    """What is there of a document once it is done: a file for each form asked
    for."""
    place = os.path.join(output_dir, document.target)
    made = []
    if "pdf" in formats:
        made.append(place + ".pdf")
    if "djvu" in formats:
        made.append(place + ".djvu")
    if "tex" in formats:
        made.append(os.path.join(place, "main.tex"))
    if "html" in formats:
        made.append(os.path.join(place, "index.html"))
    if "epub" in formats:
        made.append(os.path.join(place,
                                 os.path.basename(document.target) + ".epub"))
    return made


# --- the run

def _run(program: str, input_dir: str, output_dir: str,
         tikz: bool, only_ads: bool, formats: Sequence[str],
         again: redo.Redo, limit: resolutionlimit.Limit, crop: bool) -> int:
    if only_ads and not aiads.enabled(aidocumentads.KIND):
        runlog.say("The %s setting is off, so no page is looked at and nothing "
                   "is written.\n" % aidocumentads.SWITCH_VARIABLE)
        return 0
    wants_scan = any(one in _SCAN_FORMATS for one in formats)
    wants_recreate = any(one in _RECREATE_FORMATS for one in formats)
    found = documents(input_dir)
    if only_ads:
        pdfs = [one for one in found if _is_pdf(one)]
        if len(pdfs) < len(found):
            skipped = [one for one in found if not _is_pdf(one)]
            has_images = any(map(_is_images, skipped))
            has_djvu = any(map(_is_djvu, skipped))
            kind = ("document(s) of page images or DjVu"
                    if has_images and has_djvu
                    else "DjVu document(s)" if has_djvu
                    else "document(s) of page images")
            runlog.say("%d %s are left out: -O ads takes PDFs.\n"
                       % (len(skipped), kind))
        found = pdfs
    instructions.announce(_steered(formats, only_ads))
    if not found:
        return safety.fail_no_relevant_input(
            input_dir, "PDFs or archives of them" if only_ads
            else "PDFs, DjVu files, page images (%s) or archives of them"
            % enums.extension_list(sorted(_IMAGES)))
    there = [one for one in found
             if all(os.path.exists(path) for path
                    in _made(output_dir, one, formats))]
    todo = [one for one in found if one not in there
            or any(again.again(redo.OUTPUT, path) for path
                   in _made(output_dir, one, formats))]
    if len(todo) < len(found):
        runlog.say("%d document(s) are in the output already.\n"
                   % (len(found) - len(todo)))
    if not todo:
        return 0
    if only_ads:
        limit = resolutionlimit.NONE
        missing = list(aidocumentads.TOOLS)
    else:
        missing = []
        if wants_scan:
            missing += pdfocr.missing_tools()
        if wants_recreate:
            missing += ailatex.missing_tools()
    prepares = not only_ads and bool(scanprep.steps_wanted())
    if crop or limit or prepares or any(map(_is_images, todo)):
        missing.append(imagemagick.CONVERT_SPEC)
    if any(map(_is_djvu, todo)):
        missing += list(djvu.DECODE_TOOLS)
    if not only_ads and "djvu" in formats:
        missing += list(djvu.ENCODE_TOOLS)
    missing += [tool for one in todo if one.archived
                for tool in archives.archive_tool_specs(
                    _archive_type(one.source)).split()]
    if tooldeps.require_tools(program, list(dict.fromkeys(missing))):
        return 1
    at_once = _PDFS_AT_ONCE
    if wants_recreate:
        tex, why = latexbuild.engine(tikz)
        if tex is None:
            if os.environ.get(latexbuild.OVERRIDE_VARIABLE) or not tooldeps.require_tools(
                    "recreating documents in LaTeX (-f)",
                    ["|".join(latexbuild.ENGINES)]):
                safety.refuse(
                    "no TeX here has all that -%s takes: %s\n"
                    "See docs/requirements.md for what to install."
                    % ("t" if tikz else "f", why), kind="tool-missing")
            return 1
        llm = llmroster.require(program, llmroster.DOCUMENT_LATEX)
        if llm is None:
            return 1
        runlog.detail("typeset with %s" % tex.executable)
        at_once = max(1, min(_AT_ONCE, llm.lanes() // _LANES_EACH))
    elif only_ads:
        llm = llmroster.require(program, llmroster.DOCUMENT_ADS)
        if llm is None:
            return 1
        at_once = max(1, min(_AT_ONCE, llm.lanes() // _LANES_EACH))
    os.makedirs(output_dir, exist_ok=True)
    statusline.init_status_line()
    safety.init_abort_flag()
    safety.trap_run_abort()
    ramscratch.init_ram_base()
    again.announce(redo.OUTPUT, [path for one in there
                                 for path in _made(output_dir, one, formats)])
    row = console.PhaseRow("ocr", len(todo))
    con = console.Console()
    run = _Run(output_dir, tikz, only_ads, limit, len(todo), again,
              crop, formats, row=row)
    con.show(row.render, travels=False)
    try:
        llmclient.at_once(todo, run.one, at_once)
    finally:
        con.hide()
    safety.exit_if_aborted()
    again.finish()
    return run.report()


class _Run:
    """The documents of a run, and what became of them."""

    def __init__(self, output_dir: str, tikz: bool,
                 only_ads: bool, limit: resolutionlimit.Limit, total: int,
                 again: redo.Redo, crop: bool = False,
                 formats: Sequence[str] = ("pdf",),
                 row: console.PhaseRow | None = None) -> None:
        self.output_dir = output_dir
        self.tikz = tikz
        self.only_ads = only_ads
        self.limit = limit
        self.total = total
        self.again = again
        self.crop = crop
        self.formats = tuple(formats)
        self.wants_scan = any(one in _SCAN_FORMATS for one in self.formats)
        self.recreate_formats = tuple(
            one for one in self.formats if one in _RECREATE_FORMATS)
        self.done = 0
        self.copied = 0
        self.failed: list[str] = []
        self.tally = modelmeter.Tally()
        self.row = row or console.PhaseRow("ocr", total)
        self._guard = threading.Lock()

    def one(self, document: Document) -> None:
        """Make one document; a failure is said and counted, and the run goes
        on."""
        if safety.abort_requested():
            return
        with self.row.item(document.target) as number:
            runlog.say("[%d/%d] Reading: %s\n"
                       % (number, self.total, document.target))
            scratch, status = ramscratch.ram_scratch_dir("ocrDocuments")
            if status != 0 or not scratch:
                self._fail(document, "no scratch directory could be made")
                return
            ramscratch.add_exit_cleanup([scratch])
            try:
                said = self._without_ads_alone(document, scratch) \
                    if self.only_ads else self._make(document, scratch)
            except (djvu.DjvuError, imagepdf.ImageError, OSError) as error:
                self._fail(document, str(error))
            except llmclient.RunInterruptedError:
                return
            else:
                if said:
                    with self._guard:
                        self.done += 1
                    paths = _made(self.output_dir, document, self.formats)
                    self.again.done(redo.OUTPUT, paths[0], *paths[1:])
                    runlog.say("[%d/%d] Done: %s (%s)\n"
                               % (number, self.total, document.target, said))
            finally:
                ramscratch.release_exit_cleanup([scratch])

    def _fail(self, document: Document, why: str) -> None:
        with self._guard:
            self.failed.append(document.target)
        runlog.error("%s: %s" % (document.source, why), files=[document.source])

    def _make(self, document: Document, scratch: str) -> str:
        """The document made and put in its place: what to say of it, "" where
        it failed."""
        source, named = self._as_pdf(document, scratch)
        if not source:
            self._fail(document, "it could not be unpacked")
            return ""
        source, prepared = scanprep.prepare(
            source, scratch, scanprep.steps_wanted(),
            judge=lambda sheets, folder: aiscansheets.facing_pages(
                sheets, folder, self.tally))
        # Once two pages on one sheet are apart, an ad that faces a page of the
        # document can go alone.
        checked = aidocumentads.filter_pdf_ads(
            source, scratch, doc_name=document.target, tally=self.tally,
            page_names=lambda pages: _called(prepared.sheets(pages), named))
        source, ads_dropped = checked.path, len(checked.dropped)
        notes = "".join(", " + note for note in (
            str(prepared),
            "%d ad page(s) dropped" % ads_dropped if ads_dropped else "") if note)
        prepared = prepared.without(checked.dropped)
        place = os.path.join(self.output_dir, document.target)
        title = "" if document.members else os.path.basename(document.target)
        parts: list[str] = []
        if self.wants_scan:
            said = self._make_scan(document, source, scratch, place, title,
                                   prepared, ads_dropped, notes)
            if not said:
                return ""
            parts.append(said)
        if self.recreate_formats:
            said = self._make_recreate(document, source, scratch, place,
                                       prepared, "" if parts else notes)
            if not said:
                return ""
            parts.append(said)
        return "; ".join(parts)

    def _make_recreate(self, document: Document, source: str, scratch: str,
                       place: str, prepared: scanprep.Report,
                       notes: str) -> str:
        made = os.path.join(scratch, "project")
        outcome = ailatex.recreate(source, made, tikz=self.tikz,
                                   limit=self.limit,
                                   turned=prepared.turned,
                                   slanted=prepared.straightened,
                                   formats=self.recreate_formats,
                                   web_name=os.path.basename(document.target),
                                   tally=self.tally)
        if outcome is None:
            self._fail(document, "it could not be recreated")
            return ""
        _put_folder(made, place)
        forms = [name for name, flag in (("HTML", "html"), ("EPUB", "epub"))
                 if flag in self.recreate_formats]
        return _said(outcome) + notes + (
            "; %s written" % " and ".join(forms) if forms else "")

    def _make_scan(self, document: Document, source: str, scratch: str,
                   place: str, title: str, prepared: scanprep.Report,
                   ads_dropped: int, notes: str) -> str:
        made = os.path.join(scratch, "made.pdf")
        crop = scancrop.Crop() if self.crop else None
        wants_pdf = "pdf" in self.formats
        wants_djvu = "djvu" in self.formats
        ocr_options: dict = dict(
            title=title, limit=self.limit, turned=prepared.turned,
            slanted=prepared.straightened, crop=crop)
        if wants_djvu and not wants_pdf:
            ocr_options["pictures"] = "keep"
            ocr_options["extras"] = tuple(
                one for one in pdfocr.extras_wanted() if one in _DJVU_EXTRAS)
        engine = pdfocr.add_text_layer(source, made, **ocr_options)
        if safety.abort_requested():
            return ""
        if not engine and pdfocr.pages_to_read(source) \
                and not pdfocr.is_signed(source):
            self._fail(document, "its pages could not be read")
            return ""
        # What has its text already is not written by the OCR, so its limit is
        # put on here.
        scaled = not engine and bool(self.limit) \
            and not pdfocr.is_signed(source) and pdfpictures.shrink(
                source, made, "keep", limit=self.limit)
        if safety.abort_requested():
            return ""
        os.makedirs(os.path.dirname(place), exist_ok=True)
        ready = made if engine or scaled else source
        djvu_out = ""
        if wants_djvu:
            console.progress().phase("encoding DjVu")
            djvu_out = os.path.join(scratch, "made.djvu")
            djvu.from_pdf(ready, djvu_out, limit=self.limit)
            if safety.abort_requested():
                return ""
        if wants_pdf:
            why = safety.replace_file(ready, place + ".pdf") \
                if ready.startswith(scratch) \
                else _copy(source, place + ".pdf")
            if why:
                self._fail(document, why)
                return ""
        if wants_djvu:
            why = safety.replace_file(djvu_out, place + ".djvu")
            if why:
                self._fail(document, why)
                return ""
        if not engine:
            if wants_djvu and not wants_pdf:
                return ("has its text already, scaled down, written as DjVu"
                        if scaled else "has its text already, written as DjVu") \
                    + notes
            if wants_djvu and wants_pdf:
                return ("has its text already, scaled down, PDF and DjVu written"
                        if scaled
                        else "has its text already, PDF and DjVu written") \
                    + notes
            if scaled:
                return "has its text already, scaled down" + notes
            if ads_dropped:
                return "has its text already" + notes
            if not self.recreate_formats:
                self.copied += 1
            return "has its text already, copied"
        if crop is not None and str(crop):
            notes += ", " + str(crop)
        return "read by " + engine + notes

    def _without_ads_alone(self, document: Document, scratch: str) -> str:
        """The PDF put in its place without its ad pages, and otherwise as it
        is: what to say of it, "" where it failed."""
        members = self._unpacked(document, scratch)
        if members is None:
            self._fail(document, "it could not be unpacked")
            return ""
        (source,) = members or [document.source]
        signed = pdfocr.is_signed(source)
        checked = aidocumentads.Checked(source) if signed \
            else aidocumentads.filter_pdf_ads(
                source, scratch, doc_name=document.target, tally=self.tally)
        if safety.abort_requested():
            return ""
        if checked.unchecked:
            # Copied, it would pass for one without ads.
            self._fail(document, "not written: " + checked.unchecked)
            return ""
        place = os.path.join(self.output_dir, document.target) + ".pdf"
        os.makedirs(os.path.dirname(place), exist_ok=True)
        why = safety.replace_file(checked.path, place) if checked.dropped \
            else _copy(source, place)
        if why:
            self._fail(document, why)
            return ""
        if signed:
            said = "signed, so copied without looking for ads"
        elif checked.dropped:
            said = "ad page%s %s dropped" % (
                "s" if len(checked.dropped) > 1 else "",
                ", ".join(map(str, checked.dropped)))
        else:
            said = "no ad pages found, copied"
        if not checked.dropped:
            self.copied += 1
        if checked.unjudged:
            said += "; no verdict on page%s %s" % (
                "s" if len(checked.unjudged) > 1 else "",
                ", ".join(map(str, checked.unjudged)))
        return said

    def _unpacked(self, document: Document, scratch: str) -> list[str] | None:
        """Where the document's members are, unpacked if they are in an archive;
        None where that does not unpack."""
        if not document.archived:
            return list(document.members)
        console.progress().phase("unpacking archive")
        folder = os.path.join(scratch, "unpacked")
        os.mkdir(folder)
        # By the name of what it is: a .cbr is a zip often enough.
        link = os.path.join(scratch, "archive." + _archive_type(document.source))
        os.symlink(document.source, link)
        if archives.extract_archive(link, folder):
            return None
        return [os.path.join(folder, name) for name in document.members]

    def _as_pdf(self, document: Document, scratch: str) -> tuple[str, list[str]]:
        """The document as a PDF, and what its page images are called;
        ``("", [])`` where its archive does not unpack."""
        members = self._unpacked(document, scratch)
        if members is None:
            return "", []
        if _is_pdf(document):
            return (members or [document.source])[0], []
        bound = os.path.join(
            scratch, os.path.basename(document.target) + ".pdf")
        if _is_djvu(document):
            console.progress().phase("decoding DjVu")
            djvu.to_pdf((members or [document.source])[0], bound)
            return bound, []
        console.progress().phase("binding images",
                                 detail="%d page(s)" % len(members))
        imagepdf.write(members, bound, scratch)
        return bound, list(map(os.path.basename, members))

    def report(self) -> int:
        runlog.say("Finished: %d of %d document(s) made%s%s.\n" % (
            self.done, self.total,
            ", %d of them copied%s" % (
                self.copied, "" if self.only_ads else " as they had text")
            if self.copied else "",
            ", %d failed" % len(self.failed) if self.failed else ""))
        if self.tally.requests:
            runlog.say("The model answered %d request(s) with %d tokens.\n"
                       % (self.tally.requests, self.tally.tokens))
        for name in sorted(self.failed):
            runlog.say("  failed: %s\n" % name)
        return 1 if self.failed else 0


def _called(sheets: Sequence[int], named: Sequence[str]) -> list[str]:
    """What to call the pages that came from ``sheets``, whose images are
    ``named``, if they were images."""
    if not named:
        return ["page %d" % number for number in range(1, len(sheets) + 1)]
    return [named[sheet - 1] + (
        "" if sheets.count(sheet) == 1 else
        " (2 of 2)" if at and sheets[at - 1] == sheet else " (1 of 2)")
        for at, sheet in enumerate(sheets)]


def _said(outcome: ailatex.Outcome) -> str:
    """What a user wants to look at in a project, in a few words."""
    parts = ["%d page(s)" % outcome.pages]
    if outcome.drawings:
        parts.append("%d of %d drawing(s) in TikZ"
                     % (outcome.redrawn, outcome.drawings))
    if outcome.unread:
        parts.append("page(s) %s read by tesseract alone"
                     % ", ".join(map(str, outcome.unread)))
    if outcome.unset:
        parts.append("%d passage(s) left as source" % outcome.unset)
    if not outcome.built:
        parts.append("does not typeset")
    return ", ".join(parts)


def _copy(source: str, dest: str) -> str:
    """``source`` copied to ``dest``, whole or not at all: what went wrong."""
    return safety.copy_in_place(source, dest)


def _put_folder(made: str, place: str) -> None:
    """Move a finished project to ``place``: what is there of an older one is
    replaced, and other files in that folder stay."""
    os.makedirs(place, exist_ok=True)
    for name in ("figures", "chapters"):
        shutil.rmtree(os.path.join(place, name), ignore_errors=True)
    # What says that the project is there comes last.
    for name in sorted(os.listdir(made), key=lambda name: name == "main.tex"):
        target = os.path.join(place, name)
        if os.path.isdir(os.path.join(made, name)):
            shutil.copytree(os.path.join(made, name), target)
        else:
            shutil.copyfile(os.path.join(made, name), target)


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
