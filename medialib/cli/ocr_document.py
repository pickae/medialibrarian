"""ocr-document: a tree of scanned documents, each made into a searchable PDF
or, with -l, into a LaTeX project that typesets to the document again.

A document is a PDF, a folder of page images, or an archive of them - or of
PDFs, each then a document of its own. Images are first bound into a PDF with
no pixel changed (medialib/lib/imagepdf.py), so that there is one kind of
document from there on. A searchable PDF is medialib/lib/pdfocr.py's, with the
engines, extras and picture storage its settings name; a LaTeX project is
medialib/lib/ailatex.py's, which a vision model reads for, so only under -A.

Several documents are worked on at once: a short one does not keep a model or
the cores busy by itself. Each is made in a scratch folder and moved into the
output whole, so a run cut short leaves no half of one, and a rerun takes up
what is missing.
"""

import os
import shutil
import sys
from collections.abc import Sequence
from typing import NamedTuple

from medialib.launch import launch
from medialib.lib import (
    aidocumentads,
    ailatex,
    archives,
    clioptions,
    enums,
    imagemagick,
    imagepdf,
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
    tooldeps,
)

CREDITS = "searchable PDFs and LaTeX from scanned documents"

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>

Each scanned document in <inputDir> gets a searchable PDF in <outputDir>, in
the same sub-folder structure:
    <inputDir>/a/report.pdf      ->   <outputDir>/a/report.pdf
    <inputDir>/a/letter/*.jpg    ->   <outputDir>/a/letter.pdf
    <inputDir>/a/book.zip        ->   <outputDir>/a/book.pdf
A document is a PDF, a folder of page images, or an archive of page images or
PDFs. With -l each gets a folder with its LaTeX project instead:
    <inputDir>/a/report.pdf      ->   <outputDir>/a/report/main.tex
                                      <outputDir>/a/report/main.pdf

Options:"""

# What -R does again: the documents that are in the output already.
REDO_PARTS = (redo.OUTPUT,)

OPT_SPEC = """
h |  | Print this help page.
l |  | Recreate each document in LaTeX: text, formulas, tables,
                    headings and references as source, figures cut out of
                    the scan. Needs -A, with a vision model that can read a
                    page (docs/models.md), and a TeX.
t |  | Redraw the drawings and plots in TikZ as well, where the
                    result matches the scan; the rest stay pictures.
                    Includes -l.
m | <maxRes> | The largest a scan is kept; larger ones are scaled down,
                    none is scaled up: a page's height in pixels (2960h or
                    2960) or width (2000w), a resolution (300dpi), or none
                    for no limit. The text is read at full resolution first.
                    With -l it is the figures that are limited. Default: the
                    documentMaxResolution setting, 300dpi as shipped.
{redo}
""".format(redo=redo.option(REDO_PARTS))

OPT_CHECKS = """
m | resolution | maximum resolution
"""

# The setting -m overrides.
MAX_RESOLUTION_VARIABLE = "documentMaxResolution"

OPT_VARS = "l:latex t:tikz m:maxRes R:redo"
OPT_COLUMN = 20
OPT_LONG = "h:help l:latex t:tikz m:max-resolution R:redo"

_IMAGES = frozenset(enums.IMAGE_EXTENSIONS)
_COMICS = frozenset(enums.COMIC_EXTENSIONS)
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


def main(argv: list, program: str = "ocr-document", script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status

    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1
    tikz = "t" in result.given
    latex = tikz or "l" in result.given
    if latex and not runcontext.get(runcontext.AI_VARIABLE):
        clioptions.refuse_usage(
            declaration, "Option -%s needs -A: a language model reads the pages"
            % ("t" if tikz else "l"))
        return 1
    input_dir, output_dir = paths
    if not os.path.isdir(input_dir):
        clioptions.refuse_missing_dir(declaration, result.positionals[0])
        return 1
    if safety.require_separate_output(input_dir, output_dir):
        return 1
    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None:
        return 1
    try:
        return _run(program, input_dir, output_dir, latex, tikz,
                    redo.Redo(program, script_dir, parts,
                              (input_dir, output_dir, str(latex))),
                    resolutionlimit.asked(result.values["maxRes"],
                                          MAX_RESOLUTION_VARIABLE))
    finally:
        ramscratch.run_exit_cleanup()


# --- what there is to do

def documents(input_dir: str) -> list[Document]:
    """Every document below the input, in path order, each with a place of its
    own in the output."""
    found: list[Document] = []
    taken: set[str] = set()

    def add(source: str, members: Sequence[str], archived: bool,
            target: str) -> None:
        name, count = target, 2
        while name.lower() in taken:
            name, count = "%s-%d" % (target, count), count + 1
        taken.add(name.lower())
        found.append(Document(source, tuple(members), archived, name))

    for parent, folders, names in os.walk(input_dir):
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
            if _extension(name) == "pdf":
                add(path, (), False, os.path.join(inside, name[:-4]))
            elif archives.is_archive_file(name) or _extension(name) in _COMICS:
                _of_an_archive(path, os.path.join(inside, _stem(name)), add)
    return found


def _of_an_archive(path: str, target: str, add) -> None:
    """The documents in an archive: its PDFs, and its images as one."""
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
    pdfs = [name for name in names if _extension(name) == "pdf"]
    for name in pdfs:
        add(path, (name,), True, target if len(pdfs) == 1 and not images
            else os.path.join(target, *name[:-4].replace("\\", "/").split("/")))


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


def _made(output_dir: str, document: Document, latex: bool) -> str:
    """What is there of a document once it is done."""
    place = os.path.join(output_dir, document.target)
    return os.path.join(place, "main.tex") if latex else place + ".pdf"


# --- the run

def _run(program: str, input_dir: str, output_dir: str, latex: bool,
         tikz: bool, again: redo.Redo, limit: resolutionlimit.Limit) -> int:
    found = documents(input_dir)
    if not found:
        return safety.fail_no_relevant_input(
            input_dir, "PDFs, page images (%s) or archives of them"
            % enums.extension_list(sorted(_IMAGES)))
    there = [one for one in found
             if os.path.exists(_made(output_dir, one, latex))]
    todo = [one for one in found if one not in there
            or again.again(redo.OUTPUT, _made(output_dir, one, latex))]
    if len(todo) < len(found):
        runlog.say("%d document(s) are in the output already.\n"
                   % (len(found) - len(todo)))
    if not todo:
        return 0
    missing = ailatex.missing_tools() if latex else pdfocr.missing_tools()
    if limit or any(one.members for one in todo):
        missing.append(imagemagick.CONVERT_SPEC)
    missing += [tool for one in todo if one.archived
                for tool in archives.archive_tool_specs(
                    _archive_type(one.source)).split()]
    if tooldeps.require_tools(program, list(dict.fromkeys(missing))):
        return 1
    at_once = _PDFS_AT_ONCE
    if latex:
        tex, why = latexbuild.engine(tikz)
        if tex is None:
            if not tooldeps.require_tools(
                    "recreating documents in LaTeX (-l)",
                    ["|".join(latexbuild.ENGINES)]):
                safety.refuse(
                    "no TeX here has all that -%s takes: %s\n"
                    "See docs/requirements.md for what to install."
                    % ("t" if tikz else "l", why), kind="tool-missing")
            return 1
        llm = llmroster.require(program, llmroster.DOCUMENT_LATEX)
        if llm is None:
            return 1
        runlog.detail("typeset with %s" % tex.program)
        at_once = max(1, min(_AT_ONCE, llm.lanes() // _LANES_EACH))
    os.makedirs(output_dir, exist_ok=True)
    safety.init_abort_flag()
    safety.trap_run_abort()
    ramscratch.init_ram_base()
    again.announce(redo.OUTPUT, [_made(output_dir, one, latex) for one in there])
    run = _Run(output_dir, latex, tikz, limit, len(todo), again)
    llmclient.at_once(todo, run.one, at_once)
    safety.exit_if_aborted()
    again.finish()
    return run.report()


class _Run:
    """The documents of a run, and what became of them."""

    def __init__(self, output_dir: str, latex: bool, tikz: bool,
                 limit: resolutionlimit.Limit, total: int,
                 again: redo.Redo) -> None:
        self.output_dir = output_dir
        self.latex = latex
        self.tikz = tikz
        self.limit = limit
        self.total = total
        self.again = again
        self.done = 0
        self.copied = 0
        self.failed: list[str] = []
        self.tally = modelmeter.Tally()

    def one(self, document: Document) -> None:
        """Make one document; a failure is said and counted, and the run goes
        on."""
        if safety.abort_requested():
            return
        runlog.say("Reading: %s\n" % document.target)
        scratch, status = ramscratch.ram_scratch_dir("ocrDocument")
        if status != 0 or not scratch:
            self._fail(document, "no scratch directory could be made")
            return
        ramscratch.add_exit_cleanup([scratch])
        try:
            said = self._make(document, scratch)
        except (imagepdf.ImageError, OSError) as error:
            self._fail(document, str(error))
        except llmclient.RunInterruptedError:
            return
        else:
            if said:
                self.done += 1
                self.again.done(redo.OUTPUT, _made(self.output_dir, document,
                                                   self.latex))
                runlog.say("Done: %s (%s)\n" % (document.target, said))
        finally:
            ramscratch.release_exit_cleanup([scratch])

    def _fail(self, document: Document, why: str) -> None:
        self.failed.append(document.target)
        runlog.error("%s: %s" % (document.source, why), files=[document.source])

    def _make(self, document: Document, scratch: str) -> str:
        """The document made and put in its place: what to say of it, "" where
        it failed."""
        source, ads_dropped = self._as_pdf(document, scratch)
        if not source:
            self._fail(document, "it could not be unpacked")
            return ""
        ads_note = ", %d ad page(s) dropped" % ads_dropped if ads_dropped else ""
        place = os.path.join(self.output_dir, document.target)
        title = "" if document.members else os.path.basename(document.target)
        if self.latex:
            made = os.path.join(scratch, "project")
            outcome = ailatex.recreate(source, made, tikz=self.tikz,
                                       limit=self.limit,
                                       tally=self.tally)
            if outcome is None:
                self._fail(document, "it could not be recreated")
                return ""
            _put_folder(made, place)
            return _said(outcome) + ads_note
        made = os.path.join(scratch, "made.pdf")
        engine = pdfocr.add_text_layer(source, made, title=title,
                                       limit=self.limit)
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
        why = safety.replace_file(ready, place + ".pdf") \
            if ready.startswith(scratch) \
            else _copy(source, place + ".pdf")
        if why:
            self._fail(document, why)
            return ""
        if not engine:
            if scaled:
                return "has its text already, scaled down" + ads_note
            if ads_dropped:
                return "has its text already" + ads_note
            self.copied += 1
            return "has its text already, copied"
        return "read by " + engine + ads_note

    def _as_pdf(self, document: Document, scratch: str) -> tuple[str, int]:
        """The document as a PDF (with any confirmed ad pages dropped under
        ``-A``), and how many ad pages were dropped; ``("", 0)`` where its
        archive does not unpack."""
        members = list(document.members)
        if document.archived:
            folder = os.path.join(scratch, "unpacked")
            os.mkdir(folder)
            # By the name of what it is: a .cbr is a zip often enough.
            link = os.path.join(scratch, "archive." + _archive_type(document.source))
            os.symlink(document.source, link)
            if archives.extract_archive(link, folder):
                return "", 0
            members = [os.path.join(folder, name) for name in members]
            if len(members) == 1 and _extension(members[0]) == "pdf":
                return self._without_ads(document, members[0], scratch)
        if not members:
            return self._without_ads(document, document.source, scratch)
        members, ads_dropped = aidocumentads.filter_image_ads(
            members, doc_name=document.target, tally=self.tally)
        bound = os.path.join(
            scratch, os.path.basename(document.target) + ".pdf")
        imagepdf.write(members, bound, scratch)
        return bound, ads_dropped

    def _without_ads(self, document: Document, pdf: str,
                     scratch: str) -> tuple[str, int]:
        checked = aidocumentads.filter_pdf_ads(
            pdf, scratch, doc_name=document.target, tally=self.tally)
        return checked.path, len(checked.dropped)

    def report(self) -> int:
        runlog.say("Finished: %d of %d document(s) made%s%s.\n" % (
            self.done, self.total,
            ", %d of them copied as they had text" % self.copied if self.copied else "",
            ", %d failed" % len(self.failed) if self.failed else ""))
        if self.tally.requests:
            runlog.say("The model answered %d request(s) with %d tokens.\n"
                       % (self.tally.requests, self.tally.tokens))
        for name in sorted(self.failed):
            runlog.say("  failed: %s\n" % name)
        return 1 if self.failed else 0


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
