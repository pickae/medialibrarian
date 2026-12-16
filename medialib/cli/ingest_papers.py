"""ingest-papers: a folder of PDFs ingested into a Zotero library, each under a
full record, named the one way, and none of them twice.

Every PDF is read for what it says about itself, looked up, and the record
found is held against the PDF's own first page before it is believed. Then:

* a paper the library does not have is added, with the published version's
  record where its preprint has since come out;
* one it has is compared with the PDF already there, and only a better one
  goes in: a newer revision, or a digital file in place of a scan. The PDF it
  replaces goes to Zotero's trash, unless it carries annotations;
* everything left over - already there, not a paper, not identified - is
  listed at the end.

The input folder is only read.

With -O the steps are run over the library itself instead, one phase or
several, and only printed until -w says to carry them out.
"""

from __future__ import annotations

import datetime
import os
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial

from medialib import commands
from medialib.lib import (
    aipaper,
    clioptions,
    llmclient,
    llmroster,
    papergraph,
    paperpdf,
    papers,
    papersources,
    ramscratch,
    runcontext,
    runlog,
    safety,
    settings,
    tooldeps,
    zotero,
)
from medialib.lib.paperpdf import Facts
from medialib.lib.papers import Edition, Kind, Paper
from medialib.lib.zotero import Attachment, Item, Library, ZoteroError

USAGE_HEAD = """Usage:
    {program} [options] <inputDir>
    {program} -O <phases> [-w] [options]
Options:"""

PHASES = ("identify", "metadata", "published", "dates", "duplicates", "names",
          "folders")

OPT_SPEC = """
h |  | Print this help page.
p |  | Preview an ingest: look everything up and say what would be
          added, replaced and left out, and change nothing.
c | <name> | File the papers added into this collection, made where
          there is none. Default: the zoteroCollection setting.
d | <n> | Before ingesting, download into <inputDir> up to <n>
          open-access papers closest to the library's citation graph
          (or to -c's collection, where it exists): prerequisites
          cited by many of its papers and follow-ups citing them.
a |  | Take every PDF in the folder for a paper. By default one
          that reads like no paper - an invoice, a letter - is not
          looked up, so nothing about it goes online.
O | <phases> | Run these phases over the library instead of ingesting a
          folder, comma-separated, in the order typed, or all:
          identify (PDFs standing without a record), metadata
          (fill in what is missing), published (preprints that have
          come out since), dates (one format), duplicates (merge
          them), names (the PDFs' file names) and folders (file
          unfiled items into collections; needs -A). A dry run
          unless -w is given.
w |  | With -O: carry out what the dry run only prints.
"""

OPT_VARS = ("p:preview c:collection d:discover a:everyPdf O:onlyPhases w:write")
OPT_COLUMN = 10
OPT_LONG = ("h:help p:preview c:collection d:discover a:all O:only w:write")

COLLECTION_VARIABLE = "zoteroCollection"

# How many papers are looked up side by side. The catalogues set the pace, not
# this: enough that one's gap is always spent asking another.
_SIDE_BY_SIDE = 8

# How many of the DOIs printed on the opening pages are tried.
_DOIS_TRIED = 4

# What an item should have, and the metadata phase fills in where it can.
_WANTED = ("date", "abstractNote", "DOI")

# The types the metadata phase looks up: what a catalogue of papers holds.
_LOOKED_UP = frozenset({"journalArticle", "conferencePaper", "preprint",
                        "bookSection", "thesis", "report", "document"})


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        column=OPT_COLUMN,
    ))


@dataclass
class Found:
    """One PDF of the input and what it turned out to be."""
    facts: Facts
    paper: Paper | None = None
    why: str = ""
    collections: tuple[str, ...] = ()


@dataclass
class Report:
    """What a run did, for its last page."""
    downloaded: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    improved: list[str] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    retracted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    def say(self, preview: bool) -> None:
        for title, lines in (
                ("Would be downloaded" if preview else "Downloaded",
                 self.downloaded),
                ("Would be added" if preview else "Added", self.added),
                ("Would get a better PDF" if preview
                 else "Given a better PDF", self.improved),
                ("Not used: already in the library", self.unused),
                ("Not added: not identified, or not a paper", self.unknown),
                ("Retracted", self.retracted),
                ("Failed", self.failed)):
            if lines:
                runlog.result("")
                runlog.result("%s (%d):" % (title, len(lines)))
                for line in lines:
                    runlog.result("  " + line)


class Run:
    """One run over a library."""

    def __init__(self, store: zotero.Store, library: Library,
                 sources: papersources.Sources | None, scratch: str, *,
                 writing: bool, every_pdf: bool = False,
                 collection: str = "") -> None:
        self.store = store
        self.library = library
        self.sources = sources
        self.scratch = scratch
        self.writing = writing
        self.every_pdf = every_pdf
        self.collection = collection
        self.report = Report()

    def change(self, text: str, work: Callable[[], object]) -> bool:
        """Say a change and make it - or only say it, in a dry run. Whether it
        stands: one that failed is reported and the run goes on."""
        safety.exit_if_aborted()
        runlog.log("  " + text)
        if not self.writing:
            return True
        try:
            work()
        except ZoteroError as error:
            runlog.error("%s: %s" % (text, error))
            self.report.failed.append("%s: %s" % (text, error))
            return False
        return True

    # --- what a PDF is

    def identify(self, facts: Facts) -> Found:
        """The paper a PDF is, by its identifiers and then by its title, each
        answer held against the PDF's own opening."""
        if facts.kind == Kind.UNKNOWN:
            return Found(facts, why="it cannot be read")
        if not facts.text.strip():
            return Found(facts, why="it has no text to read, and "
                                    "tesseract is not here to read it")
        if not (facts.paperlike or self.every_pdf):
            return Found(facts, why="it does not read like a paper (-a takes "
                                    "it for one)")
        if self.sources is None:
            return Found(facts, why="the paperLookup setting is off")
        paper = self._by_identifier(facts.arxiv, facts.dois, facts.text)
        for title in facts.titles:
            paper = paper or self.sources.search(
                title, [], partial(self._is_it, facts.text, title))
        if paper is None:
            return Found(facts, why="no catalogue knows it%s" % (
                ' as "%s"' % facts.titles[0] if facts.titles else ""))
        return Found(facts, self._latest(paper))

    @staticmethod
    def _is_it(text: str, title: str, paper: Paper) -> bool:
        return (papers.on_page(paper, text)
                and papers.guessed(paper.title, title)
                and not papers.too_late(paper, text))

    def _by_identifier(self, arxiv: str, dois: Sequence[str],
                       text: str) -> Paper | None:
        assert self.sources is not None
        if arxiv:
            paper = self.sources.arxiv(arxiv)
            if paper is not None and papers.on_page(paper, text):
                return paper
        for doi in dois[:_DOIS_TRIED]:
            paper = self.sources.doi(doi)
            if paper is not None and papers.on_page(paper, text):
                return paper
        return None

    def _latest(self, paper: Paper) -> Paper:
        """A preprint's record as its published version has it, where it came
        out."""
        if not paper.preprint or self.sources is None:
            return paper
        published = self.sources.published(paper)
        if published is None:
            return paper
        return replace(published, arxiv=published.arxiv or paper.arxiv,
                       abstract=published.abstract or paper.abstract,
                       language=published.language or paper.language)

    def read_scan(self, found: Found) -> Found:
        """One more try at a PDF without text: its first pages read with
        OCR."""
        facts = found.facts
        if facts.text.strip() or facts.kind == Kind.UNKNOWN:
            return found
        safety.exit_if_aborted()
        with tempfile.TemporaryDirectory(dir=self.scratch) as folder:
            facts.text, lines = paperpdf.ocr(facts.path, folder)
        if not facts.text.strip():
            return Found(facts, why="OCR found no text in it")
        paperpdf.understand(facts, lines=lines)
        return self.identify(facts)

    def show_model(self, found: Found) -> Found:
        """One more try under -A: a vision model copies the title and the
        authors off the page, and those are looked up."""
        facts = found.facts
        if facts.kind == Kind.UNKNOWN or self.sources is None:
            return found
        safety.exit_if_aborted()
        with tempfile.TemporaryDirectory(dir=self.scratch) as folder:
            seen = aipaper.read_page(
                os.path.basename(facts.path),
                paperpdf.pictures(facts.path, folder),
                private=not (facts.paperlike or self.every_pdf),
                kept=self.sources.kept)
        if seen is None:
            return found
        if not seen.is_paper and not self.every_pdf:
            facts.paperlike = False
            return Found(facts, why="a model that looked at it says it is no "
                                    "paper (-a takes it for one)")
        if not seen.title:
            return found
        facts.paperlike = True
        facts.titles = [seen.title]
        facts.arxiv = facts.arxiv or seen.arxiv
        facts.dois = [doi for doi in (seen.doi, *facts.dois) if doi]
        # What is looked up is held against the page as the model read it, and
        # as it was read before.
        facts.text = "\n".join([seen.title, *seen.authors, facts.text])
        return self.identify(facts)

    def ask_model(self, found: Found) -> Found:
        """One more try at a PDF nothing identified, under -A."""
        facts = found.facts
        if not facts.text.strip() or self.sources is None or not (
                facts.paperlike or self.every_pdf):
            return found
        guess = aipaper.identify(os.path.basename(facts.path), facts.text,
                                 kept=self.sources.kept)
        if guess is None or not papers.on_page(guess, facts.text):
            return found
        paper = self._by_identifier(
            guess.arxiv, [guess.doi] if guess.doi else [], facts.text)
        if paper is None:
            paper = self.sources.search(
                guess.title, guess.creators,
                lambda one: papers.on_page(one, facts.text)
                and papers.same_title(one.title, guess.title))
        if paper is None and guess.url:
            # No catalogue has it: the model's own reading, without the
            # identifiers that led nowhere.
            paper = replace(guess, doi="", arxiv="")
        return Found(facts, self._latest(paper)) if paper else found

    def identify_all(self, paths: Iterable[str]) -> list[Found]:
        """Every PDF read and looked up side by side, the scans with OCR; then
        - under -A - the rest shown to a vision model, and what that leaves put
        to one that searches the web."""
        with ThreadPoolExecutor(runlog.cpu_count()) as pool:
            read = list(pool.map(paperpdf.read, paths))
        safety.exit_if_aborted()
        if self.sources is not None:
            self.sources.warm(facts.arxiv for facts in read)
        found = self._retry([Found(facts) for facts in read],
                            lambda one: self.identify(one.facts),
                            _SIDE_BY_SIDE)
        if tooldeps.tool_present("tesseract"):
            # tesseract takes four cores a page by itself.
            found = self._retry(found, self.read_scan,
                                max(1, runlog.cpu_count() // 4))
        if runcontext.get(runcontext.AI_VARIABLE):
            for task, ask in ((llmroster.PAPER_READ, self.show_model),
                              (llmroster.PAPER_IDENTIFY, self.ask_model)):
                models, why = llmroster.optional(task)
                if models:
                    found = self._retry(found, partial(self._in_time, ask),
                                        models[0].lanes())
                else:
                    runlog.detail("  %s: %s" % (task.name, why))
        return found

    @staticmethod
    def _in_time(ask: Callable[[Found], Found], found: Found) -> Found:
        """``ask``, held to the time one item's model steps may take. A search
        of the web is given two items' worth: the papers no catalogue has are
        the ones that take long."""
        with llmclient.time_limit(llmroster.item_seconds() * 2):
            return ask(found)

    @staticmethod
    def _retry(found: list[Found], ask: Callable[[Found], Found],
               lanes: int) -> list[Found]:
        """``found`` with ``ask`` put to each PDF not identified yet."""
        open_ = [at for at, one in enumerate(found) if one.paper is None]
        answers = llmclient.at_once([found[at] for at in open_], ask, lanes)
        safety.exit_if_aborted()
        for at, one in zip(open_, answers, strict=True):
            found[at] = one
        return found

    # --- an ingest

    def ingest(self, root: str, paths: list[str]) -> None:
        def name(path: str) -> str:
            return os.path.relpath(path, root)

        stored = self._stored_by_size()
        fresh: list[str] = []
        seen: dict[str, str] = {}
        for path in paths:
            md5 = paperpdf.md5_of(path)
            twin = next((item for item, where in stored.get(
                os.path.getsize(path), []) if paperpdf.md5_of(where) == md5),
                None)
            if twin is not None:
                self.report.unused.append('%s: the same file as "%s"' % (
                    name(path), twin.title))
            elif md5 in seen:
                self.report.unused.append("%s: the same file as %s" % (
                    name(path), name(seen[md5])))
            else:
                seen[md5] = path
                fresh.append(path)
        runlog.log("%d PDF(s) to look up" % len(fresh))

        # The PDFs of one paper are settled among themselves first, so the
        # library is changed once.
        batch = Library([])
        best: dict[str, Found] = {}
        for found in self.identify_all(fresh):
            if found.paper is None:
                self.report.unknown.append("%s: %s" % (
                    name(found.facts.path), found.why))
                continue
            if found.paper.retracted:
                self.report.retracted.append(found.paper.title)
            known = batch.find(found.paper)
            if known is None:
                key = str(len(best))
                batch.items.append(self._as_item(key, found.paper))
                batch.index(batch.items[-1])
                best[key] = found
                continue
            rival = best[known.key]
            wins, why = papers.better(
                _edition(found.facts, found.paper.date), found.facts.kind,
                _edition(rival.facts, found.paper.date), rival.facts.kind)
            loser = rival if wins else found
            if wins:
                best[known.key] = found
                why = "another file here is better"
            self.report.unused.append("%s: %s (%s)" % (
                name(loser.facts.path), why, found.paper.title))
        self.choose_folders(list(best.values()))
        for found in best.values():
            self._place(found, name(found.facts.path))

    def choose_folders(self, found: Sequence[Found]) -> None:
        """Under -A, where the library has folders, ask a model which of them
        each new paper naturally fits into."""
        if (not runcontext.get(runcontext.AI_VARIABLE)
                or not self.library.collections
                or not settings.switched_on(
                    aipaper.COLLECTION_SWITCH_VARIABLE)):
            return
        new_ones = [one for one in found
                    if one.paper is not None
                    and self.library.find(one.paper) is None]
        if not new_ones:
            return
        models, why = llmroster.optional(llmroster.PAPER_COLLECTION)
        if not models:
            runlog.detail("  %s: %s" % (llmroster.PAPER_COLLECTION.name, why))
            return
        listing = aipaper.folder_listing(self.library)
        kept = self.sources.kept if self.sources is not None else None

        def pick(one: Found) -> tuple[str, ...]:
            assert one.paper is not None
            with llmclient.time_limit(llmroster.item_seconds() * 2):
                return tuple(aipaper.choose_collections(
                    one.paper, self.library, excerpt=one.facts.text,
                    listing=listing, models=models, kept=kept))

        chosen = llmclient.at_once(new_ones, pick, models[0].lanes())
        safety.exit_if_aborted()
        for one, keys in zip(new_ones, chosen, strict=True):
            one.collections = keys

    @staticmethod
    def _as_item(key: str, paper: Paper) -> Item:
        return Item(key, paper.item_type, zotero.item_fields(paper),
                    list(paper.creators))

    def _stored_by_size(self) -> dict[int, list[tuple[Item, str]]]:
        """The library's PDFs by their size, which is all that has to be known
        of one that is no candidate."""
        sizes: dict[int, list[tuple[Item, str]]] = {}
        for item in self.library.items:
            for attachment in item.pdfs:
                path = self._on_disk(attachment)
                if path:
                    sizes.setdefault(os.path.getsize(path), []).append(
                        (item, path))
        return sizes

    def _on_disk(self, attachment: Attachment) -> str:
        path = self.store.path_of(attachment) if attachment.filename else ""
        return path if path and os.path.isfile(path) else ""

    def _place(self, found: Found, name: str) -> None:
        """Put one identified PDF where it belongs, if it belongs at all."""
        paper = found.paper
        assert paper is not None
        item = self.library.find(paper)
        if item is None:
            self._add(found, paper, name)
            return
        present = [(one, self._on_disk(one)) for one in item.pdfs]
        present = [one for one in present if one[1]]
        why = "it had no PDF"
        rival: Attachment | None = None
        for attachment, path in present:
            there = paperpdf.read(path)
            wins, why = papers.better(
                _edition(found.facts, paper.date), found.facts.kind,
                _edition(there, item.date), there.kind)
            if not wins:
                self.report.unused.append('%s: %s ("%s")' % (name, why,
                                                             item.title))
                return
            rival = attachment
        if item.item_type == "preprint" and not paper.preprint:
            self._publish(item, paper)
        elif item.item_type == "preprint" and paper.date > item.date:
            self.change('"%s": dated %s' % (item.title, paper.date),
                        partial(self.store.update, item, {"date": paper.date}))
        target = papers.file_name(item.title, item.creators, item.date
                                  ) or os.path.basename(found.facts.path)
        line = '"%s": %s (%s)' % (item.title, why, name)
        if not self.change(line, lambda: self.store.attach(
                item, found.facts.path, target)):
            return
        self.report.improved.append(line)
        # Only where one PDF stood there: of several, which one is the paper
        # and which its supplement is the user's to say.
        if rival is not None and len(present) == 1:
            if rival.annotated:
                runlog.log("  the PDF it replaces has annotations, and is "
                           "kept beside it")
            else:
                self.change('"%s" goes to the trash' % rival.filename,
                            partial(self.store.trash, rival))

    def _add(self, found: Found, paper: Paper, name: str) -> None:
        target = papers.file_name(paper.title, paper.creators, paper.date)
        made: list[Item] = []

        def add() -> None:
            item = self.store.create(
                paper.item_type, {**zotero.item_fields(paper),
                                  "accessDate": _today()},
                paper.creators, self.collection, found.collections)
            made.append(item)
            self.store.attach(item, found.facts.path, target)

        folders = [self.library.collection_path(key)
                   for key in found.collections]
        where = " [%s]" % ", ".join(p for p in folders if p) if any(
            folders) else ""
        line = "%s -> %s%s" % (name, target, where)
        if self.change(line, add):
            self.report.added.append(line)
            if made:
                self.library.items.append(made[0])
                self.library.index(made[0])
        elif made:
            # A record whose PDF could not be stored is not what was asked for.
            self.change('"%s" goes to the trash' % paper.title,
                        partial(self.store.trash, made[0]))

    def _publish(self, item: Item, paper: Paper) -> bool:
        """Give a preprint's item the published version's record. What only the
        preprint had - its arXiv number - stays in Extra."""
        fields = zotero.item_fields(paper)
        kept = [line for line in item.fields.get("extra", "").splitlines()
                if line.strip()]
        if item.arxiv and not any("arxiv" in line.lower() for line in kept):
            kept.insert(0, "arXiv:" + item.arxiv)
        kept += [line for line in fields.get("extra", "").splitlines()
                 if line not in kept and not line.lower().startswith("arxiv")]
        fields["extra"] = "\n".join(kept)
        if not paper.abstract:
            fields.pop("abstractNote", None)
        keep_creators = not paper.creators or not item.only_authors
        return self.change(
            '"%s" came out: %s, %s' % (
                item.title, _venue(paper) or paper.doi, paper.date),
            lambda: self.store.update(
                item, fields, None if keep_creators else paper.creators,
                paper.item_type))

    # --- the phases over the library

    def phase(self, name: str) -> None:
        runlog.log("")
        runlog.log("Phase %s%s" % (name, "" if self.writing
                                   else " (dry run: -w carries it out)"))
        count = {"identify": self.loose_pdfs, "metadata": self.metadata,
                 "published": self.published, "dates": self.dates,
                 "duplicates": self.duplicates, "names": self.names,
                 "folders": self.folders}[name]()
        runlog.result("%s: %d %s" % (name, count, "change(s) made"
                                     if self.writing else "change(s) to make"))

    def dates(self) -> int:
        """Every date in the one format, then missing dates filled in, and
        after those missing months and days on partial dates."""
        count = 0
        for item in self.library.items:
            date = papers.iso_date(item.date)
            if not item.date or date == item.date:
                continue
            if not date:
                runlog.detail('  "%s": %r is left as it is' % (item.title,
                                                              item.date))
                continue
            count += self.change(
                '"%s": %s -> %s' % (item.title, item.date, date),
                partial(self.store.update, item, {"date": date}))
        eligible = [item for item in self.library.items
                    if item.item_type in _LOOKED_UP and item.title]
        missing = [(item, "") for item in eligible if not item.date]
        partial_ = [(item, iso) for item in eligible
                    if item.date and (iso := papers.iso_date(item.date))
                    and len(iso) < 10]
        if missing:
            runlog.log("%d item(s) lack a date" % len(missing))
            count += self._fill_dates(missing)
        if partial_:
            runlog.log("%d item(s) have a partial date" % len(partial_))
            count += self._fill_dates(partial_)
        return count

    def _fill_dates(self, targets: list[tuple[Item, str]]) -> int:
        """Look up missing or fuller dates for ``targets``. Under -A, goes
        directly to a web-searching model; otherwise asks the catalogues."""
        searchers: Sequence[llmclient.Llm] = ()
        if (runcontext.get(runcontext.AI_VARIABLE)
                and settings.switched_on(aipaper.DATE_SWITCH_VARIABLE)):
            searchers, why = llmroster.optional(llmroster.PAPER_DATE)
            if not searchers:
                runlog.detail("  %s: %s" % (llmroster.PAPER_DATE.name, why))
        if searchers:
            kept = self.sources.kept if self.sources is not None else None

            def ask_ai(target: tuple[Item, str]) -> str:
                item, current = target
                with llmclient.time_limit(llmroster.item_seconds() * 2):
                    return aipaper.find_date(
                        item, current=current, searchers=searchers, kept=kept)

            found_dates = llmclient.at_once(targets, ask_ai,
                                            searchers[0].lanes())
            safety.exit_if_aborted()
            pairs = list(zip(targets, found_dates, strict=True))
        elif self.sources is not None:
            looked = self._looked_up([item for item, _cur in targets],
                                     self._record_of)
            pairs = [
                ((item, current),
                 aipaper.fuller_date(current, paper.date) if paper else "")
                for (_item, current), (item, paper)
                in zip(targets, looked, strict=True)
            ]
        else:
            return 0
        count = 0
        for (item, current), found in pairs:
            if not found:
                continue
            count += self.change(
                '"%s": %s -> %s' % (item.title, current or "(no date)", found),
                partial(self.store.update, item, {"date": found}))
        return count

    def names(self) -> int:
        """Every PDF named after its record."""
        count = 0
        for item in self.library.items:
            if len(item.pdfs) != 1:
                if len(item.pdfs) > 1:
                    runlog.detail('  "%s" has %d PDFs, whose names are left'
                                  % (item.title, len(item.pdfs)))
                continue
            attachment = item.pdfs[0]
            name = papers.file_name(item.title, item.creators, item.date)
            if not name or name == attachment.filename or not self._on_disk(
                    attachment):
                continue
            count += self.change(
                "%s -> %s" % (attachment.filename, name),
                partial(self.store.rename, attachment, name))
        return count

    def folders(self) -> int:
        """File unfiled papers into existing Zotero collections they naturally
        fit into. Needs -A."""
        if not runcontext.get(runcontext.AI_VARIABLE):
            runlog.log("The folders phase needs -A; skipped.")
            return 0
        if not settings.switched_on(aipaper.COLLECTION_SWITCH_VARIABLE):
            runlog.detail("  %s is off" % aipaper.COLLECTION_SWITCH_VARIABLE)
            return 0
        if not self.library.collections:
            runlog.log("The library has no collections to file into.")
            return 0
        unfiled = [item for item in self.library.items
                   if not item.collections and item.title]
        if not unfiled:
            return 0
        models, why = llmroster.optional(llmroster.PAPER_COLLECTION)
        if not models:
            runlog.detail("  %s: %s" % (llmroster.PAPER_COLLECTION.name, why))
            return 0
        runlog.log("%d unfiled item(s)" % len(unfiled))
        listing = aipaper.folder_listing(self.library)
        kept = self.sources.kept if self.sources is not None else None
        paths = self.library.collection_paths()

        def pick(item: Item) -> list[str]:
            paper = Paper(
                title=item.title,
                creators=list(item.creators),
                date=item.date,
                item_type=item.item_type,
                abstract=item.fields.get("abstractNote", ""),
                fields=dict(item.fields),
            )
            with llmclient.time_limit(llmroster.item_seconds()):
                return aipaper.choose_collections(
                    paper, self.library, listing=listing, models=models,
                    kept=kept)

        picked = llmclient.at_once(unfiled, pick, models[0].lanes())
        safety.exit_if_aborted()
        count = 0
        for item, keys in zip(unfiled, picked, strict=True):
            if not keys:
                continue
            names = ", ".join(paths.get(key, key) for key in keys)
            count += self.change(
                '"%s" -> [%s]' % (item.title, names),
                partial(self.store.file, item, keys))
        return count

    def _looked_up(self, items: list[Item],
                   ask: Callable[[Item], Paper | None]
                   ) -> list[tuple[Item, Paper | None]]:
        assert self.sources is not None
        self.sources.warm(item.arxiv for item in items)
        with ThreadPoolExecutor(_SIDE_BY_SIDE) as pool:
            answers = list(pool.map(ask, items))
        safety.exit_if_aborted()
        return list(zip(items, answers, strict=True))

    def metadata(self) -> int:
        """The fields an item lacks, from the catalogue that has it. A field
        that says something is never written over."""
        wanting = [item for item in self.library.items
                   if item.item_type in _LOOKED_UP and item.title and (
                       not item.creators or any(
                           not item.fields.get(name) for name in _WANTED
                           if name != "DOI" or item.item_type in (
                               "journalArticle", "conferencePaper")))]
        runlog.log("%d item(s) lack something" % len(wanting))
        count = 0
        for item, paper in self._looked_up(wanting, self._record_of):
            if paper is None:
                continue
            if paper.retracted:
                self.report.retracted.append(item.title)
            # A bare "document" is what Zotero makes of a PDF it knew nothing
            # about.
            kind = paper.item_type if item.item_type == "document" else ""
            fields = {name: value for name, value in
                      zotero.item_fields(paper).items()
                      if not item.fields.get(name) and name not in (
                          "title", "shortTitle", "extra", "libraryCatalog")}
            if not kind and paper.item_type != item.item_type:
                # Two editions of it: what is about the paper carries over,
                # what is about the edition does not.
                fields = {name: value for name, value in fields.items()
                          if name in ("abstractNote", "language")}
            creators = paper.creators if not item.creators else None
            if not (fields or creators or kind):
                continue
            count += self.change(
                '"%s": %s' % (item.title, ", ".join(
                    sorted(fields) + (["authors"] if creators else [])
                    + (["type " + kind] if kind else []))),
                partial(self.store.update, item, fields, creators, kind))
        return count

    def _record_of(self, item: Item) -> Paper | None:
        """What a catalogue has of an item: by its identifiers, else by its
        title where the authors agree - or, with none to compare, where its
        PDF does."""
        assert self.sources is not None
        paper = self.sources.doi(item.doi) if item.doi else None
        if paper is None and item.arxiv:
            paper = self.sources.arxiv(item.arxiv)
        if paper is not None:
            return paper if papers.same_title(paper.title, item.title) else None
        text = ""
        if not item.creators:
            path = next((path for path in map(self._on_disk, item.pdfs)
                         if path), "")
            text = paperpdf.read(path).text if path else ""

        def fits(one: Paper) -> bool:
            if not one.creators or not papers.same_title(one.title,
                                                         item.title):
                return False
            years = [papers.year_of(one.date), papers.year_of(item.date)]
            if all(years) and abs(int(years[0]) - int(years[1])) > 2:
                return False
            return (papers.same_authors(one.creators, item.creators)
                    if item.creators else papers.on_page(one, text))

        return self.sources.search(item.title, item.creators, fits)

    def published(self) -> int:
        """Preprints that have come out since, given the published record."""
        def ask(item: Item) -> Paper | None:
            assert self.sources is not None
            paper = self.sources.arxiv(item.arxiv) if item.arxiv else None
            return self.sources.published(paper or item.paper())

        preprints = [item for item in self.library.items
                     if item.item_type == "preprint" and item.title]
        runlog.log("%d preprint(s)" % len(preprints))
        return sum(self._publish(item, paper) for item, paper
                   in self._looked_up(preprints, ask) if paper is not None)

    def loose_pdfs(self) -> int:
        """The PDFs that stand in the library without a record, given one."""
        loose = {self.store.path_of(one): one for one in self.library.loose
                 if one.is_pdf and self._on_disk(one)}
        runlog.log("%d PDF(s) stand without a record" % len(loose))
        count = 0
        for found in self.identify_all(loose):
            attachment = loose[found.facts.path]
            if found.paper is None:
                self.report.unknown.append("%s: %s" % (attachment.filename,
                                                       found.why))
                continue
            count += self._give_record(attachment, found.paper)
        return count

    def _give_record(self, attachment: Attachment, paper: Paper) -> bool:
        item = self.library.find(paper)

        def give() -> None:
            owner = item
            if owner is None:
                owner = self.store.create(
                    paper.item_type, zotero.item_fields(paper),
                    paper.creators, collections=attachment.collections)
                self.library.items.append(owner)
                self.library.index(owner)
            self.store.adopt(owner, attachment)
            name = papers.file_name(owner.title, owner.creators, owner.date)
            if name and name != attachment.filename:
                self.store.rename(attachment, name)

        return self.change('%s: %s "%s"' % (
            attachment.filename, "belongs to" if item else "is", paper.title),
            give)

    def duplicates(self) -> int:
        """Items of one paper merged into the fullest, and of their PDFs the
        best kept."""
        groups: dict[str, list[Item]] = {}
        seen = Library([])
        for item in sorted(self.library.items, key=_fullness, reverse=True):
            first = seen.find(item.paper()) if item.title else None
            if first is not None and _one_paper(first, item):
                groups[first.key].append(item)
                continue
            groups[item.key] = [item]
            seen.items.append(item)
            seen.index(item)
        count = 0
        for survivor, *twins in groups.values():
            merged = 0
            for twin in twins:
                merged += self.change(
                    '"%s" (%s, %s) is merged into the %s of %s' % (
                        twin.title, twin.item_type, twin.date or "no date",
                        survivor.item_type, survivor.date or "no date"),
                    partial(self.store.merge, survivor, twin))
            if merged:
                self._keep_best(survivor, [*survivor.pdfs, *(
                    pdf for twin in twins for pdf in twin.pdfs)])
            count += merged
        return count

    def _keep_best(self, item: Item, pdfs: list[Attachment]) -> None:
        """Of several PDFs of one paper, the best; what is not recognisably
        the paper - a supplement, slides - is left alone."""
        rivals = []
        for attachment in {one.key: one for one in pdfs}.values():
            path = self._on_disk(attachment)
            facts = paperpdf.read(path) if path else None
            if facts and papers.on_page(item.paper(), facts.text):
                rivals.append((attachment, facts))
        if len(rivals) < 2:
            return
        best = rivals[0]
        for rival in rivals[1:]:
            if papers.better(_edition(rival[1], item.date), rival[1].kind,
                             _edition(best[1], item.date), best[1].kind)[0]:
                best = rival
        for attachment, _facts in rivals:
            if attachment is not best[0] and not attachment.annotated:
                self.change('"%s" goes to the trash: a better or equal PDF of '
                            "it is kept" % attachment.filename,
                            partial(self.store.trash, attachment))


def _today() -> str:
    return datetime.datetime.now(datetime.UTC).strftime(
        "%Y-%m-%d %H:%M:%S")


def _edition(facts: Facts, date: str) -> Edition:
    """Which revision a PDF is. The publisher's is dated by the record, since
    the page seldom says it whole."""
    edition = facts.edition
    return edition._replace(date=date) if edition.published else edition


def _venue(paper: Paper) -> str:
    return (paper.fields.get("publicationTitle")
            or paper.fields.get("proceedingsTitle")
            or paper.fields.get("bookTitle") or "")


def _fullness(item: Item) -> tuple:
    """How much there is to an item, for picking the one that stays: published
    before preprint, with a PDF before without, then by what is filled in and
    by having been there first."""
    return (item.item_type not in ("preprint", "document"), bool(item.pdfs),
            len(item.fields),
            tuple(-ord(letter) for letter in item.added))


def _one_paper(one: Item, other: Item) -> bool:
    """Whether two items the library's index calls one are sure enough to be
    merged: by an identifier they share, or by a title too long to be anybody
    else's in years that agree."""
    if (one.doi and one.doi == other.doi) or (
            one.arxiv and one.arxiv == other.arxiv):
        return papers.same_title(one.title, other.title)
    years = [papers.year_of(one.date), papers.year_of(other.date)]
    return (len(papers.folded(other.title)) >= 20
            and (not all(years) or abs(int(years[0]) - int(years[1])) <= 2)
            and bool({one.item_type, other.item_type}
                     & {"preprint", "document"}
                     or one.item_type == other.item_type))


def pdfs_under(root: str) -> list[str]:
    found = []
    for parent, folders, names in os.walk(root):
        folders[:] = sorted(name for name in folders
                            if not name.startswith("."))
        found += [os.path.join(parent, name) for name in sorted(names)
                  if name.lower().endswith(".pdf")
                  and not name.startswith(".")]
    return found


def _phases(text: str) -> list[str]:
    """The phases ``-O`` names, or a :class:`clioptions.UsageError`."""
    wanted = [name.strip() for name in text.split(",") if name.strip()]
    if wanted == ["all"]:
        return list(PHASES)
    for name in wanted:
        if name not in PHASES:
            raise clioptions.UsageError(
                "-O takes %s or all, not \"%s\"." % (", ".join(PHASES), name))
    if not wanted:
        raise clioptions.UsageError("-O names no phase.")
    return wanted


def main(argv: list, program: str = "ingest-papers",
         script_dir: str = "") -> int:
    declaration = spec(program)
    try:
        result = clioptions.parse(declaration, argv)
        clioptions.settle_verbosity(result)
        only = "O" in result.given
        raw_phases = result.values["onlyPhases"] or ""
        phases = _phases(raw_phases) if only else []
        if only and "folders" in phases and not runcontext.get(
                runcontext.AI_VARIABLE):
            if raw_phases.strip().lower() == "all":
                phases = [name for name in phases if name != "folders"]
            else:
                raise clioptions.UsageError("The folders phase needs -A.")
        for letter, wants_phases in (("w", True), ("p", False), ("c", False),
                                     ("d", False)):
            if letter in result.given and only != wants_phases:
                raise clioptions.UsageError("-%s goes %s -O." % (
                    letter, "with" if wants_phases else "without"))
        discover_n = 0
        if "d" in result.given:
            raw_discover = (result.values["discover"] or "").strip()
            if not raw_discover.isdigit() or int(raw_discover) < 1:
                raise clioptions.UsageError(
                    '-d takes a positive whole number, not "%s".'
                    % raw_discover)
            discover_n = int(raw_discover)
    except clioptions.HelpRequested:
        sys.stdout.write(clioptions.help_text(declaration))
        return 0
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    if len(result.positionals) != (0 if only else 1):
        sys.stdout.write(clioptions.no_args_text(declaration))
        return 1
    in_path = "" if only else result.positionals[0].rstrip("/") or "/"
    if in_path and not os.path.isdir(in_path):
        clioptions.refuse_missing_dir(declaration, in_path)
        return 1
    problem = papers.pattern_problem(settings.value(papers.NAME_VARIABLE))
    if problem:
        runlog.error("The %s setting cannot name a file: %s. Nothing was "
                     "changed." % (papers.NAME_VARIABLE, problem))
        return 1
    writing = "w" in result.given if only else "p" not in result.given
    script_dir = script_dir or commands.script_dir()

    paths = pdfs_under(in_path) if in_path else []
    if in_path and not paths and not discover_n:
        return safety.fail_no_relevant_input(in_path, "papers (pdf)")
    if tooldeps.require_tools(program, ["pdfinfo", "pdftotext", "pdfimages",
                                        "curl"]):
        return 1

    scratch = ""
    try:
        ramscratch.init_ram_base()
        scratch, status = ramscratch.ram_scratch_dir("ingestPapers")
        if status != 0 or not scratch:
            sys.stderr.write("\nError: no scratch directory could be made for "
                             "this run.\nNothing was changed.\n")
            return 1
        ramscratch.add_exit_cleanup([scratch])
        safety.init_abort_flag(os.path.join(scratch, "abortRequested"))
        safety.trap_run_abort()

        store = zotero.connect(runlog.log, writing)
        library = store.load()
        runlog.log("%s: %d item(s)" % (store.name, len(library.items)))
        # Asked before the lookups, not after: a run is not to spend an hour
        # on answers it then cannot write down.
        why = store.writable() if writing else ""
        if why:
            runlog.error("%s. Nothing was changed." % why)
            return 1
        sources = papersources.Sources(
            os.path.join(script_dir, "data", "paperlookup"), runlog.log
        ) if papersources.enabled() else None
        if sources is None and set(phases) & {"metadata", "published"}:
            runlog.error("The metadata and published phases need the "
                         "paperLookup setting on.")
            return 1
        if sources is None and discover_n:
            runlog.error("Discovering papers (-d) needs the "
                         "paperLookup setting on.")
            return 1
        collection = (result.values["collection"]
                      or settings.value(COLLECTION_VARIABLE))
        run = Run(store, library, sources, scratch, writing=writing,
                  every_pdf="a" in result.given, collection=collection)
        models = llmroster.run_models((llmroster.PAPER_READ,
                                      llmroster.PAPER_IDENTIFY,
                                      llmroster.PAPER_COLLECTION,
                                      llmroster.PAPER_DATE))
        with llmclient.held_for_run(models, os.path.join(scratch, "llmSlots"),
                                    runlog.log):
            if only:
                for name in phases:
                    run.phase(name)
            else:
                if discover_n and sources is not None:
                    candidates = papergraph.discover(
                        library, sources, discover_n,
                        collection=collection, log=runlog.log)
                    picked = papergraph.download(
                        candidates, in_path, sources, discover_n,
                        writing=writing, log=runlog.log)
                    for candidate, dest in picked:
                        run.report.downloaded.append(
                            "%s (%s)" % (os.path.basename(dest),
                                         candidate.reason()))
                    if writing:
                        paths = pdfs_under(in_path)
                if paths:
                    run.ingest(in_path, paths)
                elif discover_n and writing:
                    runlog.log("No open-access papers were downloaded and "
                               "%s has no PDFs to ingest." % in_path)
        run.report.say(not writing)
        store.close()
        return 1 if run.report.failed else 0
    except ZoteroError as error:
        runlog.error("%s." % str(error).rstrip("."))
        return 1
    finally:
        ramscratch.run_exit_cleanup()


def cli(argv: list | None = None) -> int:
    settings.load()
    runlog.start_run(argv)
    if tooldeps.require_declared_packages(
            commands.program_name(__spec__.name)):
        return 1
    if argv is None:
        argv = sys.argv[1:]
    return main(argv, program=commands.program_name(__spec__.name),
                script_dir=commands.script_dir())


if __name__ == "__main__":
    sys.exit(cli())
