# `ingest-papers`

Ingests a folder of PDFs into your Zotero library: each paper under a full
record, its PDF named one way, and none of them twice.

    ingest-papers [options] <input>...
    ingest-papers -O <phases> [-w] [options]

| At a glance | |
| --- | --- |
| **Takes** | one or more folders of PDFs (sub-folders included) or `.bib`/`.ris`/`.txt` reference lists; or, with `-O`, the library as it is |
| **Writes** | items and PDFs in your Zotero library |
| **Input** | never modified, unless `-d` downloads new PDFs into it or `-m` moves used PDFs out |
| **Reruns** | a PDF whose paper the library has is listed as not used |
| **Network** | yes: the catalogues below, and with `-A` language models ([what is sent](../file-safety.md#what-leaves-the-machine)) |

Start with `-p`, which looks everything up and changes nothing.

## Default behavior

With no options, a run:

- **recognises each PDF** and looks its record up ([below](#how-a-pdf-is-recognised))
- **adds** each paper the library does not have, under the published version's
  record where its preprint has since come out; the arXiv number stays in Extra.
  With `-A`, where the library already has collections, a language model
  (`paper-collection`) also files each new paper into the collection(s) it
  naturally fits into, from the folder structure and what is already in them;
  `-P` [says more](#your-own-instructions--p)
- **replaces a PDF the library has** only with a [better one](#which-pdf-is-better)
- leaves out what does not read like a paper - an invoice, a letter - without
  looking it up (`-a` takes every PDF for one)
- ends with lists of what was added, given a better PDF, **not used because it
  was already there**, not identified, and retracted

## How a PDF is recognised

Each step is tried only where the one before found nothing:

1. the arXiv number stamped on its first page or in its file name, and the DOIs
   in its metadata and printed on its opening pages;
2. its title - the stated one if the page carries it, then the largest print
   on the first page and the lines it starts with - searched for in the catalogues;
3. a scan without text - or a PDF whose text is garbled, as many from old
   PostScript are - is read with OCR (tesseract, where it is installed) and
   goes through steps 1 and 2 again;
4. with `-A`, a **vision model** is shown the first two pages and copies the
   title and the authors off them, which go through step 2 (`paper-read`, see
   [models](../models.md)) - unless the PDF's metadata names a title and an
   author that its opening pages carry too;
5. with `-A`, a model that can **search the web** is asked
   (`paper-identify`), for at most twice `llmItemSeconds` a paper. It starts
   from what the PDFs say about where the paper is from.

Papers put out together cite each other, so a PDF no catalogue knows is looked
for among the **links in the other PDFs of the run**: one with the paper's title
in it is taken for its address. Step 5 starts there; without `-A` the address is
listed with the PDF. Where no PDF links to it, step 5 is told the places the PDF
itself links to most.

On a terminal, a status row counts each step over the PDFs it takes -
`Reading scans 3/6` - and the lookups and model questions of `-O` the same way.

Whatever a step finds is believed only if **the PDF's own opening pages carry
that title and one of the first authors**, and a later reprint is not taken for
the original. A record only a model found is worth a look: it says what the
model read on the web, and no catalogue backs it. A wrong DOI in a file's
metadata, or a DOI the paper merely cites, gets it nowhere.

The catalogues are arXiv, Crossref, DataCite, OpenAlex, Europe PMC (for PubMed
IDs) and Unpaywall (for open-access PDFs when `paperContactEmail` is set), plus
Semantic Scholar once `semanticScholarApiKey` is set. Each is asked at the pace
it allows, across every run on the machine, and while one has to rest the next
is asked. Answers, a model's included, are kept for 30 days in the [data
directory](../../README.md): a run after a `-p` asks next to nothing and does
what the preview showed. A catalogue that keeps refusing is left alone for the
rest of the run, and one that asks for fewer requests is left alone by every
other run too: for as long as it says, and longer each time it asks again. Google Scholar is not asked: it forbids it.

Unmatched PDFs can be resolved on a rerun with `-i <file>`: the run writes
still-unmatched PDFs to `<file>` as `path<TAB><TAB>reason`, and on the next run
reads any DOI, arXiv ID, PMID or web address you filled into the middle column.
An address found among the links is filled in for you.
What you filled in stays in the file. A web address is for a paper no catalogue
has, such as a preprint only on its authors' site: with `-A`, step 5 starts at
that page instead of searching for one, and what it finds has to be on the PDF's
opening pages like any other record. With
`-m <dir>`, PDFs that were added, improved or already in the library are moved
into `<dir>` while unmatched ones stay behind. `-j <jobs>` caps how many PDFs
are read and looked up in parallel.

## Which PDF is better

1. A **newer revision**: arXiv's v3 over v2, the published version over the
   preprint before it, and a preprint revised after publication over that.
2. Of one revision, a **digital** file over a **scan with OCR** over a
   **scan without**.

The PDF it replaces goes to Zotero's trash. One with **annotations is always
kept**, beside the new one. Where an item has several PDFs, none is trashed.

## Names and dates

| | |
| --- | --- |
| PDF | `Authors - Title (Year).pdf`, or what the `paperFileName` setting says |
| authors | `Voss`, `Voss and Tam`, `Voss et al.` |
| title | without its subtitle, cut at 80 characters (`paperTitleLength`); what Android or Windows refuses in a name becomes a space |
| date | `2016-07-05`, `2016-07` or `2016`, as much as is known |

`paperFileName` is made of `{authors}`, `{author}` (the first one), `{title}`,
`{fulltitle}` (with its subtitle), `{year}` and `{date}`; a part in square
brackets is left out where a field in it is not known. It ships as
`[{authors} - ]{title}[ ({year})]`; `[{year} - ][{author} - ]{fulltitle}` gives
`2016 - Voss - Tides A Model.pdf`. After a change, `-O names -w` renames the
PDFs already in the library.

A date that could be read two ways (`03/04/2016`) is left as it is.

A record built from a model's reading of an unidentified paper keeps the
fullest date the paper itself states: a day printed on its opening pages is
kept even where the model answered a month only.

## Discovering related papers (`-d`)

With `-d <n>`, before ingesting `<inputDir>` the run looks up the citation graph
of your Zotero library (or of the `-c` collection and its subcollections, where
that collection already exists) in OpenAlex, ranks missing papers by how many
direct citation links they share with those seeds — both **prerequisites**
(cited by many of your papers) and **follow-ups** (citing many of them) — and
downloads up to `<n>` open-access PDFs into `<inputDir>`. It then runs the
normal ingest over `<inputDir>`, which may start empty.

Papers already in the library, retracted works, and links that do not return a
real PDF are skipped in favour of the next closest candidate. With `-p`, the
candidates that would be downloaded are listed without writing to `<inputDir>`
or Zotero.

## Working on the library itself (`-O`)

`-O` runs one or more phases over the papers already in the library, in the
order typed, or `all` of them. It **only prints what it would do** until `-w` is
given.

| Phase | Does |
| --- | --- |
| `identify` | gives a PDF that stands without a record its record and name, or puts it under the item it belongs to |
| `metadata` | fills in what an item lacks - abstract, DOI, date, journal; a field that says something is never changed |
| `published` | gives a preprint that has come out since the published record |
| `dates` | puts every date in the one format, then fills in missing dates, and after those fills in missing months and days on partial dates (from the catalogues first, then via a web-searching model under `-A` for what catalogues could not complete) |
| `duplicates` | merges the items of one paper into the fullest, with their collections, tags and notes, and trashes all but the best of their PDFs |
| `names` | names every PDF after its record; an item with several PDFs is left alone |
| `folders` | files unfiled items (items in no collection) into the existing collection(s) they naturally fit into, from the folder structure and what is already in them; needs `-A` (`paper-collection`), skipped by `-O all` without `-A` |
| `pdfs` | downloads open-access PDFs (arXiv, OpenAlex, Unpaywall) for items that have none |
| `ocr` | puts a [searchable text layer](#searchable-scans--o-ocr) into scanned PDFs without one and replaces them (keeping annotated scans beside the new file) |
| `retracted` | checks items with identifiers for retractions and tags retracted items `retracted` |
| `tags` | adds subject tags from OpenAlex and Crossref as automatic Zotero tags |

A document that cites a merged item keeps working: the item that stays records
which one it replaced, as Zotero's own merge does.

### Searchable scans (`-O ocr`)

A scan gets its text laid over its pages unseen, each word where it is
printed, so it can be searched, selected and copied from. Pages scanned
sideways or upside down are turned (this needs tesseract's `osd` data), and
[crooked ones](ocr-documents.md#crooked-pages) are turned straight where
ImageMagick is installed (`paperScanPrep=none` leaves them). Two facing pages on
one sheet stay so, as splitting changes the page numbers that notes and
citations refer to; `paperScanPrep="split straighten"`
[splits them](ocr-documents.md#two-pages-on-one-sheet). The word `clean` in it
[covers specks](ocr-documents.md#specks). Pages
that have text already are left alone, and so is a PDF with a digital
signature, which any change would break.
[`ocr-documents`](ocr-documents.md) does the same for scans outside Zotero.

Each engine is tried where it is ready, and one that fails or reads nothing
hands the PDF to the next:

| Order | Engine | Needs |
| --- | --- | --- |
| 1 | `vision`: tesseract finds the lines, a vision model reads them | `-A`, a vision model in the [model roster](../models.md) for the `pdf-ocr` task (local and cheap preferred, light lean), and `tesseract` |
| 2 | `paddle` (PP-OCR) on the GPU | `paddleocr` with a CUDA build of paddle, and 2 GiB free on the card |
| 3 | `tesseract` on the CPU | `tesseract`, with data for the languages: `apt install tesseract-ocr-deu` for German |
| 4 | `paddle` on the CPU, the GPU hidden from it | `paddleocr` |

A line the model gives no answer for, or an answer nothing like what tesseract
is sure of, keeps tesseract's text. `pdfOcrEngines` names other engines or
another order, `pdfOcrLanguages` the languages tesseract looks for. All of them
need `qpdf` 11 or newer and poppler-utils; the phase is skipped without them,
and without both `tesseract` and `paddleocr`.
[`ingest-movies`](ingest-movies.md) says how to install `paddleocr`.

Measured on a 16-page, 400 dpi German newsletter in two columns, with an RTX
5090; the letters wrong are of three pages transcribed by hand, in the finished
PDF, upper and lower case counted as the same:

| Engine | 16 pages | Letters wrong |
| --- | --- | --- |
| `vision`, a 35B-A3B model | 36 s with the server's start, 15 s of it reading | 0.3-0.4% |
| `paddle` on the GPU | 60 s | 0.4-0.6% |
| `paddle` on the CPU | about 20 s a page | as on the GPU |
| `tesseract` | 21 s | 1.1% |

One document says little about others: where paddle reads yours better, put it
first with `pdfOcrEngines=paddle,vision,tesseract`.

The copy also gets what a digital PDF has. `pdfOcrExtras` names the ones
wanted, or `none`:

| Extra | What it does |
| --- | --- |
| `bookmarks` | an outline for the reader's side panel: the printed table of contents, where there is one, with its parts, chapters and sections nested, and the headings it leaves out |
| `links` | a printed table of contents, DOIs, web and mail addresses can be clicked |
| `pagenumbers` | the reader shows the printed page numbers, so "go to page 117" finds it |
| `tags` | headings, paragraphs and figures are marked for screen readers, and running heads as decoration |
| `archive` | the PDF says it keeps to PDF/A-2b and PDF/UA-1, only where [`verapdf`](https://verapdf.org) is installed and confirms both; a publisher's cover page without its fonts is enough to fail |

An entry of the printed contents leads to the line its title stands on, in print
of any size. Where its page number was misread or its title was not found, it
leads to a page between the entries around it.

Under `-A` the model also picks the headings and describes the figures (the
`pdf-structure` task). In a document too long for one request, it then sees the
upper headings once more together, and puts those of one kind on one level. Without it, numbered, usual ("Abstract", "References")
and large-print headings are found by rule. veraPDF checks what a machine can;
whether the reading order and the descriptions make sense, it cannot.

`pdfOcrPictures` says how the page images are stored. Sizes are of the same 16
pages, 18.0 MB before:

| Value | What happens to a page image | 16 pages | Needs |
| --- | --- | --- | --- |
| `keep` | nothing | 18.0 MB | |
| `lossless` | every pixel the same: JBIG2 for black and white, JPEGs packed closer | 15.8 MB | `jbig2`, `jpegtran` |
| `jpeg2000` (default) | greys and colours as JPEG 2000, the same to the eye at reading size; black and white as `lossless` | 10.1 MB | `opj_compress` as well |
| `layers` | print as sharp JBIG2 over a background at a third of the resolution; photographs, and print on them, are blurred | 2.1 MB | `jbig2`, ImageMagick |

Most scanned papers are black and white, so they keep every pixel by default
too; 58 of them took a third less space that way (95 to 65 MB). An image that
would not get smaller, or whose tool is missing, stays as it is; without
`opj_compress`, `jpeg2000` does what `lossless` does.
JBIG2 is used without its symbol mode, which can swap one digit for another.

## Your own instructions (`-P`)

With `-A`, `-P "<text>"` says in your own words how you file papers and what you want
of a scan's bookmarks: "surveys go into Reading list only; no bookmarks below
chapters" ([what `-P` does and does not
do](../models.md#your-own-instructions--p)).

- **Collections:** it chooses among those the library has, for new papers and in the
  `folders` phase. None is made, and a paper that is in one already stays there. A
  paper is asked about again when the text changes.
- **Scans:** which headings become bookmarks, in the `ocr` phase
  ([more](ocr-documents.md#your-own-bookmarks--p)).

It is not used for finding out which paper a PDF is, for dates or for reading text.
With `-O`, `folders` or `ocr` has to be among the phases.

## How it reaches Zotero

A Zotero **running on this machine** is found and used, else its **database**
is opened:

| Zotero | Reading (`-p`, `-O`) | Writing |
| --- | --- | --- |
| 10 or later, running | yes | yes, through its local API: it asks once whether to allow this; pick *Always Allow* |
| 7 to 9, running | yes | no: close it first |
| closed | yes | yes, in the database |

Reading a running Zotero needs its local API switched on: Settings, Advanced,
"Allow other applications on this computer to communicate with Zotero".

Before a run's first change to the database it is **copied beside itself**, as
`zotero.sqlite.pre-ingest-papers-<time>`. The copies are as large as the
database and are never removed for you. A database of a version this command
does not know is refused. What was changed syncs as your own edits do, the next
time Zotero syncs.

## Settings

| Setting | What it is for |
| --- | --- |
| `zoteroDataDir` | the library's folder, where it is not the one Zotero's profile names |
| `zoteroUrl`, `zoteroApiKey` | the running Zotero's address, and a key to change it with |
| `zoteroCollection` | the collection new papers go into (`-c` for one run) |
| `paperFileName`, `paperTitleLength` | [how a PDF is named](#names-and-dates) |
| `pdfOcrEngines`, `pdfOcrLanguages` | [what reads a scan](#searchable-scans--o-ocr), and in which languages |
| `pdfOcrExtras`, `pdfOcrPictures` | [what else a scan gets](#searchable-scans--o-ocr), and how its page images are stored |
| `sitePacesTable` | a table of your own for how far apart each catalogue is asked |
| `paperLookup` | `off`: nothing is looked up online |
| `paperContactEmail` | an address sent with the lookups; unset, none is sent |
| `openAlexApiKey`, `semanticScholarApiKey` | free keys: more lookups a day, and one catalogue more |
| `paperReadLlm`, `paperIdentifyLlm`, `paperCollectionLlm`, `paperDateLlm` | `off`: `-A` skips showing pages to a vision model, searching the web to identify a PDF, filing new papers into existing collections, or searching the web for missing/partial dates |
| `paperCollectionBatch` | how many papers one `paper-collection` request files into Zotero collections at once |

---

**Options:** `ingest-papers -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
