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
  naturally fits into, from the folder structure and what is already in them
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
   [models](../models.md));
5. with `-A`, a model that can **search the web** is asked
   (`paper-identify`), for at most twice `llmItemSeconds` a paper.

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
rest of the run, and one that says for how long is left alone by every other run
too. Google Scholar is not asked: it forbids it.

Unmatched PDFs can be resolved on a rerun with `-i <file>`: the run writes
still-unmatched PDFs to `<file>` as `path<TAB><TAB>reason`, and on the next run
reads any DOI, arXiv ID or PMID you filled into the middle column. With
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
| `ocr` | runs `ocrmypdf` on scanned PDFs without a text layer and replaces them (keeping annotated scans beside the new file) |
| `retracted` | checks items with identifiers for retractions and tags retracted items `retracted` |
| `tags` | adds subject tags from OpenAlex and Crossref as automatic Zotero tags |

A document that cites a merged item keeps working: the item that stays records
which one it replaced, as Zotero's own merge does.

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
