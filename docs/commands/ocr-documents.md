# `ocr-documents`

Makes scanned documents searchable - or, with `-f`, recreates them as LaTeX
projects, HTML pages or EPUB 3 books, with the drawings redrawn in TikZ if you
like. With `-O ads` it only takes the advertisement pages out of PDFs.

    ocr-documents [options] <input> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | a folder tree of PDFs, DjVu files (`.djvu`, `.djv`), folders of page images, and archives of page images, PDFs or DjVu files; or a single PDF, DjVu or archive |
| **Writes** | under `<outputDir>` in the same sub-folders: `<name>.pdf` (or `<name>.djvu` with `-f djvu`) with a text layer, and for recreated forms (`-f tex`, `-f html` or `-f epub`) a folder `<name>/` with a LaTeX project and its PDF, an `index.html` page, or a `<name>.epub` book |
| **Input** | never modified |
| **Reruns** | a document already in the output is skipped (`-R output` makes it again) |
| **Network** | none without `-A`; with it, the language model's server, wherever the settings point: on this machine or a hosted API |

## What counts as a document

| In the input | In the output |
| --- | --- |
| `a/report.pdf` | `a/report.pdf` |
| `a/manual.djvu` | `a/manual.pdf` |
| `a/letter/` with images in it | `a/letter.pdf`, one page an image |
| `a/book.zip` of images | `a/book.pdf` |
| `a/box.zip` with one PDF or DjVu | `a/box.pdf` |
| `a/box.zip` with several PDFs or DjVu files | `a/box/<name>.pdf` each |

With `-f djvu` each `.pdf` on the right is `.djvu`, and with a recreated form
(`-f tex`, `-f html` or `-f epub`) it is a folder of that name; a
comma-separated mix such as `-f pdf,djvu` or `-f djvu,epub` writes all of
them. Images lying in
`<input>` itself make one document with that folder's name. Pages are put in the
order of their numbers, `page 2` before `page 10`. Where two documents would get
the same name, the second is called `<name>-2`.

Archives are `.zip`, `.rar`, `.7z`, `.tar` and its compressed kinds, and the
comic book names for them. Images go into the PDF without being compressed
again where PDF can hold them as they are, such as JPEG. DjVu inputs are
decoded with `ddjvu` (`djvulibre-bin`) into a PDF of their page images before
the scan-preparation, OCR or recreation steps run.

## Searchable PDFs and DjVu (`-f pdf`, `-f djvu`)

The text is laid over the pages unseen, each word where it is printed. The
engines, the bookmarks, links and tags, and how the page images are stored are
those of `ingest-papers -O ocr`, with the same settings (`pdfOcrEngines`,
`pdfOcrLanguages`, `pdfOcrExtras`, `pdfOcrPictures`):
[Searchable scans](ingest-papers.md#searchable-scans--o-ocr) has them, with what
each engine gets wrong and how small each storage is.

A PDF that has its text already, or a digital signature, which any change would
break, is copied as it is - but for the pictures of an unsigned one that are over
the [limit](#limiting-the-resolution--m).

With `-f djvu` each finished document is encoded as a bundled DjVu with
`pdf2djvu` (without needing `-A` or a TeX):

- The invisible text layer, bookmarks, links, page numbers, `-c` crop and `-m`
  resolution limit are carried over into the DjVu.
- When only `djvu` is asked for (not `pdf` alongside it), PDF-only steps
  (`pdfOcrPictures` image recompression, PDF/UA structure tags and PDF/A
  `verapdf` checks) are skipped because DjVu encodes the pages with its own
  compression.
- A PDF that already has its text is still converted to DjVu rather than copied
  as a PDF.
- Combine with other forms as needed, e.g. `-f pdf,djvu` or `-A -f djvu,epub`.

### Your own bookmarks (`-P`)

With `-A`, `-P "<text>"` says which headings become bookmarks, and on which level:
"only chapters", "nothing below section 2.1". A model goes through the finished list
with it, those the printed table of contents lists included, which takes a request of a
few seconds more per document.

- A heading without a bookmark is still marked as a heading for screen readers.
- It takes out bookmarks and moves them to another level. It cannot add one for a line
  that was not taken for a heading.
- Bookmarks a PDF has already stay as they are.

## Specks

Before a document is read, the dust and specks on its scanned pages are covered
with the colour of the paper around them. The run says how many:
`212 speck(s) removed from 3 page(s)`, and `-v` says it page by page.

- **No pixel changes.** Small patches are drawn over the scan's picture, which
  stays in the file as it was. So this is no way to black something out either.
- **Tiny specks** go wherever they lie; beside print only on a dusty page, as
  elsewhere they are the dots of thin letters and crumbs of broken ones.
- **Larger ones**, up to the size of a letter, go only where there is no print
  nearby, and only on a page with five or more of them.
- **What stays** is whatever is arranged as print is: faint lines, dotted
  leaders, an ellipsis, a stamp, the pieces of a minus or a fraction's bar. On a
  scan in greys or colour, so does what belongs to a longer faint stroke, such
  as pencil or an engraving's hatching.
- **Tesseract guards the words.** Each page with specks is read before and
  after. Specks on a word that is read worse without them stay, and all of them
  do where the page as a whole is.
- Left alone are very dark sheets, pages full of screened photos, black edges,
  hairs and smudges, and what the other steps leave alone: pages that have their
  text already, pages with notes, links or form fields laid over them, and a
  signed PDF.

A single dot in pencil or beside handwriting can be taken for a speck. It takes
10 to 25 seconds of one core a page and needs ImageMagick.
`documentScanPrep="split straighten"` switches it off. `ingest-papers` does not
clean unless `paperScanPrep` says so.

## Two pages on one sheet

A scan of an open book has two pages on each sheet. Before a document is read,
for a searchable PDF as for a recreated form, such sheets become two pages
each, the left one first - or the right one, where the PDF says it is read
from right to left. The run says how many: `35 sheet(s) split into 70 pages`.

A sheet is wider than high and has a band without print near its middle. That
is true of some landscape pages too, so it is split only where

- the fold between the pages shows in the same place on several sheets,
- page numbers that follow one another are printed on both sides, or
- under `-A`, a vision model says so, if neither of these tells (the
  `scan-sheets` task in [language models](../models.md)).

Once that is known, the document's sheets of the same shape with a blank side
are split too. **What is not sure stays whole**, and `-v` says how many could
have been two pages.

- **No pixel changes** and the picture is stored once: each page shows its half
  of it. The other half is hidden, but still in the file.
- Bookmarks and links lead to the half they led to. Both pages keep the label
  their sheet had.
- Pages with notes, links or form fields laid over them, and tagged ones, are
  not split. Neither is an open book photographed at an angle, whose fold is
  not upright.
- The cut is upright too, so print that comes close to a leaning fold can lose
  a letter to the other page.

It needs ImageMagick. `documentScanPrep="clean straighten"` switches it off.
`ingest-papers` does not split unless `paperScanPrep` says so.

## Crooked pages

Before a document is read, and after its sheets were split, its crooked pages
are turned straight. The run says how many: `3 page(s) straightened`.

- **No pixel changes.** The page is told to draw its picture at an angle, so the
  picture is not coded again and the file grows by a few hundred bytes a page.
  The page keeps its size. The corners that come free get the colour of its edge, and what the turn
  moves past the edge of the page is hidden, though still in the file.
- **What is turned** leans by 0.3 to 10 degrees, all over the page, has print
  on it that tesseract can tell the right way up of (its `osd` data), and
  measures straighter afterwards.
- **What stays as it is:** drawings, pencil notes and nearly empty pages, a
  straight page with a crooked stamp, two facing pages that lean differently and
  were not split, pages that have their text already, pages with notes, links or
  form fields laid over them, and a signed PDF. Handwriting in even lines can be
  turned as print is.
- A page with little or faint print can stay crooked, as tesseract is not sure
  of it. Lines that curve, as in a thick book, are not made straight; the page
  is turned to suit most of them.

It adds one to two seconds of one core a page, and needs ImageMagick.
`documentScanPrep="clean split"` switches it off, and `none` all three.

## Cropping to the print (`-c`)

`-c` hides the paper around the print, so that the pages of a document show the
same, tight area. It is off by default; `crop` in `documentScanPrep` makes it
standing, as in `documentScanPrep="clean split straighten crop"`.

**What is hidden is still in the file.** Only the page's visible part is set, so
no pixel changes, the file gets no smaller, and anyone can bring the margins
back. It is no way to black out a name or a note.

- **One size.** Upright pages get one size and landscape pages another, with 5 mm
  of paper around the print. A page is shown where most have their print, and
  moved only as far as its own needs. One with more on it is larger, and the run
  names it, as it does empty pages, which are kept.
- **What is cut** at the edges: plain paper, a black edge of up to 8 % of the
  page, and punch holes.
- **What stays in view:** every word that was read, and any other ink, as it could
  be a note by hand. Not counted are a letter or two read into a black edge or
  a hole. So a stamp, a smudge or a staple near the edge can keep a
  page, or all of them, from getting smaller. A mark by hand that touches a black
  edge can be taken for part of it.
- **Left as they are:** pages that have their text already, a signed PDF, and
  pages with a note, link or form field outside the area.

It needs ImageMagick. `-c` is refused where no scan form (`pdf`, `djvu`) is
asked for, as a recreated form has no margins; `ingest-papers` does not crop.

## Limiting the resolution (`-m`)

Scans finer than 300 dpi are scaled down to that, and none is ever scaled up.
`-m` sets another limit: a page's height (`2960h`, or `2960`), its width
(`2000w`), a resolution (`200dpi`) or `none`, as
[`convert-images`](convert-images.md#limiting-the-size--m) takes them. Without it
the `documentMaxResolution` setting applies, shipped as `300dpi`. An A4 page is
3508 pixels high at 300 dpi, 2339 at 200 and 1754 at 150.

- **The text is read first**, at full resolution, so a low limit does not make
  the OCR worse.
- **A picture that fills only part of a page** is held to the same resolution
  as one that fills it. So is one in a PDF that has its text already;
  only a signed PDF is still copied as it is.
- Black and white stays black and white, and what was a JPEG is coded as a JPEG
  again, before `pdfOcrPictures` has its say. A picture with parts masked out
  is left as it is.
- With a recreated form it is the figures cut out of the scan that are
  limited; they are cut at 300 dpi at most in any case.

Documents already in the output are skipped with another `-m` too;
`-R output` makes them again. Each takes the place of the old one once it is
complete, and one that fails leaves the old one there. A run that was stopped
goes on where it was when it is started again with the same options
([more on `-R`](generate-chapters.md#making-them-again--r)).

## Ad-page check

Under `-A`, when a vision model is configured and `documentAdsLlm` is on (the
`document-ads` task in [language models](../models.md), needing `vision` and
leaning `light`), every multi-page document's pages are checked in reading order
in batches of up to `documentAdsBatch` pages before OCR or LaTeX recreation. That
is after [two pages on one sheet](#two-pages-on-one-sheet) were split, so an ad
that faces a page of the document can go without it:

- Each batch is shown to the model as small rendered JPEGs (up to 1024×1024)
  alongside the 1-based page range out of the document's total page count.
- Only an explicit, high-confidence `ad` verdict drops a page; `book`,
  `unsure`, medium/low confidence, unreadable JSON, an unrenderable image, or
  any model error always keeps it. A page whose verdict cannot be read is asked
  about again alone, and then of the next model.
- A page image named `cover` stays, whatever the model takes it for.
- A page is an ad only as a whole: one that is part article, part advertisement
  stays, and so do the product pages of a catalogue or brochure.
- Single-page documents, digitally signed PDFs, and any document where more than
  half of the pages are flagged as ads are left untouched.
- A PDF that cannot be opened, or with a page that cannot be drawn, is not
  checked and keeps all its pages. The run says so and goes on.
- Confirmed ad pages are removed with `qpdf` while preserving the rest of the
  PDF. What pointed at them goes too: links, bookmarks, and tags. A
  bookmark over others that stay leads to the first of those. A PDF that says it
  keeps to PDF/A or PDF/UA goes on saying so only if `veraPDF` finds that it
  still does.
- An ad that shared its sheet with a page that stays is hidden, but still in the
  file with the rest of the sheet's picture.
- Set `documentAdsLlm=off` to skip the check.

`-P "<text>"` says in your own words what is an ad and what is not, as in "keep the
price list at the end"
([what `-P` does and does not do](../models.md#your-own-instructions--p)). It can keep
any page, and loses only what it names as unwanted itself. The rules above stay.
The same text can also speak of [bookmarks](#your-own-bookmarks--p) and of
[LaTeX](#your-own-latex--p).

## Only the ad pages (`-O ads`)

    ocr-documents -A -O ads <input> <outputDir>

Writes every PDF without its ad pages and **changes nothing else**: no text is
added, no picture is scaled or coded again. It takes any PDF, not only scans, and
also those `ocr-documents` made earlier, which stay searchable. The check is the
one above.

| A PDF | What becomes of it |
| --- | --- |
| with ad pages | written without them; the run names them by their numbers in the input |
| without any | copied as it is, so the output is complete |
| with a digital signature | copied as it is, and named as signed |
| that could not be checked: it needs a password, a page cannot be drawn, no model answered | **not written**, and the run ends with an error |

- The input stays as it is, so a wrongly dropped page is still there.
- A page no model gave a readable verdict on is kept and named.
- A sheet with two pages stays whole, so it goes only if both are ads.
- Page images and DjVu files are left out, with a line that says how many documents they are.
- Needs `-A` and a vision model. With `documentAdsLlm=off` it does nothing.
- Cannot be combined with `-f`, `-t`, `-m` or `-c`.
- Needs only `pdfinfo`, `pdftoppm` and `qpdf`, and what unpacks an archive.
- A PDF already in the output is skipped, also one a run without `-O` made.

## Recreated documents (`-f`)

Needs `-A` with a vision model, and a TeX. Each document becomes a folder, and
what is in it is what `-f` names:

| `-f` | Written |
| --- | --- |
| `pdf` (the default without `-f`) | `<name>.pdf`, searchable PDF |
| `djvu` | `<name>.djvu`, searchable DjVu (no `-A` or TeX needed) |
| `tex` (or `latex`) | `<name>/` with the LaTeX project below, and its typeset PDF |
| `html` | `<name>/index.html`: the document as one HTML page, the formulas as MathML |
| `epub` | `<name>/<name>.epub`: an EPUB 3 book, the formulas MathML natively |
| any mix, comma-separated | all of them, beside each other |

    ocr-documents -A -f tex,html,epub scans/ out/

`latex` is another name for `tex`: the two together ask for one project, not
two, and `-t` is content with either.

A rerun skips a document only where every form asked for is there.

### The LaTeX project

| File | Holds |
| --- | --- |
| `main.tex` | the document, or a book's front matter and its chapters' `\include`s |
| `preamble.tex` | class, fonts and packages |
| `chapters/` | a book's chapters, a file each |
| `figures/` | the figures cut out of the scan, and with `-t` the drawings as `.tex` |
| `main.pdf` | the document, typeset |
| `.latexmkrc` | the engine it was made with, so `latexmk` in the folder builds it again |

Text, formulas, tables, lists, footnotes, theorems, references and the
bibliography are source you can edit. A book has a file for each
chapter; which headings are chapters is settled over the whole book, by its
printed contents where it has them. Headings, figures and equations keep the
numbers that are printed, and references to them are links. Running heads and
page numbers are left out. The look is plain and current: New Computer Modern,
microtype, booktabs, tables and figures where LaTeX puts them best, at 10 pt
(`latexFontSize` sets another size, 8 to 14) on A4 (`latexPaper` sets another
paper, or `scan` for the scan's own). It is the document's content again, not
its page layout: line and page breaks differ.

### Your own LaTeX (`-P`)

`-P "<text>"` says how the source is written: "vectors with \vec, theorems without
their number". It cannot leave out text, as the check below asks again for what is
missing, and only the packages the project loads can be used. The preamble, the paper
and the drawings of `-t` are not its to say.

### How it is checked

A model that reads a page can skip a paragraph, and it does so without saying.
So nothing is taken on trust:

- **Against tesseract.** Lines tesseract read on the page that are not in the
  model's answer are named to the model, and the page is asked for again.
- **Against LaTeX.** Every page is typeset alone. What LaTeX stops at goes back
  to the model, a paragraph at a time. What cannot be put right stands in the
  document as source text, and the run says how many such passages there are.
- **Figures** are cut where their ink ends, not where the model said, and
  lines of the page's text beside or over one are left out. They are as wide as
  in the scan, also on larger paper, and never wider or higher than the page holds.

A page no model could read is given tesseract's text, and the run names it.

Proofread what matters: these checks find what is missing or broken, not a
wrong digit in a formula. A second reading by the model was tried and changed
nothing for the better.

### Drawings in TikZ (`-t`)

Each drawing, diagram or plot is also redrawn as TikZ, typeset, and laid over
the scan. The model is shown both and corrects what differs, in up to three
attempts. A drawing is used only where it overlaps the scan well and the model
finds it right; photographs and the rest stay pictures. The picture of a
redrawn one stays in `figures/`, so you can compare them or go back to it.

Expect about half of the drawings to come out with a 35B model (48 of 115 in a
book on mechanics, 15 of 27 in papers): simple diagrams and graphs do, dense or
hand-drawn ones do not. It is also the slow part: that book, 131 pages, took 13
minutes with `-t` and under 4 without.

### Which TeX

`ocr-documents` discovers local TeX installations across a fallback ladder
(upstream TeX Live `/usr/local/texlive/<year>/bin/*` newest year first,
MacTeX `/Library/TeX/texbin`, MiKTeX, TinyTeX, Homebrew, Cargo, `/usr/local/bin`,
`/usr/bin`, plus `PATH`), preferring the fullest local installation (such as
TeX Live full, checked via sibling `kpsewhich` package coverage) over minimal
builds or Tectonic. For each engine, the first installation that typesets a
test page with all that is needed is used:

| Order | Engine | Fonts |
| --- | --- | --- |
| 1 | `lualatex` | New Computer Modern, else Latin Modern (OpenType) |
| 2 | `xelatex` | the same |
| 3 | `tectonic`, which downloads the packages it needs from the internet on its own | the same |
| 4 | `pdflatex` | Latin Modern (Type 1); European scripts only |

The `latexEngines` setting names others or another order, `latexLadder`
customises the searched directories, and `latexOverride` pins a single engine
binary. What the document says never starts a program or writes outside its
folder. [Requirements](../requirements.md#a-tex-for-ocr-documents) says what to
install.

### Domain packages and modern LaTeX steering

Before transcribing every page, `ocr-documents` samples representative pages
and combines programmatic detection (for clear signals such as chemical
formulas, SI units, code listings, or pseudocode) with a lightweight AI
planning pass to choose modern domain packages (such as `mhchem`, `siunitx`,
`listings`, `algpseudocode`, `tcolorbox`, `csquotes`, `braket`, `cancel`,
`chemfig`, `tikz-cd`, `circuitikz`, `linguex`, `longtable`, `threeparttable`)
and document-specific LaTeX conventions. Unsafe shell-escape or file-I/O
packages (such as `minted` or `pythontex`) and obsolete packages (such as
`physics` or `subfigure`) are rejected automatically, and every chosen package
is verified against the selected TeX installation before transcription starts
so missing packages degrade cleanly.

When `html` or `epub` is requested alongside or instead of `tex`, print-only
packages are toned down automatically: HTML/EPUB-only runs exclude print-only
diagram packages, and semantic packages (`mhchem`, `siunitx`, `csquotes`,
`listings`, `algpseudocode`, `tcolorbox`, `braket`, `cancel`, `threeparttable`,
`longtable`) are lowered into clean HTML5, EPUB 3 XHTML, and MathML Core with
hardcoded print colors toned down for dark-mode and e-ink readers.

### Which model, and how fast

One page goes into a request, and as many requests run at once as the model
takes (`llmJobs`, or `jobs` in the roster). That holds whatever the model's
window: several pages to a request were no more exact, half as fast, and pages
went missing. Several documents are worked on at once, one for every two
requests and eight at most. Measured on a local 35B-A3B model on an RTX 5090,
with short papers:

| Requests at once | Pages a minute, reading alone |
| --- | --- |
| 1 | 48 |
| 4 | 137 |
| 8 | 202 |
| 16 | 272 |

With the checks, the figures and the typesetting, 81 pages in papers of mostly
eight took 1½ minutes at 16 requests, eight papers at once. So set `jobs` to
what your server does best; it is the one number that matters here.

Pages are read without reasoning (the `document-latex` task), which the model
must be able to switch off or it is slow. Drawings take a low effort
(`document-tikz`): without it 6 of 27 came out, with it 15.

### The HTML page and the EPUB 3 book

The page carries its pictures folded into itself, as base64 data, so that
`index.html` travels and opens as the one file it is; the book holds them
as files of its own under `OEBPS/figures`. Formulas stand as MathML with
their TeX held in an `<annotation>` inside a `<semantics>`, the way
arXiv's papers carry theirs: readers that know MathML show the formula,
readers that do not still have its source, and assistive technology finds
both where the specification tells it to look.

The page and the book are the one source rendered instead of typeset:

- **The formulas are MathML**, with the TeX they were made from inside each
  one as an annotation - how arXiv carries its own HTML papers. Every browser
  and reading system holding MathML Core (all of them since 2023) shows them
  as mathematics: navigable, reflowing, searchable, and never a picture. No
  script runs and nothing is fetched, and there is nothing new to install -
  an EPUB being a zip of XHTML.
- **EPUB 3, and not 2**, because 3 is the version whose content documents may
  hold MathML natively, and whose navigation document readers open as the
  table of contents. The book is one file per chapter, so a reader turns by
  chapter and the navigation leads to each.
- Figures are the pictures cut out of the scan, at the width the scan gave
  them. In these two forms every drawing stands as its picture, redrawn in
  TikZ or not: the TikZ lives in the LaTeX project.
- Headings keep the numbers that are printed; the contents stand where the
  document prints them and lead to each heading; references to figures,
  tables, equations and bibliography entries lead too, across the chapters of
  a book; footnotes gather at the end of each chapter of a book, or of the
  page. "Contents", "Proof", "Figure" and the like are in the document's
  language where one is known, English otherwise.
- A TeX is still needed for these forms alone: every page is typeset once to
  check what the model wrote, as [above](#how-it-is-checked) says of the
  project, and what cannot be put right stands as source here as there. `-P`
  says how the source is written, for all three forms alike.

---

**Options:** `ocr-documents -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
