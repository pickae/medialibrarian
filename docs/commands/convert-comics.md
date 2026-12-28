# `convert-comics`

Recompresses a tree of comic books — `.cbr`/`.cbz`/`.cb7`/`.cbt`/`.cba` archives, plain
`.rar`/`.zip`/`.7z`/`.tar`/`.ace` archives of page images, and PDFs that hold one large image
per page — into a tree of `.cbz` archives of AVIF pages.

    convert-comics [options] <inputDir> <outputDir>
    convert-comics -O <phases> [options] <input> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | a tree of `.cbr`/`.cbz`/`.cb7`/`.cbt`/`.cba` archives, `.rar`/`.zip`/`.7z`/`.tar`/`.ace` archives of page images, and comic PDFs |
| **Writes** | one `.cbz` per book in its mirrored parent folder: the same depth and roughly the same file count as the input, not one extra folder level per book |
| **Input** | renamed in place when an archive wears the extension of another - a zip called `.cbr` becomes `.cbz` (`-k input` keeps the name); duplicate files removed, empty folders pruned |
| **Reruns** | a `.cbz` left by an earlier run is skipped, so a grown library neither duplicates nor rewrites finished books (`-R output` converts them again) |
| **Network** | none, unless the run is given `-A` and a hosted vision model is configured for `comic-page-check` (`comicEmptyPageLlm=off`), `comic-ads` (`comicAdsLlm=off`), `comic-crop-review` (`comicCropReviewLlm=off`), borderline PDFs (`comicPdfLlm=off`) or the chapters of long books (`comicChapterLlm=off`; the last look at them, `comicContentsLlm=off`) |

## Default behavior

With no options, a run:

- writes pages as **AVIF** at quality 45, speed 4, colour at full resolution (4:4:4) (`-Q`, `-s`, `-u`)
- encodes greyscale pages as **monochrome** while keeping colour covers and inserts in colour (`-g auto`)
- **scales pages taller than 2960 px down** to that height (`-m`, or the `comicMaxResolution` setting: [below](#limiting-the-size--m))
- **trims light, plain margins off every page**, treating colours within 10% of the edge as margin (`-f`; the trim is what `-k` keeps in); dust specks in the margin are left out, so a speck does not hold the trim out on its side
- **drops blank pages** (what the trim ends with deciding, so `-k` keeps them in with it); when a vision model is configured, small pages under 40 KiB are judged by the model instead of the 10 KiB size-only rule ([below](#empty-page-check))
- under `-A`, **drops advertisement and promotional pages** — including series-overview grids of cover thumbnails and unofficial online distributor/scanlator pages — using a vision model with page-range and chapter-overlap context ([below](#ad-page-check)); `-k pages` keeps them in
- **repackages a book of mostly starved pages** instead of re-encoding it ([below](#starved-scans))
- takes a `.rar`, `.zip`, `.7z`, `.tar` or `.ace` that holds a comic's pages, and names and skips one that does not ([below](#plain-archives))
- inspects every PDF and skips one that is not a scanned comic ([below](#pdfs))
- under `-A`, finds the books or chapters of a book over 100 pages and writes them into its `.cbz` ([below](#chapters-of-long-books))

## Limiting the size (`-m`)

`-m` takes a page's height (`2960h`, or `2960`), its width (`2000w`), a resolution
(`300dpi`) or `none`, as [`convert-images`](convert-images.md#limiting-the-size--m)
does. Without it the `comicMaxResolution` setting applies, shipped as `2960h`. Pages
over it are scaled down, and none is scaled up.

A width holds a double page to the same as a single one, so it comes out half as
high; a height does not.

A PDF knows how large its paper is, so its pages are rendered at that resolution
at most. The pages of an archive count as an A4 sheet high, whatever resolution
their files name, as that is seldom the paper's: `300dpi` keeps them at 3507
pixels, and a double page as high as a single one.

## How a book is converted

1. Each book is extracted and flattened into a single folder of pages. A book
   is opened as what its contents are, not what its extension says, and **an
   archive under the wrong extension is renamed in the input** — a zip called
   `.cbr` becomes `.cbz`, a RAR called `.cbz` becomes `.cbr`. With `input` in
   `-k` the rename stays out: the book is opened by content either way, so it
   comes out the same under the name it was given. The `__MACOSX/`
   and `._` files a Mac leaves in an archive are not pages and are dropped. A
   book with a member that asks to write outside its own folder — spelled
   `/etc/…` or `../…`, or a link pointing out of the tree — is not unpacked at
   all.
2. The pages are converted to AVIF, trimmed on the sides, skipped if empty, and numbered `01`, `02`, … in their reading order - the natural order of their names, as comic readers sort them: `9` before `10`, upper and lower case alike, and a space before any letter. A page named as the front cover (`cover.jpg`, `front cover.jpg`) comes first (`-k` keeps the trim and the skipping in, so a kept page is the page it came in as).
3. The finished folder of pages is zipped back into one **stored** (level 0 —
   AVIF does not compress further) `.cbz` in its mirrored parent folder.

Pages and AVIFs are intermediate and never leave RAM: the `.cbz` files are the
only thing written to disk. Books are unpacked ahead only while the RAM scratch
has room, and systemd's limit on it counts: 80% of `/dev/shm` per user, however
much is reported free. A book there was no room to unpack whole is reported as
failed and not packaged, so the next run converts it. This does not cover PDFs:
`pdftoppm` does not say that it ran out of room.

### Following a run

The steps overlap, so each counts its books on its own:

| Line | Said |
| --- | --- |
| `[3/101] Unpacking: …` | when the book's unpacking starts, with the path it is going to |
| `[3/101] Crops reviewed: …` | when the model has looked at its crops (`-A`, [below](#crop-review)) |
| `[3/101] Encoded: …` | when its last page is encoded |
| `Looking for chapters (312 pages): …` | when the chapter search of a long book starts (`-A`, [below](#chapters-of-long-books)); not counted, since most books have none |
| `[3/101] Packaged: …` | when its `.cbz` is written |

A book that fails, or that is repackaged unconverted, is counted in the steps it
does not go through without a line of its own, so a step's numbers may skip one.
Where the model and the encoder take turns on the card, many books are unpacked
before the first is encoded.

**With [av1gpu](https://github.com/maddog107/av1gpu) installed, the pages are
encoded on the NVIDIA card and the CPU at once**, both kept busy:

- The card takes JPEG, PNG and WebP pages of up to 100 megapixels that have
  no transparency and, for a PNG or WebP, are stored upright, and it does their
  trim, specks left out, and their shrink to `-m` itself, after its own
  decode. A trimmed page's margin is the page's own rather than a flat border.
- The CPU takes everything else - other formats, pages with transparency,
  pages the card did not write.
- `-Q` means what it means on the CPU: the card is asked for the quality whose
  pages score the same SSIMULACRA2 as the CPU's on comic pages, with its
  `turbo` preset.

With no card every page is encoded on the CPU.

When the language model runs on the same card (`-A`, and the empty-page
check), the model and the encoder take the card in turns over many books
rather than per book: the model's questions wait until the card has run out
of pages, and once it has the card it keeps it while more books are unpacked
and reviewed - as many as RAM holds, keeping the same reserve free as the
encoding does. Their pages are then encoded together. On a machine with RAM
to spare the model is loaded about twice for a whole run instead of twice per
book; with less, twice per batch that fits. The books are measured for the
crop review on the card before the model takes it; one that comes while the
model has the card is measured on the CPU.
Where the model runs on another machine, or `llmVramGB` says it fits on the
card beside the encoder (about 6 GB), no turns are taken: both work at once.

## PDFs

A comic that arrived as a **PDF** is treated as the same book in a different
container: its pages are rendered out at the resolution the PDF's own page
images report, and everything after that is the archive path unchanged.

Unlike an archive, a PDF does not announce that it *is* a comic, so every PDF is
inspected first and taken when nearly all of its pages hold exactly one image
covering (nearly) the whole page. A PDF that misses that bar but is near it, or
has zero matching pages at all (as digitally drawn comics and tiled scans do),
is shown to a vision [model](../models.md) (2–3 rendered pages and the file
name) under `-A`, when one is configured and `comicPdfLlm` is on. Only a confident `comic`
verdict overrides the scan check; `magazine`, `text`, `other` or any error
leaves it skipped. Verdicts are cached per file (path, size and modification
time, under `comicPdfCache`) so `convert-comics` and `content-census` always
agree without asking twice. A magazine, a manual or a text e-book therefore
does not get rasterised page by page into a large, unreadable `.cbz`: it is
reported with the numbers it was judged on and left alone.

## Colour

**Pages keep their colour at full resolution** (4:4:4). The usual 4:2:0 stores
colour at a quarter of the picture's resolution, which is invisible on a photo
but puts a coloured fringe on thin inked lines and lettering.

| `-u` | Colour | Size |
| --- | --- | --- |
| `444` (default) | full resolution | about a quarter more per page, which the slower default speed (`-s 4`) and lower default quality (`-Q 45`) pay back, so books come out about the size they did at 4:2:0 |
| `420` | a quarter of it | smaller books, with colour fringes on thin lines and lettering |

4:4:4 is AV1's High profile: software decoders read it, but some hardware
decoders in phones and tablets do not, so check your reader app.

| `-g` | Monochrome | Use when |
| --- | --- | --- |
| `auto` (default) | per page | black-and-white books with colour covers, chapter openers or inserts: greyscale pages are written as monochrome (4:0:0) and colour pages stay in colour |
| `always` | every page | known black-and-white scans (also strips paper tint) |
| `off` | never | keep colour planes on every page |

A page stored as single-channel greyscale needs no measuring: its header says
so.

**A page with a small coloured area stays in colour** under `auto`: a stamp, a
signature or one yellow figure on a black-and-white page. An area counts from
about 16×16 pixels of clear colour. The fringes a scanner leaves around black
print are not one.

**What monochrome is worth:** it makes grey pages encode about a fifth faster,
and it plays on devices that lack AV1's High profile. It hardly makes them
smaller: at equal quality, by less than 1% on scans of black-and-white pages,
since colour planes without colour cost next to nothing. Scans with strong
colour fringes around the print count as colour, and `always` saves about 4% on
them.

With an av1gpu that has `--identify-chroma`, `auto` measures the other pages
the GPU encodes on the GPU: together with the crop review's measuring under `-A`,
otherwise in calls that take pages from several books. Pages the GPU cannot
read or does not answer for are measured on the CPU, as every page is without
that option.

The run says how each book it converts went out, `Some Comic 01.cbz: 182 page(s)
in greys, 6 in colour`, and the closing report adds the books up. A book
repackaged with its own pages ([starved scans](#starved-scans)) is not counted.
The finished pages are read for this, and they do not always follow `-g`: a page
stored as single-channel greyscale can be written without colour under `-g off`,
and ImageMagick writes some grey pages in colour, such as transparent ones.
Under `-v`, `auto` says of each page how it went out and what it was judged on:

| Said | The page |
| --- | --- |
| `greys (stored so)` | has a single channel |
| `greys (chroma 6)`, `colour (chroma 36)` | was measured on the GPU: all but its 1% most colourful pixels have at most this chroma, and up to 16 is grey |
| `greys (0.4% of it coloured)`, `colour (12.0% of it coloured)` | was measured on the CPU: this share of it is above that chroma, and up to 1% is grey |
| `colour (a coloured area)` | is grey but for an area with colour |
| `colour (it could not be measured)` | could not be read for measuring, so it keeps its colour |
| `colour, though judged greys (…)` | is grey, but was written in colour all the same |

## Starved scans

**A book that is already a starved scan is repackaged rather than converted.**
Its pages are judged before any of them is encoded:

| Share of starved pages | What happens |
| --- | --- |
| more than 80% | the book goes into a `.cbz` with its *own* pages: what is left of such a scan is all there is, and a second generation of loss over nearly every page would buy a small saving off a file that is already small |
| 80% or less | every page is converted, thin ones included |

The decision is taken once for the whole book, because a `.cbz` whose pages are
half AVIF and half JPEG is worse than either. Books repackaged this way are named
in the closing report.

## Empty-page check

Without a vision model (or with `comicEmptyPageLlm=off`), an AVIF page that
encodes to less than 10 KiB is dropped as empty (unless `-k pages` is given)
and larger pages are untouched — the existing size-only rule applies unchanged.

Under `-A`, when a vision model is configured and `comicEmptyPageLlm` is on (the
`comic-page-check` task in [language models](../models.md), needing `vision`
and leaning `light`), the hard rules are eased and the model judges small
candidate pages (up to 40 KiB):

- Each candidate page is rendered to a small JPEG (up to 1024×1024) and the
  model is asked whether it has real content that you would keep in a comic
  book rather than being blank, a "this page is intentionally blank" notice,
  just a page number, or just a uniform color.
- Pages the model judges blank (with medium or high confidence) are dropped —
  even when a sparse placeholder or lone page number encoded between 10 KiB and
  40 KiB — while sparse pages with real content (such as title pages or faint
  sketches under 10 KiB) are kept.
- If the model sees content, has low confidence, is unsure, or fails to answer,
  the page is kept. A check that fails outright, or comes after the book's
  `llmItemSeconds` (five minutes by default) are spent, leaves the page to the
  size rule, and the book is still packaged.
- Model usage is recorded across the run and printed in the closing report when
  any requests were made.

## Ad-page check

Under `-A`, when a vision model is configured and `comicAdsLlm` is on (the
`comic-ads` task in [language models](../models.md), needing `vision` and
leaning `light`), every book's pages are checked in reading order in batches of
up to `comicAdsBatch` pages (unless `-k pages` is given):

- Each batch is shown to the model as small rendered JPEGs (up to 1024×1024)
  alongside the exact 1-based page range out of the book's total page count
  (for example, pages 1–8 out of 48), the book's file name and the folder it is
  in, which often names the series, and, when the book already carries
  chapters, how the batch overlaps those chapters.
- The model flags publisher promotional pages — including ongoing-series
  overview/checklist pages showing grids of small cover thumbnails — as well as
  unofficial pages added by online distributors or scanlators (often at the end
  of a comic, with a completely different color scheme or art style from the
  rest of the book). It is instructed to look extra closely at pages towards
  the end of a book or chapter.
- Announcements of the next volume, pages with the cover and blurb of another
  title or volume, and the publisher's standard notice on how to read the book
  go as well.
- A page is judged as a whole: one with content of its own, such as a character
  guide, the story so far or the credits, is kept when a strip of it sells other
  books.
- The book's own covers are kept: a gallery of variant covers, the original
  covers of the issues it collects, and its own back cover with its blurb and
  barcode. A page of comic panels that continues the story is kept too when a
  banner in its margin names another book.
- So are the cover art of a volume or chapter inside the book, and bonus pages
  such as character designs, drawings by readers and guest artists, the author's
  notes and guides to the story's world.
- A page named as the front cover (`cover.jpg`) is never dropped as an ad.
- Only confident `ad` verdicts (medium or high confidence) are dropped; `book`,
  `unsure`, low-confidence answers, or errors keep the page, and a book whose
  every page looks like an ad is left untouched. Existing chapters are kept
  aligned with the surviving pages.
- A long book whose chapters are looked for too has each page shown once, for
  both ([Chapters of long books](#chapters-of-long-books)).

## Crop review

Each page's margins are trimmed on its own, and a page is left whole where that would
take more than 20% of it, or next to nothing in one direction. So a page holding one
small picture, or one whose art runs off an edge, comes out cropped differently from
the rest of its book. Such pages are looked at again before the book is encoded:

- The size most pages come out at is taken as the book's frame, separately for
  single pages and spreads. A book needs five pages of a kind to have one.
- **A page the trim cut keeps that crop.** Nothing adds paper back to it.
- **A page it left whole is cropped to its ink**, specks left out, with the same
  thin margin. Content well inside the book's frame (under 85% of it in one
  direction) gets that frame around it instead, so it is cropped like the pages
  around it. A change of less than 1% of the page is left out.
- Pages with dark margins are never touched: their edge is part of the picture.

This needs no model. It takes a card a few seconds a book. Without one, every page is
decoded once more for it. `-k pages` keeps the pages as they are.

Under `-A`, when a vision model is configured and `comicCropReviewLlm` is on
(the `comic-crop-review` task in [language models](../models.md), needing
`vision` and leaning `light`), the pages whose crop is off the book's frame by more
than the book's own spread are shown to the model, a few a book:

- A mark in the margin too big to be a speck (a hair, a scanner's edge) stops the
  trim on that side. Such a band at an edge, set apart from the rest by plain paper,
  is shown to the model enlarged, and cut off only if it is marks rather than content
  (a page number, a signature).
- The model then sees what the new crop cuts off, one strip per side. Each side
  where it finds content goes back to where it was.
- A page the model cannot be asked about, or does not answer for, keeps the crop it
  had without it.

Each page whose crop the model changes is named, the others under `-v`, and whether it is `tighter` or `looser`
than the trim's by its area, or the `same` (within 0.3%); then what was done and
why, the box the trim found, what the trim kept of the page and the new crop. The
closing report adds them up, a page of the same size as one that is as it was:

```
Crops: 14 page(s) looked at again, 9 tighter, 0 looser, 5 as they were; 6 model request(s)
```

## Chapters of long books

A book of more than 100 pages (`comicChapterMinPages`) is often several books
in one file - an omnibus, a collected edition, an anthology - or one long
graphic novel. Under `-A` its chapters are found and written into its `.cbz`,
in two steps:

1. **Read.** Every page is shown, small, to a vision model (the
   `comic-chapters` task, `comicChapterLlm`), a batch at a time
   (`comicChapterBatch`): does the page start a new book (a cover, the title
   page of a separate story), a chapter, an introduction, or none of these -
   and what title is printed on it. The lines of a printed table of contents
   are read too. Where the book is checked for ads as well, one request asks
   both at the ad check's picture size. It holds no more pages than the smaller of
   `comicAdsBatch` and `comicChapterBatch`, and is counted with the ad check
   in the closing report. Either way a book's requests go out side by side, as
   many as its share of `llmJobs`.
2. **Settle.** The starts it read, sure or not, with their titles and how
   many pages each runs, go to a model that looks at the list as a whole (the
   `comic-contents` task, `comicContentsLlm`), together with the table of
   contents and what is known of
   the book: its file name and size, the folders it is in, the comics beside
   it and their sizes, the metadata in its `ComicInfo.xml` (series, issue,
   volume, writer, publisher, year, summary) or a PDF's document info (title,
   author, subject, keywords, date), its page count and the name it is
   written out under - as the audio commands tell their own web lookups about
   a book. The model is given all of it and has no access to the disk.
   It answers with the starts that are real and their titles, which it puts
   into one form: a chapter whose lettering was misread, cut off or not read
   at all is named like the others. One that can
   search the web looks up what the file collects first, and takes the
   published titles. It can only choose among the pages it
   was given: a start can be wrongly kept or dropped, but never put on a page
   nobody looked at. A local model's lookup takes minutes, so it is given
   three times `llmItemSeconds` (15 minutes by default).

   A book with a printed table of contents skips this step where every line of
   it was found among the sure starts and says the same there: those are its chapters, with an
   introduction before them, and the titles are the ones in the table.

At the end misread titles are put right and what all of them announce, such as
"Chapter Three:", is cut off
([how](generate-chapters.md#better-titles)).

An introduction, foreword or editorial before the first story has a chapter of
its own, and the cover belongs to it. Without one, the pages before the first chapter are
part of it when they are fewer than 4. Four or more get an entry of their own at page 1,
named with the title read off the first page, or `Opening pages`, so the
chapter's title stays where the chapter starts.

Without a usable answer the read step's own sure starts are written. What a
printed table of contents lists stays. When the book holds several books of about one length, only those and the introduction
are kept, not every chapter of each. Of two starts less than 4 pages apart, the
second counts as the same start where it has no title or says the same, and a
title page right behind a cover always does. A page that got no answer is asked
about once more. A book where any page still has none, or where fewer than two
chapters are found, is packaged without chapters.

The chapters are written in the ways `comicChapterStyle` lists, both by
default:

- `comicinfo` - a `ComicInfo.xml` at the root of the archive whose page
  **bookmarks** are the chapters, as ComicRack-style readers show them.
- `folders` - the pages put into one folder per chapter inside the archive
  (`01 <title>/`, `02 <title>/`), which readers that list an archive's folders
  show as chapters.

The pages keep the numbers they were given across the whole book either way,
so a reader that reads neither still shows them in order, whether it sorts by
full path or by file name alone. Reader support for both is patchy: some read
only one of them, and some ignore folders inside an archive entirely.

**A book that arrives with chapters keeps them** (but see [`-R`](#new-chapters-for-a-book-that-has-them--r)), with or without `-A` and
however long it is, and no model is asked about it. Its own chapters are
read before its pages are flattened: the bookmarks in its `ComicInfo.xml`
where it has two or more, else its folders, where every page sits in one of
two or more folders (inside the one folder the whole book may be packed in)
and each folder's pages run together. A page loose beside the folders, or
pages interleaved across them, mean the folders are not chapters: many
archives carry a folder a scanner left behind. So a `.cbz` this command wrote, converted again, comes
out with the same chapters. The other fields of its `ComicInfo.xml` (series,
writer, summary and so on) are carried into the one the chapters are written
to; a book that gets no such file loses them.

### Your own instructions (`-P`)

    convert-comics -A -P "one chapter per issue, titled 'Issue 3: <story title>'" in/ out/

`-P "<text>"` says in your own words which pages start a chapter and how the
chapters are titled
([what `-P` does](../models.md#your-own-instructions--p)). The first step goes by
it for the starts and the second, which sees the whole list, for the titles as
well, so the second is taken also where a printed table of contents would have
settled the chapters. Where it gives no usable answer, the titles are the ones
printed on the pages.

It also says which pages are ads, as in "keep the letters pages". It can keep any
page, and loses only what it names as unwanted itself.

- Books of 100 pages or fewer are not searched. `-x comicChapterMinPages=40`
  lowers that.
- A book that brings chapters along keeps them, with
  [better titles](generate-chapters.md#better-titles), unless `-R chapters` is
  given.
- A book already in the output is skipped.
- It needs `-A`, and `ads`, `add-chapters` or `improve-chapters` among the phases
  of an `-O`.

### New chapters for a book that has them (`-R`)

`-R chapters`, with `-A`, looks for the chapters of a book that brought its own
as well, its folders and its bookmarks alike. The pages stay in their order.
Books converted earlier are given new chapters without being encoded again by

```
convert-comics -A -O add-chapters -R chapters Comics/ Fixed/
```

which writes them into `Fixed/` and leaves `Comics/` as it is. A book in which no
chapters are found keeps its own. The chapters replaced are kept as text, page
and title, under `logs/convert-comics/replaced/`; the rest is as
[`generate-chapters -R`](generate-chapters.md#making-them-again--r) has it. A
`.cbz` that is in the output already is skipped as ever, unless `-R` names
`output` too. With `-O`,
`add-chapters` has to be among the phases.

### Converting finished books again (`-R output`)

`-R output` converts the books that are in the output already once more, for
instance with another quality. Each keeps the name its `.cbz` has there, also
where that was changed since: a `.cbz` records the archive it was made from. It
is replaced once the new one is complete, and stays where the archive can no
longer be unpacked whole or a page cannot be encoded. The two can be combined
as `-R chapters,output`. Not with `-O`, which does not convert.

## Plain archives

A comic nobody renamed arrives as a `.rar`, `.zip`, `.7z`, `.tar` or `.ace`, and
is converted like its `.cbr`, `.cbz`, `.cb7`, `.cbt` or `.cba` equivalent. Those extensions may hold
anything, so each archive's listing is read first, without unpacking it: it is a
comic when it holds at least 5 images and at least 80% of its files are images.
A zip of photographs passes that too, so keep those out of the input folder.

Every one that is not taken is named with the reason. Besides archives of
something else, that is one volume of a split archive (`.part1.rar`, or a `.rar`
with an `.r00` beside it), a password-protected zip, and an archive that could
not be listed, which is what a `.rar` without `unrar` installed, or a `.7z`
without 7-Zip, comes to.

A plain archive keeps its name in the input.

## ACE comics (`.cba`)

A `.cba` is an ACE archive and needs `unace`: install `unace-nonfree`, since the
package called `unace` opens only ACE 1.0. `unace` writes wherever an archive
tells it to, so the names inside are checked before it is started, and an
archive that is password-protected, split or damaged is not unpacked.

## Keeping everything (`-k`)

**A run with `-k` takes nothing away.** The `-k` is given in parts - `pages`
and `input`, comma-separated - and a bare `-k` keeps both.

`pages` keeps the two edits a run otherwise makes to what a page is: the trim
of the light, plain margins off every page, and the drop of the page the trim
ends with deciding is blank. What a kept page still gets is everything that
only shapes the file: the `-m` cap, the encode, the numbering. The closing
report names only what occurred, so a kept run carries no trimmed line and no
blank line at all - and the page a run without the part would drop is in the
book, numbered like its siblings. `-f` is the fuzz of the trim, and the part
keeps the trim in, so the two are refused together with the page, before any
book is touched.

`input` keeps the one rename that changes a name the user chose: an archive
under the wrong extension - a zip called `.cbr`, a RAR called `.cbz` - keeps
the name it was given. The book is opened as what its contents are either
way, so the run comes out the same book under the kept name.

## Single-phase sweeps (`-O`)

**`-O <phases>` runs lossless improvements on any comic input** — single files,
loose folders of page images, or folder trees holding any mix of them — without
re-encoding any page image. Like a full run it reads `<input>` and writes
`<outputDir>`, which may not sit inside the input; the input is never changed.

- Books are processed in parallel through the same per-book pipeline as a full
  run: `names` settles collective names up front, then each book is unpacked
  once into RAM and its selected per-book phases run in dependency waves
  (`ads` and `add-chapters` selected together look at each page of a long book
  once, for both).
- A book they change (or rename, or under `repack` turn from another container
  into a stored `.cbz`) is written atomically as a stored `.cbz` into its
  mirrored folder under `<outputDir>` as soon as that book finishes, so an
  interrupted run keeps every completed book.
- A book they leave as it was is not written. **`-c`** copies it verbatim
  instead, under its own name and extension, as `convert-audio -c` copies what
  it did not transcode.
- A book already in the output, as its `.cbz` or as a verbatim copy, is
  skipped and not touched. A book left unchanged without `-c` is recorded in
  `logs/convert-comics/convert-comics-only-skipped.txt` with its path, size,
  modification time, and the phases it passed, so a rerun with the same (or a
  narrower) phase set skips it without re-checking; widening the phases,
  modifying the input, or passing `-c` or `-R` processes it again.

| Phase | What it does | Needs `-A` |
| --- | --- | --- |
| `names` | cleans book and folder names collectively with `clean-folder-structure`, settled before anything is written (so the skip above goes by the cleaned name), wherever it sits in the list | no |
| `repack` | strips `__MACOSX`/`._` and non-image junk, flattens stray non-chapter folders, drops alternate-format duplicate pages, numbers pages, writes existing chapters in `comicChapterStyle` and stores members at zip level 0; skips archives that are already clean | no |
| `empty` | drops blank/empty pages (`< 10 KiB`, or `< 40 KiB` judged by `comic-page-check` under `-A`), keeping existing chapters aligned with the surviving pages; leaves archives with no dropped pages untouched | optional |
| `ads` | drops advertisement and promotional pages judged by `comic-ads` (with page-range and chapter-overlap context), keeping existing chapters aligned with the surviving pages; leaves archives with no dropped pages untouched | yes |
| `add-chapters` | finds and writes chapters (`comicChapterStyle`) for unchaptered books over `comicChapterMinPages` pages; skips shorter books and, without `-R chapters`, books that already carry chapters. `chapters` is another word for it | yes |
| `improve-chapters` | gives the chapters a book already carries [better titles](generate-chapters.md#better-titles), whatever its length; leaves books without chapters alone | yes |

Every archive write builds the `.cbz` in RAM scratch, preserves or records
the zip comment (provenance), and replaces the file atomically. `-O` cannot be
combined with full-conversion options (`-k`, `-Q`, `-u`, `-g`, `-s`, `-m`,
`-f`), and `-c` is refused without it.

---

**Options:** `convert-comics -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[output never inside the input](../file-safety.md#the-output-folder-must-not-sit-inside-the-input) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[what a run prints](../output.md) ·
[settings](../settings.md) ·
[language models](../models.md)
