# `content-census`

Reads a library and writes down what is in it: one row per file, one report per
content type (audio, video, images, books, comics).

    content-census [options] <inputPath>...

| At a glance | |
| --- | --- |
| **Takes** | one or more library folders, read recursively |
| **Writes** | one report per content type, into the folder that was censused and named after it (`-o` puts them elsewhere) |
| **Input** | never changed: nothing in the tree is renamed, moved or converted |
| **Network** | none unless the run is given `-A` and a vision model is configured for borderline PDFs (`comicPdfLlm`) |

## Default behavior

With no options, a run:

- treats each path given as one library, read recursively (`-d`)
- writes a report per content type found into that library's folder, **replacing one left by an earlier run** (`-o`, `-t` for `.tsv`)
- reads every file, whatever an earlier census already knows (`-u`)
- does not judge file sizes (`-a`) and builds no cubes (`-b`)

Every file whose suffix is in one of the central extension lists is included.

## Several libraries at once

**Several libraries can be censused in one call**, each as its own library with
its own reports — which is what makes the `library` axis of
[`content-census-bi`](content-census-bi.md) usable without doing the runs by hand.
Two folders **named the same** are refused up front, naming both, rather than
censused: their reports would collide, and since a library is known by its report
name from there on, the failure would otherwise be silent.

**`-d` takes the libraries from below the paths given.** A disk is usually not
one library but a shelf of them, and naming forty by hand is not an answer:

```
content-census -b -d 1 -o ~/reports /mnt/discOne /mnt/discTwo
```

| `-d` | Each library is |
| --- | --- |
| `0` (default) | a path given |
| `1` | every subfolder of a path given |
| `2` | every grandchild, and so on |

Exactly that level is a library and everything below it belongs to it — a file
lying *beside* those folders, or above them next to the path given, belongs to no
library and is not censused. Each library gets its own reports, named after the
way down to it (`videoDiscOneFilms.csv`), so
[`content-census-bi`](content-census-bi.md)'s `library` axis gets a level to drill
down into without a second census.

## Options

| Option | Effect |
| --- | --- |
| `-o <dir>` | writes the reports there. The folder is **made if it is not there yet** — pointing a run at a fresh `~/reports/tonight` needs no `mkdir` first — and given back again if the run then refuses, so "nothing was changed" stays true of directories too |
| `-d <levels>` | takes the libraries from below the paths given ([above](#several-libraries-at-once)) |
| `-a` | judges every file starved, adequate or generous ([below](#adequacy--a)) |
| `-u` | reads only what is new or changed since the last census ([below](#updating-the-last-census--u)) |
| `-b` | builds the cubes in the same command ([below](#building-the-cubes--b)) |
| `-t` | writes `.tsv` instead of `.csv` |

### Updating the last census (`-u`)

**`-u` keeps the row of every file that has not changed**, and reads only the
rest. The last census is the reports the run is about to replace, so give the
same paths, `-d`, `-o` and `-t` as last time:

```
content-census -u -b -o ~/reports /mnt/discOne
```

- **Unchanged means the same full path and the same size in bytes.** The date is
  not looked at, because a sync or a restore moves the dates of a whole library.
  A file rewritten in place to exactly the size it had is therefore missed, and a
  renamed or moved file is read again.
- **A row with an empty column is read again**, in case a tool that was missing
  then is installed now. That includes the verdicts: the first `-u -a` after a
  census without `-a` reads every audio, video and image file.
- **`Ctrl+C` keeps the rows of the unchanged files** along with those already
  read, and another `-u` goes on from there. It also completes a census that was
  interrupted without `-u`.
- A report with other columns than this version writes is not used, and the run
  says so.

Leave `-u` out for a census that owes nothing to an earlier one, such as after
an update that changed how a column is worked out.

### Building the cubes (`-b`)

`-b` is only a shorthand, deliberately so: the two halves have very different
costs. The census reads every file and converts every book to count its words —
the hour-long half — while the cubes are seconds of arithmetic over the finished
CSVs. When the reports already exist, run `content-census-bi` on its own and don't
pay for the walk again.

### Adequacy (`-a`)

**`-a` judges every video, soundtrack and image starved, adequate or generous**
for what it is, in a column of its own that becomes an axis of the cube like any
other. Whether a file is big enough depends on the codec, the size and what is in
it together, so no single column can answer it — and the answer is what "which of
this is worth re-encoding" actually asks. Each verdict is the one its own
converter would reach for that file. Off by default because the image
half is dear: telling a photograph from a page of flat artwork means decoding the
picture, which over a library of scans is a run of its own.

- **The dear axis of each model is the one a census leaves unmeasured**, and in
  each case that is the forgiving direction: a video's grain and an image's
  content only ever *raise* what the file needs, so nothing is called starved
  that a run which did measure them would call adequate. A soundtrack is read as
  spoken word when the container says so or when it runs past twenty minutes, and
  as music otherwise — the mistakes that makes (a symphony movement, a DJ set)
  all land on the lower requirement too. A file whose size, bitrate or dimensions
  nobody stated reads `unknown`.
- **A lossless file is never starved.** A PNG, a TIFF, a FLAC and a WAV hold
  every pixel or sample they were given, so "it was not given enough bytes" is
  not a thing that can be true of one however small it is — a 400-byte lossless
  icon is a small picture, not a degraded one. Their verdict is floored at
  `adequate`, which leaves the reading that still means something: whether
  re-encoding would save anything.

## Worth knowing about the reports

| Where | Worth knowing |
| --- | --- |
| video | **Dynamic range** is what the container *claims*: verifying that a Dolby Vision RPU is really in the bitstream costs a pass over the whole stream, which a census does not make |
| images | **Loose images are a report of their own** — path, size, resolution and format, plus the verdict under `-a`. The format is what the file's own header says and not what its suffix claims, so a `.jpg` holding a PNG is recorded as the PNG it is |
| books | **Counted on their text**: each one is converted with Calibre and counted from that, so epub, mobi, chm, azw3, azw, lit, fb2, docx, rtf, djvu and PDF all answer the same way instead of each needing its own extractor |
| comics / books | **A `.pdf` is decided, not assumed**: it is in both the comic and the book extension lists, so which report it lands in comes from a look at its pages — a scan goes to comics, a text book to books. When a PDF misses the one-image-per-page scan check near the threshold or with zero matching pages (digitally drawn comics, tiled scans), a vision [model](../models.md) is asked about 2–3 rendered pages if one is configured and `comicPdfLlm` is on; verdicts are cached per file (`comicPdfCache`) so `content-census` and `convert-comics` always agree |
| comics | **`pixels` is width times height added up over every page**, read from each page's header, so it says how much picture a comic holds where the first page's resolution only says how large one page is. In a PDF it is every image on its pages. It stays empty when a page does not say its size, and for a `.cba`, whose pages cannot be read here |
| the `chapters` column | **A file with no chapter marks counts as one chapter**, not as none: it is one unbroken chapter, itself. So the `chapters` column adds up to how many parts a library holds rather than to how many somebody happened to mark up, and a mean chapter length is not a division by zero |
| audio / video | **A Matroska file that holds several cuts is reported by its default one**, the cut a player starts with: `durationSeconds` and `chapters` are that cut's, while the size and the bitrates are the whole file's |

**A lying suffix is skipped, not guessed at**: an `.mka` that holds a video
track, an `.mp4` with no video in it, a `.cbz` that is not an archive or holds
no page. Each one is named at the end of the run, with the reason.

**Missing optional tools cost a column, not the run.** Each is said once at
startup rather than discovered per file:

| Missing | Costs |
| --- | --- |
| `mediainfo` | the dynamic range comes from ffprobe instead, so HDR10+ reads as HDR10 |
| poppler-utils | no PDF can be examined |
| Calibre | the word and character counts stay empty |

## How it reads a disk

The census is **serial within a disk and parallel across them**. Reading one
library is one metadata read per file across a whole tree, which on the spinning
disks such a library lives on is seek-bound: eight of those at once over one disk
finish later than in order. Several `<inputPath>`s, though, are several disks, so
the run forks one worker per path given and no more — and the libraries `-d`
finds *under* one path are censused one after the other inside its worker, since
they share its head. Books are the exception to the serial half: their cost is a
text conversion on the CPU, not a read on the disk, so the books of a library run
one per core while the rest of it still goes through one at a time.

`Ctrl+C` stops the walk but still writes the reports for the files already read,
in every library that was being read — and does not build cubes from them.

---

**Options:** `content-census -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[which ffmpeg](../requirements.md#which-ffmpeg-a-run-uses) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
