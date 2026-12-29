# `content-census`

Reads a library and writes down what is in it: one row per file, one report per
content type (audio, video, images, books, comics). With `-p` it reads a
library off a **media server** — Plex, or Jellyfin where the `mediaServer`
setting says so — instead of off a walk of the disks, and counts what the
server recognises: unique films rather than only files, with the editions,
duplicates and extras of each counted beside them.

    content-census [options] <inputPath>...

| At a glance | |
| --- | --- |
| **Takes** | one or more library folders, read recursively — or, with `-p`, the titles of libraries on your media server |
| **Writes** | one report per content type, into the folder that was censused and named after it (`-o` puts them elsewhere; a `-p` run without `-o` writes into the working directory) |
| **Input** | never changed: nothing in the tree is renamed, moved or converted; a `-p` run never touches the disks at all |
| **Network** | none unless the run is given `-A` and a vision model is configured for borderline PDFs (`comicPdfLlm`) — or `-p`, which reads the media server it is configured for |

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
| `-p` | counts the libraries of your **media server** named in the arguments instead of folders ([below](#counting-a-plex-or-jellyfin-library--p)) |
| `-o <dir>` | writes the reports there. The folder is **made if it is not there yet** — pointing a run at a fresh `~/reports/tonight` needs no `mkdir` first — and given back again if the run then refuses, so "nothing was changed" stays true of directories too |
| `-d <levels>` | takes the libraries from below the paths given ([above](#several-libraries-at-once)); refused under `-p` |
| `-a` | judges every file starved, adequate or generous ([below](#adequacy--a)) |
| `-u` | reads only what is new or changed since the last census ([below](#updating-the-last-census--u)); refused under `-p` |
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

## Counting a Plex or Jellyfin library (`-p`)

**`-p` counts what the server holds rather than what the disks hold.** Each
argument then names a library on your media server — by its title in any case
(`content-census -p Films`), or by its key where the server numbers them — and
**one name is one library however many drives its files sit on**: the server
already knows where every file lies, so a library spread over five disks is
named once and counted whole. No disk is read at all; the run talks to the
server over the same connector `ingest-movies` and `videoserver-sync` reach it
with. Which server that is — **Plex, or Jellyfin where the `mediaServer`
setting says so** — is settled there and nowhere else in this command, exactly
as every other command's is; the settings it needs are `plexUrl` and
`plexToken`, or `jellyfinUrl`, `jellyfinApiKey` and `jellyfinUser`
([settings](../settings.md)).

**No viewing statistics anywhere.** How often a film was played, when it was
last watched, the play history and the account's own stars are asked for
nowhere and written nowhere: the readers never send the request that would
carry one — on Jellyfin an item is not even asked with user data attached —
and the records they read into have no field for one to land in, which a test
pins. A census counts what a library *holds*.

### What is counted

A run writes up to three reports per library, named after it like every other
report here (`videoFilms.csv`, `moviesFilms.csv`, `extrasFilms.csv`; a title
holding a path separator has it turned into a dash):

- **`video<Lib>` — every file, as the disk census counts them.** One row per
  file the server lists, under the very columns the video report above is
  written with, filled from what the server states of each file: size, length,
  resolution, frame rate, codecs, container, channels. What a column holds
  depends on what the server states. **A Jellyfin item states its streams**,
  so a Jellyfin run fills the audio-track count, the subtitle tracks, the
  chapter marks and the dynamic range too; a Plex section listing states none
  of the four and they stay **empty** — an empty cell is the honest spelling
  of *nobody said*. The dynamic range a Jellyfin stream states is mapped onto
  the census's own enum, where a Dolby Vision reading paired with HDR10+ has
  no word here and is recorded as Dolby Vision, and a broken one is no claim
  of Dolby Vision at all and stays unstated. The `videoBitrateBitsPerSecond`
  is the video stream's own rate where the server states one, else the
  container's overall rate as it scanned it — audio included, where a disk
  census subtracts the audio's share because it can read the streams.
- **`movies<Lib>` / `shows<Lib>` — the unique works, which is the count a
  folder walk cannot make.** One row per film (or per show), holding the
  facets each server keeps them under — release **year** and **decade**,
  **genres**, countries (Jellyfin's production locations), content rating,
  collections, studios, and the TMDb/IMDb/TVDB ids — beside the counts of
  what the library holds of it:

  | Column | Counts |
  | --- | --- |
  | `items` | the server's entries for the work: a film matched twice is two items, an edition a third |
  | `editions` | distinct edition titles among them ("Extended", "Director's Cut" …) |
  | `duplicates` | copies beyond the first of each edition — what is left when the editions and one plain copy are taken out |
  | `splitItems` | items held in more than one file, a film split across CD1 and CD2 |
  | `fileCount`, `sizeBytes`, `durationSeconds` | every file of every item added up: what the library HOLDS, copies and all |
  | `extras` | the extras attached to any of its items, by the report below |

  Two items are one work when the server matched them to the same catalogue
  id, or when they carry no id and share a title and a year. In a show
  library the same arithmetic runs per **episode slot** — season and number,
  and on Jellyfin the end of a multi-episode file's range too, so a file
  covering two episodes is never mistaken for a copy of one of them — with
  `episodes` and `seasons`, the special features' season 0 among them as the
  server states it, in place of `items`/`editions`. Two server-shaped notes:
  **an edition is a Plex notion** — Jellyfin keeps a film's versions inside
  one entry as media sources, so its `editions` column stays empty and every
  version's files are counted in `fileCount` instead; and collections are
  read off a Plex listing directly, while a Jellyfin view's box sets are
  enumerated — one request per collection, not per film.
- **`extras<Lib>` — the bonus material, by its type.** One row per extra
  attached to anything in the library, typed by the server's own word for it
  and named after the work it hangs off, with what the server states of it:
  length, codec, container, resolution, and the file where there is one.
  Plex answers an item's shelf in one request; Jellyfin in two — its special
  features and its local trailers are separate shelves — and theme songs,
  theme videos and intros are not counted, a census counting the footage a
  library holds. An extra streamed from the server's own catalogue rather
  than scanned from a disk has no file and no size, and is counted anyway. In
  a show library an extra attached to an episode is counted under its
  **show**. Buckets are lower-cased by the cubes, so the words the two
  servers share — trailer, featurette, deleted scene — land in the same
  bucket either way. A server that runs no extras discovery holds nothing
  here, and the report says so by being absent.

An extra the listing itself carries as an item of its own is counted once,
under its item: a film is not also a bonus feature.

### What it costs

Counting the works is one big read per library — a Jellyfin query pages
through until the server's own total says there is no more, so a large
library is still one walk however long it answers — while the extras pass
costs one request per item on Plex and two on Jellyfin, plus one per box set
for the collections facet. Progress lines say where the run is, and an
interrupt stops between two reads.

### How the options behave here

- `-o` and `-t` mean what they mean everywhere. With no `-o` the reports land
  in the **working directory**: a library on a server has no folder of its
  own to be written into.
- `-b` builds the cubes of every report this run wrote, the three new types
  included — their axes are the facets above, and
  [`content-census-bi`](content-census-bi.md) learns them the same way it
  learned any type.
- `-a` works, and is the one thing a server run gets **cheaper** at: the
  verdicts are made from what the server states of each file (codec, pixels,
  frame rate, bitrate) against the same model, and cost no decode of a single
  picture. Grain stays the one unmeasured axis, weighed as an ordinary
  picture — the forgiving direction, exactly as under a disk run.
- `-d` and `-u` are **refused**: levels-below-a-path is a way of cutting up
  folders, and a server library is one library outright; and `-u` compares a
  file's path and size *on disk* with the last reports, which a run that
  never reads the disks has nothing to compare against. A `-p` run re-reads
  the server's listings whole every time — a read of listings, not of files.

### Refusals, and what a stop keeps

A name no library answers to is refused up front, listing what the server
does hold; a music or photo library named is refused by its kind; two names
whose reports would collide are refused naming both — the same rules the
folder arguments go through. A Jellyfin run also refuses, naming the settings
it needs, where the user whose libraries these are cannot be told from the
others. A library that holds nothing is said, and makes no report.

`Ctrl+C` stops between two reads and still writes the reports for what was
read — with the extras of a library counted only up to the stop, said so —
and builds no cubes from them, for the reason the disk run's has: a cube says
nothing about how complete the thing it was built from is.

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

A `-p` run reads **no disk at all**
([above](#counting-a-plex-or-jellyfin-library--p)): the server answers from
its listings, and one process asks it library by library.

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
