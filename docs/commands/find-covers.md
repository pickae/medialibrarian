# `find-covers`

Looks online for a cover for every album and audio file in a tree that has
none, or only a small one, and writes what it finds into a separate output
tree. The input is only read, so the results can be checked before anything
is moved back. With `-j` it looks for nothing and instead judges the covers
the files already have (see [Judging the covers there are](#judging-the-covers-there-are--j)).

    find-covers [options] <inputDir> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | one folder of audio files, read at every depth |
| **Writes** | at the same relative path under `<outputDir>`: a `folder.jpg` for each album, and for each series of episodes whose artwork was found; for any other file and each episode, a copy with its own cover embedded, or under `-s` an image named after the file. Under `-j`, a copy of each file whose embedded cover was judged unfit, with that cover taken out |
| **Input** | nothing is changed |
| **Reruns** | an album or file whose cover is already in `<outputDir>` is skipped, whichever way it got there (see [Reruns](#reruns)), so a rerun picks up where the last one stopped; what no cover was found for is kept in a [fail log](#the-fail-log), which `-f` retries alone and `-k` leaves alone |
| **Logs** | `logs/find-covers/find-covers-failed-<inputDir's name>.tsv` in the medialib data directory |
| **Network** | the cover catalogues (`coverSearch`), or under `-A` the language model's server instead |

## Albums

A folder whose tracks are numbered the way a CD is ripped is an **album**: it
holds at least two audio files, and most of their names open with a track
number — `01 Title`, `1-03 Title`, `CD2-04 Title`, `03. Title`, `Track 07`.
Where the names carry no numbers, the first and last track tagged with a track
number and the same album make it one too. A name opening with a four-digit
year (`2019-05-01 Episode`) is no track number.

Files too long or too chaptered to be tracks make no album, whatever their
names say. The folder is a series whose every file is an episode — or a
volume ripped a CD to a file — and each is looked for by itself, when:

- the first and the last file each run longer than **30 minutes**
  (`findCoversEpisodeMinutes`), or each hold **3 chapters or more** — both
  ends are asked, so one long closing track leaves an album an album;
- or all of the files together run longer than **5 hours**
  (`findCoversSeriesHours`), at 10 minutes or more each on average. A CD holds
  80 minutes, so many hours are no one album; an audiobook ripped from its
  CDs is as long, but in tracks of a few minutes, and stays one.

Both settings go in the [settings file](../settings.md); `0` switches that
test off. A length or chapter count that cannot be read counts as neither.

An album is looked for **once**, by its folder's name and its tracks' tags,
and what is found is written as one image for the whole folder:
`folder.jpg`, or `folder.png` when a PNG is what was found. Nothing is
embedded and no track is copied.

An album is left alone when its folder holds an image named as a cover — a
name with `cover`, `folder`, `front` or `albumart` in it. Whether its tracks
carry covers of their own does not matter: a folder without that image is
looked for even when every track carries one. `-i` looks past that image as
well.

`-t` turns this off: the tracks of an album are then looked for one by one,
like any other file.

## Other files

Any other audio file is looked at, except (a cover too small to count aside,
see [below](#small-covers)):

- one in a format that cannot carry a cover (only Opus, Ogg, FLAC, MP3 and
  MP4 — `.m4a`, `.m4b` — can) — unless `-s` writes its cover beside it;
- one that already carries a cover of its own;
- one whose **own folder** holds an image named as a cover, or an image
  sharing the file's name (`track.jpg` beside `track.mp3`). That image is
  taken as its cover, since the converters would embed it. Only the file's
  own folder counts, not the folders above it. With `-i`, those images are
  ignored and such a file is looked for as well;
- one shorter than `-l <minutes>`, or smaller than `-z <megabytes>`. Both
  allow a fraction and are off by default. A file whose length cannot be read
  is still looked for. Albums are not held to either.

What is found is embedded in a copy of the file. With `-s` it is instead
written beside where the file lies, as an image named after it — `track.jpg`
(or `.png`) for `track.mp3` — and the file itself is not copied.

### Series of episodes

A folder is a **series of episodes** when its files are too whole to be an
album's tracks (above, whether or not they are named like tracks), or when
most of them are named the way podcast downloads are: opening with a date
(`20240105 Title`, `2024-01-05 Title`) or ending in a YouTube id
(`Title [aB3_x-9QzK1]`). Each episode is looked for **twice**, and gets both
where both are found:

- **The episode's own image** is embedded, or written beside it under `-s`,
  as above.
- **The series' artwork**, the same for every episode, is never embedded: it
  is written once as the folder's `folder.jpg` (or `.png`), where media
  players and the converters read it for every episode. Once it is there,
  the episodes after it are no longer looked for it.

A series is looked for **as a whole**, not episode by episode:

- What it is (a podcast, an audio drama, ...) is decided once, on its first
  episode, and holds for all of them.
- The catalogues are asked for each episode's own image, and for the
  series' artwork (their `show` rows, matching the show's name rather than
  the episode's title) until one has it.
- Under `-A`, the episodes are put to the language model **in one search**
  (with the catalogues skipped, see [The search](#the-search)), up to 20
  episodes at a time (fewer for a model with a small context window; `coverSearchBatch` sets the most,
  see Batching in [models.md](../models.md)), together
  with the series' artwork where that is still missing. The model visits
  the show's pages once and answers which image belongs to which episode,
  and which is the series'. It is told the files may instead be separate
  works that only share a folder (books by different authors, say): where
  it finds no show that holds them, it looks for each one's own cover and
  gives no series artwork. Each episode's images are then judged on sight
  separately, as for any other file. A model can be wrong about which
  image is whose.

A folder of unrelated files is no series, and each of its files is still
looked for by itself.

The folder's cover image is the series', not the episode's own cover: it
neither leaves an episode alone in the input nor counts as one done in
`<outputDir>`. Only an image named after the episode, or a cover it carries,
does. An episode only the series' artwork was found for is therefore looked
for again on a rerun.

### Small covers

A cover under **0.25 megapixels** (smaller than 500×500) does not count:
whether it is embedded or the image beside the file or album, it is looked for
anyway, to replace it. The same threshold holds for what is found: a cover
under 0.25 megapixels is never written. A small cover is therefore not replaced
by another small one, even a slightly larger one, and a file or album without a
cover gets none when only small ones are found. The run lists these under what
only a small cover was found for. A cover whose size cannot be read is kept.

`-m <megapixels>` moves the threshold — `-m 1` looks past anything under
1000×1000, `-m 0.09` only past covers under 300×300 — and `-m 0` keeps every
cover and writes any found, whatever its size.

Unlike [`convert-audio`](convert-audio.md#cover-art), there is no rule that
leaves album tracks out, since nothing is written next to the input. `-n`
lists the albums and files a run would look for and stops there.

## The search

The search is the same one [`concat-audio`](concat-audio.md#chapters-and-cover)
and [`convert-audio`](convert-audio.md#cover-art) fall back on at the end of
their own cover search:

- An album, and a file that is the **only audio file in its folder**, are
  looked for by the folder's name and the tracks' tags, the way `concat-audio`
  looks for a book. Whether that is a music album, an audiobook or something
  else is read off the tags' genre, the folders' names and the total length.
- Any other file is looked for as a track, by its own name and tags, the way
  `convert-audio` looks for one.

Where it lies under `<inputDir>` is a clue as well. Every folder between
`<inputDir>` and the album or file — `Jazz / Kites / Paper Sky / CD1` — is
handed to the search: the folders above its own as names that may be its
artist or author, and the whole path to the language models asked under
`-A`. An album split into disc folders (`CD1`, `Disc 2`, `Disk 01`) is
looked for by the folder above the disc, the album's own, with the one above
that as its artist.

Without `-A`, the cover catalogues are asked, and only they. Under `-A` they
are skipped: a language model that can search the web is asked straight
away, and a model that can see pictures judges the images it found (the
`cover-search` and `cover-look` tasks in [docs/models.md](../models.md)).
That model is told each image's size as found and ranks it by the detail it
really holds: a small picture blown up to a large size (blurry throughout,
or made of a few large blocks of flat colour) or set in the middle of a
large canvas is fake high resolution, ranked below any sharp image and not
taken when it is clearly fake. Nor does it take a placeholder a site made up
for want of a cover — the title or author in a plain font on a uniform
background, with no artwork — though a cover whose own design is lettering is
judged like any other. The model finds what the catalogues would, and is sooner for not waiting on
them first. Where no model can be had for both tasks, the run says why and
asks the catalogues instead. The same settings switch these steps on and
off: `coverSearch`, `coverSearchLlm`, `contentKindLlm`. A run with
`coverSearch=off` and no model to search with straight away is refused.

`-P "<text>"`, with `-A`, gives your own instructions for which cover is
preferred, such as "the original edition's" or "the printed book's, not the
audiobook's" ([what `-P` does and does not do](../models.md#your-own-instructions--p)).
Both the search and the look are given them. A cover of another recording is
still turned down, and so is one that is clearly fake.

## What is written

A cover embedded is recompressed the way `convert-audio` recompresses one,
into a copy of the file that keeps the source's modification time. A cover
written as an image is kept as found when it is a JPEG or PNG, and turned
into a JPEG otherwise. Nothing else is written: where no cover was found, or
it could not be written, there is nothing for that album or file.

The run ends with what no cover was found for, and a tally of what was looked
for and what was skipped.

## Reruns

Before anything is looked for, `<outputDir>` is checked for a cover it
already has, whichever way an earlier run (with or without `-s` or `-t`), or
anything else, put it there. A file is skipped when, in its folder under
`<outputDir>`:

- there is an image named as a cover (`folder.jpg`, `cover.png`, ...) —
  except for an episode, whose folder image is its series' (see
  [Series of episodes](#series-of-episodes));
- there is an image named after it (`track.jpg`);
- there is a copy of it, in any audio format (`Book.m4b` for `Book.mp3`),
  that carries a cover. A copy without one does not count, and is replaced
  if a cover is found.

An album is skipped when its folder under `<outputDir>` holds an image named
as a cover, or when every one of its tracks would be skipped by the rules
above.

`-R covers` looks past all of these: what has a cover in `<outputDir>` is looked
for again, and the new one takes the place of the old. Where none is found, the
old one stays ([more on `-R`](generate-chapters.md#making-them-again--r)).
An image in the input is not looked past by it; that is `-i`.

What a run found no cover for is looked for again on a rerun, unless `-k`
says otherwise (see below).

## Judging the covers there are (`-j`)

`-j` searches for nothing. It judges the covers the input already has, by
the same rules a cover the search finds must meet:

- **Size:** a cover under the `-m` threshold (0.25 megapixels by default) is
  unfit.
- **On sight, under `-A`:** a model that can see pictures (the `cover-look`
  task) is shown the cover and asked what it is asked about a cover the
  search found. Is it this recording's cover art, and not a banner, author
  photo or screenshot? Does it really hold the detail its size claims, or is
  it a small picture blown up, or set in the middle of a large blank or
  patterned canvas? It is told the same things about the recording that it
  is told during a search. Where no model can be had, or its answer is no
  verdict, only the size is judged and the cover is kept. With `-P`, a cover
  your instructions rule out is unfit too.

What is judged:

- each folder's cover image (`folder.jpg`, `cover.png`, ...): an album's,
  a book's or a series';
- each file's image named after it (`track.jpg` beside `track.mp3`);
- each cover a file carries embedded.

A file shorter than `-l` or smaller than `-z` is left alone. So is a file
whose copy is already in `<outputDir>`, so a stopped run carries on where it
stopped. A file in a format whose cover cannot be taken out is also left
alone. Only Opus, Ogg, FLAC, MP3 and MP4 covers can be taken out.

What is unfit is handled the way the input's read-only rule allows:

- An **embedded** cover is taken out of a copy of the file, written at the
  same relative path under `<outputDir>`. The copy keeps the source's
  modification time. Move it back over the original to drop the cover.
- An unfit **cover image** is listed at the end of the run with why. It is
  not deleted, so remove it by hand.

A cover judged fit leaves nothing behind. `-n` lists the covers a run would
judge. `-f`, `-i`, `-k`, `-s` and `-t` concern the search and are refused
with `-j`. The fail log is neither read nor written.

## The fail log

Every album and file a run wrote no cover for is listed in a fail log,
one per input folder, named after it:
`logs/find-covers/find-covers-failed-<name>.tsv` in the medialib data
directory. Where another input folder of the same name already has that
file, the log is numbered: `find-covers-failed-<name> (2).tsv`. The log
names the input folder it belongs to on a `# input:` line.

It is kept up to date while the run goes, so a run that is stopped leaves
it listing everything it got through. Something listed drops off it once a
cover is written for it, or once one is found in `<outputDir>`. When
nothing is left, the file is removed. A dry run (`-n`) does not write it.

One tab-separated row for each, with these columns:

| Column | What it says |
| --- | --- |
| `when` | when it was last looked for, as local date and time |
| `what` | its path under `<inputDir>`: an album's folder, or the file |
| `kind` | `album`, `book`, `episode` or `track` |
| `outcome` | `no cover found`, `only a cover under the minimum found`, `a cover found but not written`, or, for an episode, `only the series' artwork found` |
| `search` | `code` where only the cover catalogues were asked, `AI` where only a language model searched the web (under `-A`), `code+AI` where both were, `none` where nothing could be asked |
| `catalogues` | the catalogues asked, with the site each is on: `itunes (itunes.apple.com), deezer (api.deezer.com)` |
| `model` | the model that searched, or `not asked:` and why (no `-A`, the setting is off, no vision model, ...) |
| `model sites` | the sites of the pages the model found images on |

A rerun then does one of three things:

- **By default**, it looks for everything without a cover in `<outputDir>`,
  the failed ones included.
- **`-f`** looks for what the log lists and nothing else, for example after
  `-A` was added or the provider table was changed.
- **`-k`** leaves what the log lists alone and looks for the rest, carrying
  on where the last run stopped without searching the failed ones again. The
  closing tally counts them as `failed before`.

`-f` and `-k` cannot be given together. The log is matched by path, so an
album listed by a run without `-t` is not matched by a `-t` run, which looks
for its tracks one by one.

---

**Options:** `find-covers -h` lists every option and its default.
**Shared rules:** [file safety](../file-safety.md) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
