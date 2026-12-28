# `read-library`

Reads a whole library of e-books aloud into **two** audiobook libraries side by
side — one per format — using a local
[ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) checkout,
driven headless.

    read-library [options] <inputDir> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | a folder scanned recursively for e-books |
| **Writes** | `<outputDir>/opus/…` and `<outputDir>/flac/…`, each mirroring the book's name and sub-folder |
| **Input** | never modified |
| **Reruns** | resume: a book is either fully in the library or not in it at all, so an interrupted run costs at most the book it was reading |
| **Network** | the cover catalogues, for a book whose cover is missing or unfit (`coverSearch`); under `-A`, the [language model](../models.md)'s server instead, and for uncertain book languages (`bookLanguageLlm`) — whatever the checkout fetches for itself is the checkout's |

## Default behavior

With no options, a run:

- reads each book with the `xtts` engine in its own voice, on the GPU when there is one (`-V`, `-d`)
- **picks each book's language** from its metadata, then its text, falling back to English (`-l`)
- writes a 36 kbps mono Opus **and** a lossless FLAC of every book (`-b`, `-o`; [below](#the-two-libraries))
- judges each audiobook's cover, and looks online for one where it has none
  or an unfit one ([below](#the-cover))
- reads as many books at once as the free VRAM holds, longest first (`-j`)
- skips a book that is already in the library, unless `-R output` reads it again ([more on `-R`](generate-chapters.md#making-them-again--r))

`<in>/Fiction/Author/Title.epub` becomes `<out>/opus/Fiction/Author/Title.opus`
**and** `<out>/flac/Fiction/Author/Title.flac`. The narration is the checkout's;
this command is the library-level work around it — which books, in what order,
how many at a time, and what the run cost.

## Setup

It needs a local ebook2audiobook checkout, a Python 3.10–3.12 to build its
environment from, and [uv](https://github.com/astral-sh/uv) to build it with;
everything inside that environment is installed by the checkout itself.

| Setting | Default | What it is |
| --- | --- | --- |
| `-c <dir>` or `narrationHome` | `~/ebook2audiobook` | the checkout to drive |
| `-d <device>` | `cuda` with an NVIDIA GPU, `cpu` otherwise | where the model runs |
| `-e <engine>` | `xtts` | the TTS engine; voice cloning needs one that supports it |

## The two libraries

**Two files per book, both complete.** A 36 kbps mono Opus to listen to and a
lossless FLAC to keep, each with the book's chapter marks and its cover art in
it.

| Option | Opus copy | Lossless copy |
| --- | --- | --- |
| default | 36 kbps | FLAC |
| `-b <kbps>` | at that bitrate | FLAC |
| `-b 0` | none | FLAC |
| `-o` | 36 kbps | none |

**One folder per format, each a whole library.** `<out>/opus` goes on a phone and
`<out>/flac` on the archive disk, synced or backed up independently of each
other. The folder is the extension itself, so a book whose lossless copy could
only be the engine's own `.m4b` lands in `<out>/m4b` rather than among the FLACs.

## The cover

**Each audiobook's cover is checked once it is read**, before the Opus and
the FLAC are made from it, so both carry the same one. The engine gives it
the e-book's own cover where the e-book has one. That cover is judged by the
rules [`find-covers -j`](find-covers.md#judging-the-covers-there-are--j)
judges a cover by:

- **Size:** a cover under 0.25 megapixels (smaller than 500×500) is too small.
- **On sight, under `-A`:** a model that can see pictures (the `cover-look`
  task) is asked whether it is this book's cover art, and whether it really
  holds the detail its size claims. Without one, only the size is judged.

Where the audiobook has no cover, or one judged unfit, one is looked for
the way [`find-covers`](find-covers.md#the-search) looks for a book's:
in the cover catalogues without `-A`, and under `-A` by a model that
searches the web straight away, where one can search and one can look.
It is looked for as an audiobook, by the e-book's file name, the title and
author the engine tagged it with, and the folders it lies in.

`-P "<text>"`, with `-A`, gives your own instructions for which cover is
preferred, for the look at the engine's cover as for the search
([what `-P` does and does not do](../models.md#your-own-instructions--p)).

| What it had | What was found | What it gets |
| --- | --- | --- |
| a fit cover | (not looked for) | its own |
| none, too small, or unfit | a cover of 0.25 megapixels or more, larger than a small one it had | the cover found |
| too small | nothing larger | its own small cover |
| unfit on sight | nothing | no cover |
| none | nothing | no cover |

The cover found is recompressed the way `convert-audio` recompresses one
(`coverRecompressBytes`, `coverJpegQuality`). `coverSearch=off` turns the
catalogues off; the judging still runs. A check that breaks leaves the book
the cover the engine gave it, and the book is still written.

## Language and voice

**Each book's language is established, not assumed.** A TTS engine is *told*
what language its input is in and detects nothing, so a book read without that
is read out by an English speaker. The language comes from the book's own
metadata, and from its text when the metadata says nothing. When a
[language model](../models.md) is configured (`bookLanguageLlm`, on by
default) and a book's metadata disagrees with its text, neither answers (for
example a language outside the stop-word table), or the text is borderline
(such as mixed or bilingual prose), a ~2 KB excerpt together with the book's
title/metadata is checked by the `book-language` task, falling back to the
deterministic result if the model is unsure or fails - or the default voice
when the check itself breaks. `-l` sets one for
the whole run instead; a language the engine cannot speak is refused up front
rather than per book, hours into a queue.

**Voice cloning** is optional (`-V`):

| `-V` given | Voice |
| --- | --- |
| nothing | the engine's own |
| a **file** | cloned from it for every book: any audio or video file will do, in any format and any length |
| a **directory** | one voice *per language* (`deu.wav`, `german.m4a`, `de.mp3`, plus an optional `default.wav`): a cloned voice carries the accent of its sample, so a German book read by a clone of an English speaker is read with an English mouth for nine hours |

## Scheduling

- **The longest book is read first.** Every book's word count — very nearly its
  running time — is measured before the first one is narrated, so a nine-hour book
  cannot land at the back of the queue and hold the device on its own after
  everything else has drained. PDFs are measured with `pdftotext`, the rest with
  Calibre; without either, the queue falls back to file size, which reads an
  illustrated e-book or a scanned PDF as though it were long.
- **As many books at a time as the device has room for** (free VRAM ÷ 5 GB on a
  GPU, one on a CPU; `-j` overrides).
- **A book that produces nothing** is reported and the run carries on.

---

**Options:** `read-library -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[output never inside the input](../file-safety.md#the-output-folder-must-not-sit-inside-the-input) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[which ffmpeg](../requirements.md#which-ffmpeg-a-run-uses) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
