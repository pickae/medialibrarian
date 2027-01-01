# Requirements in detail

The list of what to install is in the [README](../README.md#requirements); this
page is what the commands do about it.

## Missing tools are refused up front

Each command checks the external tools it is about to drive **before it touches
anything**, and refuses the run naming *every* missing one at once, what it is
needed for and how to install it. The list is **what this run needs**, not
everything the command can ever use: `ingest-books -t` asks for Calibre alone,
and `convert-comics` only asks for `unrar` when the input actually holds a
`.cbr`.

## …unless the run can do its job anyway

Only a tool whose absence would spoil the output, or silently drop part of it, is
worth refusing over. The rest say what they cannot do and the run goes on:

| Missing | What happens instead |
| --- | --- |
| `dovi_tool` (or `mkvmerge`) | the Dolby Vision file is left exactly as it came in, and a dual-layer profile 7 source is re-encoded as plain HDR10 |
| `hdr10plus_tool` (or `mkvmerge`) | an HDR10+ source is re-encoded as plain HDR10, with a warning naming the missing tool |
| poppler (`pdfinfo`/`pdfimages`/`pdftoppm`) | the PDFs that therefore cannot be inspected are reported |
| `nvidia-smi` | commentary is transcribed, and books are narrated, on the CPU |
| `av1gpu` | `convert-images` encodes AVIF on the CPU with ImageMagick |
| `flock` | progress is printed one line per item, without its `[n of total]` position |
| `wc` | the books census leaves its word and character columns blank, and `read-library` reads in name order instead of longest-first |
| Calibre's `ebook-convert` | a book whose metadata does not state its language is narrated in the engine's default, and the reading queue is ordered by file size rather than by length |
| `ffsubsync` **or** `pipx` | **both** subtitle producers are skipped together |
| `subcleaner` | downloaded subtitles keep the adverts they came with |
| Subtitle Edit's `seconv` | a film's picture subtitles stay pictures, rather than being read into text |
| `tesseract` | `ingest-papers` lists a scan without text as not identified, unless a vision model reads it (`-A`) |
| `qpdf`, **or** both `tesseract` and `paddleocr` | `ingest-papers -O ocr` is skipped instead of adding a searchable text layer to scanned PDFs |
| `jbig2`, `jpegtran`, `opj_compress` | `ingest-papers -O ocr` and `ocr-documents` leave the page images it would store smaller with them as they are |
| `verapdf` | `ingest-papers -O ocr` and `ocr-documents` do not mark their PDFs as PDF/A and PDF/UA |
| `AtomicParsley` | the podcast episodes that arrive as m4a get no cover art |

Subtitles are all-or-nothing on purpose: a downloaded subtitle is usually cut for
a different release and a whisper transcript is only as trustworthy as the
alignment that proves it matches the audio, so neither is worth muxing in
unaligned. `ffsubsync` is what decides that and `pipx` is what runs the two
producers, so missing either skips subtitle downloading *and* commentary
transcription together, and everything else runs normally.

## Whisper and subliminal, installed or not

Transcription runs whisper-ctranslate2, telling speakers apart WhisperX, and
subtitle downloading subliminal. Each is used where it is installed, found the
way [ffmpeg is](#which-ffmpeg-a-run-uses): the one on `PATH`, then those in
`$HOME/.local/bin`, `/opt/homebrew/bin` and `/usr/local/bin`, the first that holds
everything needed of it. To install them:

```bash
pipx install whisper-ctranslate2
pipx inject whisper-ctranslate2 "av<19" nvidia-cublas-cu12
pipx install --python 3.13 --fetch-missing-python whisperx
pipx install subliminal
```

The second line is needed: whisper-ctranslate2 cannot open audio with the PyAV it
installs by itself. WhisperX installs on nothing newer than Python 3.13, a
standalone build of which pipx downloads if the host has none.

One that is not installed, or whose installation lacks something it needs, is run
from pipx's cache instead. pipx builds that the first time it is used - for
WhisperX some 7 GB, PyTorch with it - and builds it again every two weeks. Runs
that need WhisperX meanwhile wait for the build, and one that was interrupted is
built anew.

## Telling speakers apart

`transcribe-audio -d`, and commentary transcription by default, put every line
down to its speaker with WhisperX and pyannote's
`pyannote/speaker-diarization-community-1` model. WhisperX is best
[installed](#whisper-and-subliminal-installed-or-not). The model is gated on
Hugging Face, so once:

1. make a Hugging Face account, and a read token under Settings, Access Tokens;
2. accept the conditions on the model's page,
   `huggingface.co/pyannote/speaker-diarization-community-1`;
3. put the token in the settings file as `huggingFaceToken=hf_...` - a secret,
   so the file must be readable by you alone ([settings](settings.md)).

The token is handed to WhisperX in its environment, never on its command line.
Without it `transcribe-audio -d` is refused and commentaries are transcribed
without speakers.

## A TeX for `ocr-documents`

Only `ocr-documents` recreating a document (`-f tex`, `-f html` or `-f epub`)
needs one, and it climbs a fallback ladder of local
installations — preferring the fullest local TeX Live / MacTeX installation
(highest `kpsewhich` package coverage, such as `texlive-full`) over minimal
installs or Tectonic — also for the HTML page and the EPUB 3 book
`-f html`/`-f epub` writes, whose formulas are MathML and need no TeX of their
own: the TeX typesets every page once to check what the model wrote before
anything is rendered.

**TeX Live full** is the recommended installation, because it includes
`newcomputermodern` and domain packages (`mhchem`, `siunitx`, `listings`,
`tcolorbox`, `chemfig`, `circuitikz`, `tikz-cd`, `linguex`, etc.) that the AI
can select when a document needs them. On Debian and Ubuntu:

```bash
sudo apt install texlive-full
```

If disk space is tight, a smaller Debian/Ubuntu set still covers most
documents:

```bash
sudo apt install texlive-luatex texlive-latex-extra texlive-pictures texlive-science texlive-fonts-extra texlive-lang-european texlive-lang-french texlive-lang-german
```

`texlive-lang-*` is needed for the languages of your documents; without one,
its text is hyphenated as English. `texlive-fonts-extra` brings New Computer
Modern and is large; without it the document is set in Latin Modern. MacTeX,
MiKTeX, TinyTeX, or [Tectonic](https://tectonic-typesetting.github.io) (a
single program that downloads the packages it needs) work as fallbacks. Set
`latexOverride` to pin one engine binary or `latexLadder` to customise the
searched directories ([settings](settings.md)).

## Keeping them up to date

The tools come from half a dozen places - apt, a snap, pipx venvs, the
environments `pipx run` caches, cargo, GitHub release binaries and checkouts
built by hand - and each is updated its own way. `tools/update_deps.py`, in a
checkout of this repository, does all of them:

```bash
tools/update_deps.py -n
```

checks every source and prints what is out of date, changing nothing. Without
`-n` it prints the same report and asks before it updates anything (`-y` to not
ask). `--only` and `--skip` take step names (`-h` lists them), and `--no-sudo`
leaves out what needs root: the apt packages, a snap, an ffmpeg under `/opt`.

It updates only tools these commands use, and only ones already installed, each
through whoever installed it: pipx for a pipx venv (a nightly yt-dlp with
`--pre`), cargo with the features a binary was built with, a fast-forward for a
checkout (one with local commits is left alone), after which av1gpu is rebuilt.
Along the way:

- **downloads are verified** against the SHA-256 GitHub records for each release
  asset, and the release's own checksum file where it has one;
- **a new build must still do what the old one did**: a new ffmpeg keeps every
  encoder the old one had, a new av1gpu every option, or it is not installed;
- **the old binary is kept** beside the new one as `<name>.<old version>.bak`,
  and the swap is a rename, so a run that is using the old one carries on;
- **a pipx venv in use is left alone**, to be updated once the run is over;
- **major releases are held** for cargo tools and DuckDB until `--allow-major`;
- **a pinned pipx venv stays as it is**: one held with `pipx pin`, or installed
  with a version bound such as `ruff==0.16.5`.

Besides the tools a command checks for, it also updates the packages beets'
plugins need for `ingest-music`: the Discogs client, as the
`python3-discogs-client` apt package or inside a pipx-installed beets.

exhale and the VapourSynth stack for `convert-video -u` are not updated by it:
exhale is built by hand, and VapourSynth is held at R79 on purpose.

## Running on a Mac

Everything here is written to work on macOS and nothing is written *only* for
it. This is aspirational — no Mac has run it — so report anything that does
not hold.

Three things are **not** solved and will bite:

- **No NVENC.** Hardware **decode** goes through VideoToolbox, but
  **encoding** is the software profiles (`av1Svt`, `x265`): the `*Nvenc`
  profiles need an NVIDIA card and refuse up front.
- **A case-insensitive filesystem.** APFS is case-insensitive by default, so a
  rename that only changes case, and two files that differ only in case, do not
  behave as they do on Linux. Keep the library on a case-**sensitive** volume.
- **Unicode normalisation.** macOS hands back decomposed (NFD) filenames, so a
  name with an accent is not byte-identical to the same name written on Linux.
  Nothing here re-normalises, so a library shared between the two can hold what
  looks like the same folder twice.

macOS, like Windows, has no RAM-backed filesystem, so the RAM scratch lands in
`$TMPDIR` on a normal disk; a RAM disk mounted by hand works if
`ramScratchBase` points at it.

## Which ffmpeg a run uses

Every command that drives `ffmpeg` settles on one build before it starts and puts
it at the front of that run's `PATH`, so the whole run uses it — the command
itself, the parallel workers it spawns and the commands it calls. Whatever is on `PATH` wins: an
ffmpeg you put there is a deliberate choice. A run whose `PATH` has none — a cron
job, a systemd unit, a file-manager action — falls through to `$HOME/.local/bin`,
`/opt/homebrew/bin`, `/usr/local/bin`, `/opt/ffmpeg/bin` and
`/opt/ffmpeg-essential/bin`, where a
hand-installed or Homebrew build goes, and last `/usr/bin`. Set
`ffmpegOverride` to an absolute path to pin one outright. `ffprobe` comes from the
same build, and a choice that is **not** what your own shell would have run is said
in the output; the ordinary case is silent.

[`convert-video`](commands/convert-video.md) goes one step further and asks each candidate
whether it can do what the chosen preset needs — and on an SVT-AV1 preset it
may encode one file's video on another of those builds, the SVT-AV1 fork that
suits that file (see its [Which ffmpeg](commands/convert-video.md#which-ffmpeg)),
so keeping SVT-AV1-HDR and SVT-AV1-Essential builds side by
side in the places above is useful — and
[`ytdlp`](commands/ytdlp.md) asks each one whether it runs at all, then names the winner to
yt-dlp, which would otherwise search `PATH` for a build of its own.

> **Windows:** [`ytdlp`](commands/ytdlp.md) is the one that cares where it runs: it
> recognises a Windows-style host and translates the paths it hands yt-dlp, and
> `-s windows` / `-s linux` decides that outright.
