# Media management commands

Command-line tools for ingesting, transcoding and tidying up personal media
libraries — audiobooks, music, movies, comics and image galleries.

Comfort features for better automated UX around well maintained tools (see dependencies),
designed to use the whole machine to speed things up.

Each is an installed command. From a checkout, `pip install .` puts all twenty-five
on your PATH. The per-machine files — the `data/` tables, the `logs/` logs —
live in **the medialib data directory**: `~/.local/share/medialib` (or
`$XDG_DATA_HOME/medialib` if it is set), the checkout itself under
`pip install -e .`, or wherever the environment variable `CLI_SCRIPT_DIR`
points.

## At a glance

Each command has a page of its own, laid
out the same way: what it does and its usage line, an *at a glance* table (what it
takes and writes, whether it changes the input, what a rerun does, whether it
reaches the network), then the details, and at the foot the shared rules that
apply to it.

### Audio

| Command | Does |
| --- | --- |
| [`concat-audio`](docs/commands/concat-audio.md) | One audiobook file per input subfolder, with chapters and thumbnail |
| [`convert-audio`](docs/commands/convert-audio.md) | Spoken-word audio → low-bitrate Opus, AAC or xHE-AAC |
| [`convert-and-concat`](docs/commands/convert-and-concat.md) | The two above chained, makes files for mobile usage |
| [`transcribe-audio`](docs/commands/transcribe-audio.md) | Audio and video → whisper transcripts |
| [`find-covers`](docs/commands/find-covers.md) | Covers looked for online for audio files and albums that lack one or carry a small one, embedded in copies or written as images |
| [`generate-chapters`](docs/commands/generate-chapters.md) | Chapter marks and titles for spoken word, by a language model reading the transcript |
| [`cue-to-chapters`](docs/commands/cue-to-chapters.md) | A `.cue` sheet → an OGM chapter file |
| [`ingest-music`](docs/commands/ingest-music.md) | Ingests a clean lossless FLAC library |
| [`ytdlp`](docs/commands/ytdlp.md) | Download tables of podcast feeds as audio or video |

### Video

| Command | Does |
| --- | --- |
| [`convert-video`](docs/commands/convert-video.md) | Re-encode a video library (AV1/x265 + Opus) |
| [`ingest-movies`](docs/commands/ingest-movies.md) | Sort, clean and improve a movie library in place |
| [`ingest-series`](docs/commands/ingest-series.md) | Sort, name and improve a TV-show library in place |
| [`videoserver-sync`](docs/commands/videoserver-sync.md) | Carry watched films and episodes, ratings and the watchlist between Plex, Jellyfin, Letterboxd and Trakt |

### Books, comics and images

| Command | Does |
| --- | --- |
| [`ingest-books`](docs/commands/ingest-books.md) | E-books → clean, uniform epub/pdf library |
| [`ingest-papers`](docs/commands/ingest-papers.md) | Folder of PDFs → Zotero library: identified, named, no duplicates |
| [`ocr-documents`](docs/commands/ocr-documents.md) | Scanned PDFs, DjVu files and page images → searchable PDFs or DjVu, or LaTeX projects, HTML pages or EPUB 3 books, with the drawings in TikZ |
| [`read-library`](docs/commands/read-library.md) | E-books → audiobooks (Opus + lossless), read aloud by a TTS engine |
| [`convert-comics`](docs/commands/convert-comics.md) | `.cbr`/`.cbz`/`.cb7`/`.cbt`/`.cba`, `.rar`/`.zip`/`.7z`/`.tar`/`.ace` of page images and comic PDFs → `.cbz` of AVIF pages |
| [`convert-images`](docs/commands/convert-images.md) | Batch image → AVIF / WebP / JPEG XL (or back to JPEG) |

### Names and folder structure

| Command | Does |
| --- | --- |
| [`clean-folder-structure`](docs/commands/clean-folder-structure.md) | Apply name cleaners across a folder tree |
| [`clean-folder-structure-adb`](docs/commands/clean-folder-structure-adb.md) | The same cleaning on a phone over adb, renaming on the device |
| [`find-fragment-candidates`](docs/commands/find-fragment-candidates.md) | Report the recurring name fragments a library still carries |

### Library reports

| Command | Does |
| --- | --- |
| [`content-census`](docs/commands/content-census.md) | Census one or more libraries into one CSV per content type |
| [`content-census-bi`](docs/commands/content-census-bi.md) | Roll those reports up into DuckDB hypercubes and a pivot-table page |
| [`find-gaps`](docs/commands/find-gaps.md) | A tree of what is missing from the numbered, episode and dated runs |

**Every command prints its arguments, options and defaults with `-h`** (or
`--help`), which needs none of the media tools installed — so these pages are about
what the commands do and the rules they all follow, and name a flag only where it
changes what a command does.
`cue-to-chapters` is the one exception: it takes two file names and no options,
so any argument list but those two prints its usage and fails.

Every one that
renames files follows the same "never clobber, never lose a file" rules,
described under [File safety](docs/file-safety.md). What they print, and the `-v` and
`-q` that set how much, is described under
[What a run prints](docs/output.md).

Every option has both forms: `-j 8` and `--jobs 8` (or `--jobs=8`) are the same
option. Abbreviations are not accepted — `--job` is not `--jobs` — so a new
option can never change what a command you already type means.

## Built to use the whole machine

**These commands are written for an enthusiast desktop, and try to keep all of
it busy** — a many-core CPU, a large NVIDIA GPU, plenty of RAM, fast disks and a
network connection — rather than leaving most of it idle while one part works:

- **GPU first, CPU as the fallback.** Where a job has a GPU road, it takes it:
  AVIF pages and images go to the card through av1gpu, video can encode on
  NVENC and upscale on TensorRT, whisper transcribes on CUDA. Without the GPU,
  or for the pieces it declines, the same job runs on the CPU and still
  finishes.
- **Different resources at the same time.** Work that leans on different parts
  of the machine is overlapped instead of queued: GPU transcription beside CPU
  transcodes, remuxes to disk while the next film is still encoding, slow
  network lookups on a background thread while the local work carries on (see
  how [`ingest-movies`](docs/commands/ingest-movies.md) does it).
- **Parallel where it pays.** CPU-bound work is spread over the cores in jobs
  sized to them, and kept narrower where it would only fight a GPU job or
  another encoder for the same cores.
- **RAM before disk.** Heavy intermediate work is kept in RAM (`/dev/shm` /
  tmpfs) wherever possible, so only final outputs are written back to disk.
  Each run gets a scratch directory of its own in there, so several can run at
  once without sharing one.
- **Optional AI features.** When AI features are opted in, cloud requests
  are always parallelized but even local AI tries to take advantage of sending
  multiple requests [`models`](docs/models.md)

A smaller machine runs them too — just with the CPU roads and less overlap.

> **Platform:** these target **Linux**. **macOS** support is aspirational and
> untested (see [Running on a Mac](docs/requirements.md#running-on-a-mac)).
> Its CI job only runs when started by hand, because GitHub's hosted macOS
> runners are often unavailable and the job gets cancelled while waiting for
> one. On a Windows machine **WSL2** is the way to run them; native Windows is
> experimental, as the commands that drive the media tools expect a POSIX host.

## Requirements

- Python 3.11.4+, and three packages with it: `mutagen`, `numpy` and `pycountry` (the ISO 639 language tables), which the install brings in. An editable install made before a package was added does not get it on a pull; every command then refuses at startup and prints the `pip` (or `pipx runpip`) line that installs it
- A UTF-8 locale (accented/multibyte filenames are handled character-wise)
- Per-tool external dependencies (see each command's `-h` output). Across the set:
  `ffmpeg`, `mkvtoolnix`, `dovi_tool`, `hdr10plus_tool`, `mediainfo`, `ImageMagick`, `rsync`,
  `yt-dlp`, `fdupes`, `unrar`/`unzip`/`7z`/`tar`/`zstd`, `zip`, poppler-utils (`pdftoppm`,
  `pdfinfo`, `pdfimages`, `pdffonts`, `pdftotext`), `qpdf`,
  `whisper-ctranslate2`, `ffsubsync`, `tree`, `beets`, Calibre's `ebook-convert`,
  Ghostscript (`gs`), `duckdb`, [subcleaner](https://github.com/KBlixt/subcleaner),
  Subtitle Edit's [`seconv`](https://github.com/SubtitleEdit/subtitleedit/releases),
  `curl` (for TheMovieDB, Plex, Letterboxd, Trakt, the paper catalogues and the chapter model) and `wc`.
- `ingest-music` optionally uses `flac`, for beets' check of the ingested
  files for damage, and beets' Discogs client (`python3-discogs-client`, or
  `pipx inject beets python3-discogs-client` for a pipx-installed beets),
  for Discogs as a second source with the `discogsToken` setting.
- `ingest-music` needs sacd-ripper's `sacd_extract` only for a download that
  holds an SACD image, MakeMKV's `makemkvcon` only for a Blu-ray, and Python
  Audio Tools' `dvda2track` only for a PCM DVD-Audio disc; an audio CD image
  and an MLP DVD-Audio disc need nothing beyond ffmpeg (see
  [`ingest-music`](docs/commands/ingest-music.md#disc-images)).
- `ingest-movies` needs MakeMKV's `makemkvcon` only for a folder that holds
  a disc to rip (an `.iso`, or a `VIDEO_TS` or `BDMV` folder); MakeMKV is not in any distribution (see
  [`ingest-movies`](docs/commands/ingest-movies.md#disc-images)).
- `ingest-papers` needs a Zotero library on this machine, and `tesseract` only
  to read scans without text; `-O ocr` also needs `qpdf`, and reads better with
  a vision model or `paddleocr` (see
  [`ingest-papers`](docs/commands/ingest-papers.md#searchable-scans--o-ocr)).
- `ocr-documents` needs what `ingest-papers -O ocr` does, `ddjvu` (`djvulibre-bin`)
  only for DjVu inputs, `pdf2djvu` only for `-l djvu` output, and for LaTeX (`-l`) a
  vision model and any TeX: TeX Live, MacTeX, MiKTeX, TinyTeX or Tectonic (see
  [A TeX for `ocr-documents`](docs/requirements.md#a-tex-for-ocr-documents)).
  The HTML page and the EPUB 3 book `-l` can write too need no tool of their
  own - an EPUB is a zip of XHTML - but they ask the same vision model and the
  same TeX, which checks every page before it is rendered.
- `convert-audio -o xheaac` additionally needs
  [exhale](https://gitlab.com/ecodis/exhale), which ffmpeg cannot stand in for:
  it decodes the codec but does not encode it. No distribution packages exhale,
  so it has to be built (see [`convert-audio`](docs/commands/convert-audio.md)).
- `read-library` additionally needs a local
  [ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) checkout and
  a Python 3.10–3.12 to build its environment from; everything inside that
  environment is installed by the checkout itself (see
  [`read-library`](docs/commands/read-library.md)).
- `convert-video -u` additionally needs an NVIDIA GPU and a VapourSynth +
  TensorRT environment of its own, one piece of which has to be built (see
  [`convert-video`](docs/commands/convert-video.md)).
- `generate-chapters`, and `convert-audio`, `convert-video`, `ytdlp -i` and a
  full `ingest-movies` given `-A`, need a language model to ask: any server speaking OpenAI's chat protocol, local (Ollama, llama.cpp,
  vLLM…) or hosted, or Claude through the `anthropic` package (`pip install
  anthropic`) (see [Language models](docs/models.md#protocols)).
  Every other command uses one only when given `-A`, and only where one is
  set up ([Language models](docs/models.md#asking-for-it--a)).
- The GPU road for AVIF in `convert-images` and `convert-comics` is
  [av1gpu](https://github.com/maddog107/av1gpu), which has to be built (see
  [`convert-images`](docs/commands/convert-images.md#on-the-gpu)); without it
  they take the CPU road described under
  [Built to use the whole machine](#built-to-use-the-whole-machine).

What a run does when one of these is missing, what does not work on a Mac yet,
and which ffmpeg build a run picks are in
[Requirements in detail](docs/requirements.md). How to keep all of them up to date with
one command is under
[Keeping them up to date](docs/requirements.md#keeping-them-up-to-date).

## Settings

Logins, API keys and the knobs the commands are tuned with are environment
variables, read from the environment or from the settings file
`~/.config/medialib/settings`; `-x name=value` overrides one for a single run.
Where each is read from, which wins, and every setting with what it does are
in [Settings](docs/settings.md).

## File safety

Renaming never overwrites an existing file and never writes outside the input
and output folders you gave, and the renames skipped for safety are listed at
the end of the run. A run can be stopped at any point and still reports what it
did. The full rules, including which commands reach the network, are in
[File safety](docs/file-safety.md).

## Using with AI agents

The repository ships **agent skills** in [`.agents/skills`](.agents/skills):
short notes that tell a coding agent with a shell (OpenCode, Claude Code)
which command fits a request like "untangle this folder", and the safe order
to run it in - agree on the folder, preview, ask, apply, report. They point
to these docs and to each command's `-h` rather than repeating them.

**Inside the checkout** nothing needs setting up: OpenCode reads
`.agents/skills`, and Claude Code reads `.claude/skills`, which links to the
same skills. (On Windows the links need git's `core.symlinks` and Developer
Mode; otherwise use WSL2, as for the commands themselves.)

**From anywhere else**, point your tool at the checkout - a link or a config
entry, never a copy, so a `git pull` updates the skills too. With the
checkout at `/path/to/medialib`:

- **OpenCode**: add the folder to `~/.config/opencode/opencode.json`:

  ```json
  { "skills": ["/path/to/medialib/.agents/skills"] }
  ```

- **Claude Code** reads `~/.claude/skills` (OpenCode does too, so this one
  also serves both). Link each skill, and run it again when a skill is added:

  ```sh
  mkdir -p ~/.claude/skills
  for s in /path/to/medialib/.agents/skills/*/; do
      ln -s "${s%/}" ~/.claude/skills/
  done
  ```

Use one of the two for OpenCode, not both, or it finds every skill twice.

When the agent runs on the same local model server that the commands' `-A`
uses, the two share it; see
[Sharing a server with an agent session](docs/models.md#sharing-a-server-with-an-agent-session).

## License / credits

MIT — see [LICENSE](LICENSE). Use it, change it, ship it; there is no warranty.

Authored by David Ernst, qwen and claude opus.
