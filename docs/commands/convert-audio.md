# `convert-audio`

Transcodes spoken-word audio to Opus at a low bitrate — or to AAC or xHE-AAC —
carrying over chapters and cover art.

    convert-audio [options] <inputDir> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | a folder of audio (`.m4a`, `.opus`, `.m4b`, `.aac`, `.mp3`, `.mka`, `.ogg`, `.ogx`, `.flac`, `.wav`, `.mpga`), and of video whose soundtrack is wanted |
| **Writes** | the converted files under `<outputDir>`; with `-c`, the rest copied verbatim beside them |
| **Input** | file extensions lower-cased and `.jpeg` renamed to `.jpg`; nothing else is changed |
| **Reruns** | an up-to-date output is skipped (`-R output` encodes it again) |
| **Network** | online cover lookup for standalone tracks without a cover (`coverSearch`), Audible's chapter list for an audiobook with numbered chapters (`audibleChapters`), and under `-A` the language model's server (the cover search and chapters) |

## Default behavior

With no options, a run:

- writes **Opus at 46 kbps**, in mono or stereo as the source is, wider sources downmixed (`-e`, `-b`, `-d`, `-a`)
- re-encodes only what is at or above 90 kbps (50 kbps in a mono run; `-T`), or in a format not worth keeping, and **leaves smaller files out of the output** ([below](#what-gets-re-encoded); `-c` copies them)
- **splits long files** into chunks that encode in parallel, when that finishes the run sooner ([below](#what-gets-re-encoded))
- keeps the source's tags, those of the maker's own among them, such as `AUDIBLE_ASIN`
- carries chapters and cover art over, and copies images across ([below](#cover-art))
- names chapters that are only numbered from Audible's list, where the source says which audiobook it is ([how](generate-chapters.md#chapters-that-are-only-numbered))
- writes a transcript found beside a source into its output ([below](#transcripts)), and a chapter file found beside it ([below](#a-chapter-file-beside-a-source))
- **lower-cases file extensions in the input**, and renames `.jpeg` to `.jpg`
- runs one encoder per CPU thread (`-j`)

## What gets re-encoded

What gets re-encoded is decided per file:

| Input | What happens |
| --- | --- |
| at or above the re-encode threshold (90 kbps, 50 kbps in a mono run, or what `-T` names) | re-encoded |
| `mka`, a container `concat-audio` cannot join - a book of them copied through `convert-and-concat` would fail at the join | re-encoded |
| a video | its audio stream is extracted and converted like any other input |
| a video whose soundtrack is *already* a small enough Opus | stream-copied out of its container rather than encoded a second time into the same thing |
| anything else | small enough already: copied verbatim with `-c`, otherwise left alone |

**Long files** are split at quiet points into chunks that encode in parallel and
are transparently re-joined, with the original's metadata re-attached. Whether a
run splits anything, and which files, it decides for itself from the file sizes:
it splits only when that is expected to finish the whole run sooner than
encoding every file whole, and prints what it expects to gain when it does.
A file is cut into one chunk per encoder while each chunk would hold at least a
minute of audio, into fewer once it would not, and not at all when it is too
short for two; and nothing is cut unless the run is expected to finish at least
10 seconds sooner. So an album of songs is always encoded one song per encoder.
Both floors are the `audioChunkMinSeconds` and `audioChunkMinSavingSeconds`
[settings](../settings.md).

With `-g <depth>` the files under one folder are judged together, by their average
bitrate weighted by length: all of them are re-encoded or none is. `-u` adds that
they come out alike, so that they can be joined. Where they differ in format,
channel layout or sample rate, all are re-encoded whatever their bitrate, to the
widest layout among them, up to `-d`, and one sample rate. Opus files under the
threshold that differ in layout only are widened without encoding them again, with
`-c`. This is what [`convert-and-concat`](convert-and-concat.md#a-book-whose-files-differ)
uses.

## The re-encode threshold (`-T`)

The threshold is tuned to the 46 kbps Opus default - 90 kbps, or 50 kbps in a
mono run - and is wrong for a run that encodes at another rate: a `-b 120` run
judged against 90 re-encodes what is already at the rate it would encode at.
`-T` moves it for the whole run, judging every file of it against the value,
stereo and mono alike, and the `-g` folder verdicts read against it as well.

## Channels and bitrate

| Mode | Channels | Bitrate |
| --- | --- | --- |
| default | as the source, but at most stereo — a surround source is downmixed | 46 kbps |
| `-d mono` | mono | 32 kbps |
| `-d 5.1`, `-d 7.1` | as the source, but at most that layout | 46 kbps scaled up with the channel count (106 for 5.1) |
| `-b <kbps>` | — | that bitrate |
| `-a` (adaptive) | the source's own count, decided per file, up to `-d` | the slightly higher spoken-word figure for that channel count, allowing for sound-effects. Cannot be combined with `-d mono` or `-b`, and turns long-file splitting off |

`-d` (`--downmix`) names the widest layout an output has: `mono`, `stereo`,
`5.1` or `7.1`. It is a ceiling, judged file by file: a wider source is downmixed
to it, a narrower one keeps its own channels. Only `mono` changes every file. The
output is meant for a phone, so stereo is the default.

Opus has one fixed layout per channel count. A source in a layout it lacks is
**padded** into the smallest one that holds every speaker, with silence in the
rest, unless that would be wider than `-d`:

| Source | `mono` | `stereo` | `5.1` | `7.1` |
| --- | --- | --- | --- | --- |
| mono | mono | mono | mono | mono |
| stereo | mono | stereo | stereo | stereo |
| 2.1, 3.1, 4.0, 4.1 | mono | stereo | 5.1, padded | 5.1, padded |
| 3.0, quad, 5.0 | mono | stereo | as it is | as it is |
| 5.1 | mono | stereo | 5.1 | 5.1 |
| 6.0, 6.1 (back), 7.0 | mono | stereo | 5.1, folded | 7.1, padded |
| 6.1 | mono | stereo | 5.1, folded | 6.1 |
| 7.1 | mono | stereo | 5.1, folded | 7.1 |
| wider than 7.1 | mono | stereo | 5.1, folded | 7.1, folded |

A fold to stereo leaves out the bass channel. AAC takes all of these layouts as
they are, and xHE-AAC is written in stereo at most.

The table is the Opus one: `-e aac` runs at 64 kbps by default and 48 kbps in a
`-d mono` run, and an AAC figure is not scaled up with the channel count the
Opus one is — a `-d 5.1` run of it stays at the rate the codec needs of speech.

## AAC (`-e aac`)

AAC-LC in a `.m4a`, which ffmpeg encodes itself, so there is no external
encoder to set up. Its chapters are a track in the `.m4a` rather than a tag,
exactly as for xHE-AAC, and a book of its outputs through
[`convert-and-concat`](convert-and-concat.md) joins into one `.m4b` the same
way. Long files split and re-join as they do for any other codec.

## xHE-AAC (`-e xheaac`)

xHE-AAC is the one output codec ffmpeg cannot produce — it decodes the codec and
has no encoder for it — so the audio goes out over a pipe to
[exhale](https://gitlab.com/ecodis/exhale), which reads WAVE on stdin and writes
a finished `.m4a`.

Two consequences worth knowing before using it:

- **A bitrate lands on the nearest preset.** exhale takes a *preset* about 12
  kbps apart rather than a bitrate, so a `-b` lands on the nearest rung and the
  run prints which — `-b 46` really encodes at 48.
- **Long books are always split.** One pass through the pipe cannot carry more
  than about 13½ hours of mono at 44.1 kHz, or half that in stereo, because WAVE
  states its length in 32 bits — so a book past that is always split, chunking
  being the only way to encode it at all.

Long files split here as they do for Opus, and a re-joined book is its source's
length to the sample.

### Setting up xHE-AAC

No distribution packages exhale, so it has to be built from its
[repository](https://gitlab.com/ecodis/exhale). A run that asks for this codec
without it says where to build it from and offers `-e opus` instead.

## Transcripts

A transcript beside a source, named after it (`<name>.srt`, `.vtt` or `.lrc`,
or with a language code in front: `<name>.en.srt`), is written into the output.
An Opus or FLAC file takes it as timed lyrics (LRC in the `LYRICS` comment),
which audio players show in step with the playback. Ogg has no subtitle stream
ffmpeg can write, so lyrics are how a transcript fits in an Opus file without
switching it to Matroska. An `.m4a` takes it as a subtitle track. An output
that carries a transcript already is left as it is.

## Chapters of very long files

An Opus or FLAC file holds any number of chapters at any time, but players built
on ffmpeg read only the first 999, and none that starts at 100 hours or later.
Where an output has such chapters, the run says how many. They are in the file,
and every command here reads them. `-e aac` writes an `.m4a`, where such players
show them all.

## A chapter file beside a source

A chapter file beside a source, named after it (`<name>.chapters.txt`, the OGM
rows [`generate-chapters`](generate-chapters.md) writes), is written into the
output. It wins over the source's own chapters, being made or corrected for
that recording. This is how a format with no place for chapters, such as raw
`.aac`, keeps the chapters `generate-chapters -w` left beside it. An output
already holding exactly those chapters is left as it is.

## Chapters for what has none (`-A`)

With `-A`, every output whose source has no chapters, and no chapter file
beside it, gets some, worked out by a
language model from a transcript of the speech, exactly as
[`generate-chapters`](generate-chapters.md) does it and with the same
settings. The transcript is the sidecar where there is one. Otherwise the
outputs are transcribed by `transcribe-audio` once all the encoding is done, and
that transcript goes into the output with the chapters. A source with chapters
of its own keeps them, with [better titles](generate-chapters.md#better-titles)
in the output, and those that are only numbered
[get names](generate-chapters.md#chapters-that-are-only-numbered). That happens
as each file is encoded; for files converted already it is `-O`'s work, as below. A rerun tries again only for
outputs that still have none. Without a usable model, `-A` is refused before
anything is encoded.

`-R chapters`, with `-A`, gives new chapters to the outputs that have some
already, and to those whose source has some. Nothing is encoded again, and the
transcript an output carries is used rather than made again. A chapter file
beside the source still wins. `-R output` encodes the outputs that are there
again and replaces each once the new one is complete. The old chapters go only once there are new ones,
and are kept as text under `logs/convert-audio/replaced/`
([more on `-R`](generate-chapters.md#making-them-again--r)).

`-P "<text>"` gives your own instructions for these chapters, as
[`generate-chapters -P`](generate-chapters.md#your-own-instructions) does; it
needs `-A`. The [online cover search](#cover-art) is given them too, for which
cover is preferred ([what `-P` does and does not do](../models.md#your-own-instructions--p)).

Files that need no converting are
[`generate-chapters -O`](generate-chapters.md#only-adding-or-only-improving--o)'s
work: it only adds chapters, or only makes their titles better. `convert-audio`'s
own `-O` names folders.

## Some folders of the input (`-O`)

`-O <folder>` converts only what is under `<inputDir>/<folder>`, into the
place a run over all of `<inputDir>` would put it. It may be given more than
once.

## Cover art

A converted file keeps the cover its source carries. An image beside it with
the same name (`track.jpg` / `track.webp`) replaces that cover. A folder image
such as `cover.jpg` or `folder.jpg` is copied across but **not** embedded: an
album's tracks would each carry their own copy of it, and for music
`ingest-music` already leaves the folder image players read.

A video's picture is never taken as its cover, so its soundtrack starts out
with none, and is looked for online like any other track.

A track with no cover is looked for **online** only when it is the odd one out:

| Searched | Not searched |
| --- | --- |
| at least 30 minutes long, or named with a leading `yyyymmdd` date or a trailing `[YouTube id]` | shorter, undated and without an id (album-style tracks) |
| no image in its folder | a folder image is there |
| most of the other tracks in its folder carry a cover, or it is alone | most of them carry none (the album case) |

The search works the way [concat-audio's](concat-audio.md#chapters-and-cover)
does: under `-A`, when a [language model](../models.md) is set up and
`contentKindLlm` is on (the `audio-content` task), the model classifies whether a track without a
`[YouTube id]` is a podcast, an audio drama, an audiobook, music or classical music from its folder
path, file name, tags, duration, and channel count; otherwise, or when the
model is unsure, it falls back to the length and stereo heuristic — a dated
name or 30–200 minutes in mono reads as a podcast, 30–200 minutes encoded in
**stereo** (not `-d mono`, and not a mono source under `-a`) reads as a full-cast
drama and is looked for where audiobooks are, and anything longer reads as an
audiobook. An answer is taken only when it is the same title. The
`coverSearch` and `contentKindLlm` [settings](../settings.md) switch these
steps off.

When those catalogues come up empty and the run is given `-A`, a language
model that can **search the web** (`cover-search` in [docs/models.md](../models.md)) is asked for the
episode's cover — told the show (from the album/artist tags and parent
folder), the episode title, the date (from the filename or tags), its tags
and what it probably is — and a model that **sees pictures** (`cover-look`)
is shown the candidates it found. Because a wrong cover on a track is worse
than none, the look **must accept** an image: if no vision model is
available, or it rejects every candidate, no cover is taken.
`coverSearchLlm=off` skips this step alone; `coverSearch=off` turns off every
online rung.

The search never costs a track its audio. It gets `llmItemSeconds` (five
minutes by default) per track, waiting for the model included, and a search
that runs out of time or fails is skipped with a warning; the track is written
without the cover it would have found. The tracks encoding at once share the
model's `llmJobs` request slots
([Parallel requests](../models.md#parallel-requests)), and when `llmServe` has to start the model's
server, the run starts it once for the encode and the rejoin and stops it
again before the transcripts, which need the GPU for whisper.

## Every conversion is measured

Every conversion is measured afterwards: an output that is not as long as its input is removed and named, and
the run ends non-zero — an encoder that stops early otherwise leaves a playable
file and a zero exit status.

---

**Options:** `convert-audio -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[output never inside the input](../file-safety.md#the-output-folder-must-not-sit-inside-the-input) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[which ffmpeg](../requirements.md#which-ffmpeg-a-run-uses) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
