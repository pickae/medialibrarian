# `transcribe-audio`

Transcribes a folder of audio and video with whisper, one transcript per input,
in a mirrored output folder.

    transcribe-audio [options] <inputDir> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | a folder of audio and video |
| **Writes** | one transcript per input under `<outputDir>`: the same sub-folder structure, a new extension |
| **Input** | never modified |
| **With `-l`** | an Opus, FLAC, `.m4a` or `.m4b` input also gets a copy under `<outputDir>` (same path and name) carrying its transcript as lyrics |
| **Reruns** | a transcript already present in the output is left in place, so only what is new is done |
| **Failures** | a file whisper wrote no transcript for (it exits 0 even when the GPU runs out of memory) is reported `failed` and leaves nothing behind; the run carries on, then exits 1, and a rerun tries that file again |
| **Network** | none, beyond whisper fetching a model the first time it is used - and, with `-d -A`, the model naming the speakers |

## Default behavior

With no options, a run:

- **picks the whisper model for the host**: the biggest the free VRAM holds, or `base` on the CPU, where it runs one 4-thread worker per 4 logical cores
- detects each file's language itself
- writes plain `.txt` transcripts (`-f`)
- transcribes only the first audio track of a video
- keeps a transcript already in the output

| Input | Transcribed from | Becomes |
| --- | --- | --- |
| `<input>/a/track.mp3` | the audio as it is | `<output>/a/track.txt` |
| `<input>/b/movie.mkv` | its **first audio track only** — the video stream and any further audio tracks are ignored | `<output>/b/movie.txt` |
| a video with no audio track | — | skipped, with a warning |

`-f` picks the format (`txt`, `srt`, `vtt` or `tsv`), and `-j` sets how many
transcriptions run at a time.

The transcript is made with whisper-ctranslate2. `whisperEngine=whisperx`
([settings](../settings.md)) makes it with WhisperX instead: the same models,
with every word aligned against the audio afterwards, so `srt` and `vtt` cues
start and end where the words do. It is a larger install (PyTorch, and an
alignment model per language, fetched the first time each is needed), and a
translation is not aligned.

## Who says each line (`-d`)

`-d` starts every line with who says it:

    Wenna Castellane: Welcome back to the show.
    Oriel Pask: Thanks for having me.
    Speaker 3: And I'm just here for the snacks.

The speakers are told apart by WhisperX (whatever `whisperEngine` says), which
puts each word down to the voice heard over it, so a line never mixes two
people. Under `-A` the `speaker-names` task ([models](../models.md)) is then
shown what the recording is — its path under `<inputDir>` — the transcript's
opening and a sample of each voice's lines, and names each voice from how it
introduces itself or is addressed and, where the model can search, from what it
finds out about the recording. Only a name it is sure of is used; any other
voice is `Speaker N`, numbered in the order the voices are first heard, and so is
every voice without `-A` or with `speakerNamesLlm=off`. A transcript that comes
out with a single name — one voice heard, or every voice named the same
person — has no names on its lines: they would say nothing.

| | |
| --- | --- |
| **Needs** | the `huggingFaceToken` setting ([requirements](../requirements.md#telling-speakers-apart)); without it `-d` is refused before anything is made |
| **Formats** | every one: in `txt` the line, in `srt`/`vtt` the cue, in `tsv` the text column starts with the name; with `-l` the embedded lyrics carry the names too |
| **GPU** | used when whisper can run on it, each run holding at least about 3.5 GB of the card; a run that fails there is tried again on the CPU |
| **CPU** | works, but telling the speakers apart there takes longer than the audio plays - hours for a feature-length recording - which is said when the run starts |
| **Reruns** | a transcript already present is kept as it is, so `-d` over a finished folder changes nothing - delete the transcripts to redo them |

## Embedding the transcript (`-l`)

`-l` writes, beside each transcript, a copy of the audio with the transcript
embedded: as timed lyrics (LRC, in the `LYRICS` tag) in Opus and FLAC, as a subtitle track in
`.m4a` and `.m4b`. Other containers and videos are only transcribed. The lyrics
are timed whatever `-f` is: with `txt` or `tsv` whisper is also asked for cues
and they are used for the lyrics only. A rerun with `-l` adds the copies a
transcript-only run left out; a copy that could not be written is reported and
the run exits 1.

---

**Options:** `transcribe-audio -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[which ffmpeg](../requirements.md#which-ffmpeg-a-run-uses) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
