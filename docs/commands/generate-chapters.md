# `generate-chapters`

Gives spoken-word audio and video chapter marks — start times and titles — that a
language model works out from a transcript of what is said.

    generate-chapters [options] <inputDir> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | a folder of audio and video |
| **Writes** | per input, under `<outputDir>` in the same sub-folders: `<name>.chapters.txt` (OGM chapter rows) and `<name>.srt`, the transcript |
| **Input** | never modified, unless `-w` writes the chapters into it, or beside it ([below](#into-the-files-themselves--w)) |
| **Reruns** | a chapter file already present is kept ([`-R chapters`](#making-them-again--r) makes it again); a transcript already present is reused |
| **Network** | the language model's server, wherever the settings point: on this machine or a hosted API; with `-O improve-chapters` also `api.audnex.us` (`audibleChapters`) |

## Two phases

1. **Transcribing.** Every input without a transcript goes through
   [`transcribe-audio`](transcribe-audio.md), and its
   transcript is kept in `<outputDir>`. A transcript some other recogniser wrote
   is used as it is: `<name>.srt`, `.vtt`, `.tsv`, `.json` (whisper's or the
   OpenAI transcription API's) or `.lrc`, in `<outputDir>` or beside the input.
2. **Chaptering.** The model reads each transcript and answers which lines
   chapters start on. All transcription is done before the model is asked
   anything, so whisper and a model on the same GPU never compete for it.

The model never writes a time. Every line it is shown has an id, it answers with
ids, and the times are the transcript's own. Each mark is then moved into the
pause before the first word.

## How the model is asked

A chapter list is a division of the whole recording, so it is made in three passes:

- **The outline** reads the whole transcript at once, as passages of about 20
  seconds, and divides all of it. It writes a short summary too. A transcript too
  long for the model's window (`llmContext`) is first summarised part by
  part, and the outline is drawn from those summaries. That way it still sees the
  whole recording, at a coarser grain. One longer than a day is divided a stretch
  at a time, each ending in the longest pause near its share.
- **The second look** takes each chapter start again, line by line, in the few
  minutes around it, with the whole outline and the summary beside it. It moves
  the start to the line where the new topic really begins, corrects a title that
  does not fit what is said there, or drops a start that turns out not to be a
  change of topic.
- **The review** reads the list as a whole - each chapter's start, length and
  title, your instructions, and no transcript. Where two starts are closer
  together than the shortest chapter, it chooses which of them stays. It also
  rewords titles that disagree with one another or with the instructions: a
  pattern kept to the end, numbers in order. A title the second look changed is
  shown with the outline's, so the review can choose between them or combine
  them. It cannot move or add a chapter, or drop one that is long enough, and a
  title it does not name stays as it was. It is one short request, skipped for
  fewer than three chapters.
- **The titles** are then [made better](#better-titles) as those of any chapter
  list are. Your own instructions switch this off, as the review has followed
  them already.

### Better titles

Every command that writes chapters under `-A` has a model look over their titles
at the end, in the same way wherever they come from: a recording, file names, a
cue sheet or the pages of a comic. This is the `chapter-titles` task. No start is
moved, and no title is made up:

1. **Repairs.** A title that the rest of the list shows to be misread, cut off or
   in another form is put right: "Kapitl Zwei" among "Kapitel Eins" and "Kapitel
   Drei", "Chapter 3 - Sand" among "Chapter 2: Rope" and "Chapter 4: Ice". A
   correction is taken only if every word it puts in stands in another title too
   and all figures stay. If the model wants to change more than half of the
   titles, none is changed.
2. **What all titles announce** is cut off: "Chapter Three: The Ferry" and
   "Drittes Kapitel Die Fähre" become "The Ferry" and "Die Fähre". That goes for
   any word for what the entries are - chapter, episode, book, part -, for a
   series' name with a number, and for bare numbers, in any language. The model
   only marks the words; they go where

   - most titles have them, and a name of their own beside them. "Chapter
     Three" alone stays;
   - they all announce the same kind of thing. Titles that show what belongs to
     what, such as series with their episodes, stay as they are.

With your own instructions (`-P`) the model words the titles as you ask instead,
and nothing is cut off. `chapterTitlesLlm=off` skips all of this.

**A recording made of parts**, such as several episodes in a row each with its
own segments, comes out as one flat list in which every part is divided the same
way:

    0:00:00  Episode 1
    0:00:56  <first speaker> on <subject>
    0:07:25  <second speaker> on <subject>
    0:27:26  Episode 2: Christmas Special
    0:28:24  <first speaker> on <subject>

- What opens a part, its greeting and introductions, is a chapter of its own from
  15 seconds up. It is numbered as it is announced, or else in order, and named
  where the part is announced by a name. A short request of its own asks for that.
- Results, credits and goodbyes at a part's end stay with its last segment, unless
  they run two minutes or longer.

A minimum you set with `-m` holds for the openings too. Speakers are named as the
transcript spells them: for names checked online, broadcast dates or another
pattern, give [your own instructions](#your-own-instructions).

`-l` steers how long a chapter usually is (8 minutes by default) and `-m` sets the
shortest one allowed (2 minutes). Of two starts closer together than that, the
review keeps one. When the model gives no answer the earlier stays, except at the
beginning: a short introduction gives way to the first episode, which then starts
at 0:00. To give a short introduction to a single recording a chapter of its own,
set `-m` below its length. `-m` takes fractions of a minute, so `-m 0.5` allows
chapters of thirty seconds.

## Your own instructions

`-P` tells the model where chapters start and how they are titled, where you want
them different from the default
([what `-P` does and does not do](../models.md#your-own-instructions--p)):

    generate-chapters -P "Let the chapters follow the speakers, and title each
    with the speaker's name and topic. Search online to make sure each speaker
    is named correctly." talks/ chapters/

Where your text and the built-in guidance disagree, yours wins. The answer's
form and the shortest chapter (`-m`) still apply.

A run with `-P` makes the model think harder. Over the `openai` protocol it
sends `reasoning_effort` set to `medium` where the plain run sends none. A
server that switches thinking off some other way has to have that setting
removed by hand. Claude goes from `low` to `medium` effort, and with `-P` it
may also search the web, up to five searches a request. Anthropic
bills those searches. A server behind the `openai` protocol cannot search on
its own, so it works from the transcript alone - unless you have an
[agent harness](../models.md#an-agent-harness), which `-P` requests then go
through.

A transcript does not say who is speaking, so the model works speakers out from
what they say: introductions, names, how they address each other.

## Only adding, or only improving (`-O`)

Without `-O` every input gets new chapters. With it, and `-A`, what an input
holds already decides. `improve-chapters` alone also runs without `-A`, and then only
takes [the names Audible has](#chapters-that-are-only-numbered):

| Phase | Inputs with chapters | Inputs without |
| --- | --- | --- |
| `add-chapters` | left alone | given chapters, as above |
| `improve-chapters` | their own chapters with [better titles](#better-titles) | left alone |
| both, separated by a comma | better titles | given chapters |

    generate-chapters -A -w -O add-chapters,improve-chapters talks/ chapters/

One chapter for the whole of a recording counts as none. `improve-chapters`
never moves a start. `-P` says how you want the titles.

### Chapters that are only numbered

Chapters such as "Chapter 12" are given names in three steps, each for what the one
before left without one. They are the same in `convert-audio`, `concat-audio` and
`convert-and-concat`, and with `-O improve-chapters` here and in `concat-audio`.
Videos are left out.

1. **Audible's own list**, with or without `-A`. It is looked up under the
   recording's Audible number (ASIN), which stands in a tag (`AUDIBLE_ASIN`, `ASIN`
   or `CDEK`), or in brackets in the name of the file or its folder:
   `A Book [B0XXXXXXXX].m4b`. The list comes from [Audnexus](https://audnex.us),
   which is asked for each of Audible's countries until one has the book. It is
   taken only if it is as long as the recording and has a chapter wherever the
   recording has one. A heading above a chapter goes in front of it: "Book One:
   Chapter 1". `audibleChapters=off` turns this off.
2. **The names that are read out**, with `-A`. Half a minute around the start of each
   chapter is transcribed, or taken from a transcript that is there already, and a
   model picks out the name: "Chapter twelve. The Ferry. It was late when ..." gives
   "The Ferry". Only words that were really heard are taken, so a chapter whose name
   is not read out keeps its number. Where fewer than half of a work's chapters seem to
   say a name, none is taken: those few are first sentences. Nor is a motto, which the
   reader follows with the same source in most chapters. This takes one to two seconds a
   chapter on a fast graphics card, which matters for a collection of a thousand
   chapters.
3. **The table of contents on the web**, with `-A` and a model that can search. The
   model gets the whole list with the names there are, finds out from it which work it
   is, and searches for that work's table of contents. The names show which entry
   belongs to which chapter, so credits that the book does not list do no harm: they
   keep their number. The heard names take the spelling of the table of contents. One
   that does not agree with them is not used. Where all chapters are only numbered, one
   is used if it has exactly as many entries. An entry that is only the first words of
   its text ("The ladder gave way…"), as in many publishers' track lists, is no title:
   that chapter keeps its number. The model is told so, and the list is held against
   what is heard where the chapters start: after a title the reader pauses, and first
   words run on into the text. Only where that shows for several entries, and a fifth
   of them, are those left out. Any other list is taken as it is. A collection of more than 300 chapters is
   looked up one work at a time, for as long as `llmItemSeconds` allows.
   `contentsSearchLlm=off` turns the search off.

Titles from any of the three are made fit to show: characters that cannot be seen
are taken out, and a list that is all in capitals is written as others are. Characters
that a file name may not have on a phone, such as `:` and `?`, stay, since a title is no
file name.

Chapters that all have the same title, such as "ch0", or none are counted from 1 first,
so those that no step finds a name for have at least a number of their own.

`chapterTitlesLlm=off` turns off step 2 and the look over all titles.

The same two words work in [`concat-audio`](concat-audio.md#books-that-are-joined-already--o)
and [`convert-comics`](convert-comics.md#single-phase-sweeps--o).

## Making them again (`-R`)

`-R chapters` makes the chapter files again that are there already, for
instance with other instructions or another model. Everything else stays: a
transcript that is there is used again, not made again.

- **An old result goes only once there is a new one.** Where the model fails or
  finds no chapters, the old ones stay.
- **The chapters replaced are kept** as text under
  `logs/generate-chapters/replaced/`, in a folder per run, since they may have
  been corrected by hand.
- **A run that was stopped goes on where it was.** Typed again with the same
  folders and the same `-P`, it leaves out what it has already done. Once a run
  has come to its end, the next one starts anew.

The run says at the start how many files it is about, and at the end how many
had their chapters replaced. `-R` always needs the word, is not a setting, and
is not handed on to other commands. Other commands take it too, by the same
rules, each with its own folder under `logs/`:

| Command | `-R` takes |
| --- | --- |
| `convert-audio`, `convert-comics`, `convert-video` | `chapters`, `output` |
| `ingest-movies`, `ingest-series` | `chapters`, `names`, `subtitles` |
| `concat-audio`, `convert-and-concat`, `convert-images`, `ingest-books`, `ocr-documents`, `read-library` | `output` |
| `transcribe-audio` | `transcripts` |
| `find-covers` | `covers` |

**`-R output` makes the whole file anew** from its source and the options given,
and puts it in the place of the one that is there. What the old one had and the
source does not, such as chapters a model made, is not carried over: give `-A`
to have a model make them again. The chapters of a file replaced so are kept
under `replaced/` as well.

## Into the files themselves (`-w`)

With `-w`, each input also gets its chapters written into it, in place and
without being re-encoded. Whatever chapters it held are replaced, and its other
tags, cover and streams are kept:

| Input | How |
| --- | --- |
| `.opus`, `.flac`, `.ogg` | the chapters written as tags, the file otherwise untouched |
| `.mka`, `.mkv`, `.webm` | mkvpropedit, the file otherwise untouched (needs mkvtoolnix) |
| `.mp3`, `.m4a`, `.m4b`, `.mp4` and other containers | an ffmpeg stream copy with the chapters added, put over the input only once it reads back with every chapter and is as long as the input |

A format with no place for chapters, such as raw `.aac` or `.wav`, is left as
it was and gets the chapter file beside it instead, as `<name>.chapters.txt`,
and the run goes on with the rest.
[`convert-audio`](convert-audio.md#a-chapter-file-beside-a-source) writes that
file into what it encodes from the recording. A Matroska file that holds several
cuts (ordered editions) gets it beside it as well: each cut has chapters of its
own, which one list would replace. An input that cannot take its
chapters for any other reason is named and fails the run.

The chapter file is what goes in, so a chapter file already made is written in
without asking the model again, and needs no model at all. You can make the
chapters first, check or correct the chapter files, then run again with `-w`.
An input that already holds exactly those chapters is left alone.

## Which model

Any model of your [setup](../models.md): one given with the `llm…`
settings, or the roster's for the `chapters` task (`chapters-instructed`
with `-P`). How a model is reached, its window, several servers on one card
and a local or hosted model are all in [Language models](../models.md).

For chapters in particular:

- **A local model shares the GPU with whisper**, so all the transcripts are
  made first, then the files are chaptered one at a time.
- **A hosted model is never queued for**: each file is chaptered as soon as
  its transcript is there, while the rest are still being transcribed.
- **With no server to be had**, a recording gets no chapters and the run
  goes on.

The model does not have to reason. On a three-hour recording of seven
episodes, 28 chapters in all, a mixture-of-experts model with thinking turned off
(`reasoning_effort` none, which the `chapters` task sends) found every chapter
in 8 seconds. A dense reasoning model on the same
card found the same chapters in 3½ minutes. Letting the small model think at a
low effort made it slower and its titles worse.

A run with no usable model is refused before anything is transcribed.

---

**Options:** `generate-chapters -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
