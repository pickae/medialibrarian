---
name: medialib-enrich
description: Use when the user asks to transcribe recordings or videos, add chapters to an audiobook, podcast or video, turn a .cue sheet into chapters, or find missing or small album art and covers.
---

# Adding transcripts, chapters and covers with medialib

Doc paths are relative to the medialib repository root. Flags and defaults come
from the command's `-h`; read it before choosing options.

| Command | Use when | Read |
| --- | --- | --- |
| `transcribe-audio` | audio or video needs transcripts | docs/commands/transcribe-audio.md, `-h` |
| `generate-chapters` | spoken audio or video needs chapter marks worked out from what is said; asks a language model by itself | docs/commands/generate-chapters.md, `-h` |
| `cue-to-chapters` | one `.cue` sheet is to become a chapter file; takes no options, run it bare for its usage | docs/commands/cue-to-chapters.md |
| `find-covers` | albums or audio files have no cover, or a small one; or, with `-j`, the covers they have are to be checked and the unfit ones dropped; results land in a separate tree to check | docs/commands/find-covers.md, `-h` |

## Before a run

- `generate-chapters` writes into the media files only when asked to; ask the
  user before that option
  (docs/commands/generate-chapters.md#into-the-files-themselves--w).
- To only add chapters where there are none, or only make the titles of those
  that are there better, pass `-A -O` with the phase
  (docs/commands/generate-chapters.md#only-adding-or-only-improving--o).
- An audiobook whose chapters are only "Chapter 1", "Chapter 2" may get their names
  from Audible without a model: `-O improve-chapters` without `-A`
  (docs/commands/generate-chapters.md#chapters-that-are-only-numbered).
- Chapters, transcripts and covers that are there already are kept. To replace
  them, ask the user, then pass `-R chapters`, `-R transcripts` or `-R covers`
  (docs/commands/generate-chapters.md#making-them-again--r).
- `transcribe-audio -d` is not done while its output holds
  `*.speakers-unnamed.*` files: run the same command again, which finishes them
  (docs/commands/transcribe-audio.md#transcripts-waiting-for-names).
- `find-covers` leaves the input alone. Show the user what it found before
  anything is moved back (docs/commands/find-covers.md#what-is-written).
  Under `-j`, the unfit cover images it lists are still in the input: show
  them to the user rather than deleting them
  (docs/commands/find-covers.md#judging-the-covers-there-are--j).

## Running commands

- Pass `-A` only when the user asks for language-model help
  (docs/models.md#asking-for-it--a).
- A run can take minutes to hours, longer with `-A` or on a large tree. Start
  long runs in the background, or with the shell tool's longest timeout, and
  check on their output instead of waiting in one blocking call that times out
  (stopping one: docs/file-safety.md#stopping-a-run).
- When you run on the same local model server medialib's `-A` uses, you share
  its slots: docs/models.md#sharing-a-server-with-an-agent-session.
