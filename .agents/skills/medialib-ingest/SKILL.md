---
name: medialib-ingest
description: Use when the user asks to sort, name or import films, TV shows, music downloads, disc rips or e-books into their library (Plex or Jellyfin naming, subtitles, a clean FLAC library, an epub library), or to fetch new podcast episodes. Movies and shows are changed in place.
---

# Bringing media into a library with medialib

Doc paths are relative to the medialib repository root. Flags and defaults come
from the command's `-h`; read it before choosing options.

| Command | Use when | Read |
| --- | --- | --- |
| `ingest-movies` | a folder of films, files or discs, should become a named, improved movie library; works in place | docs/commands/ingest-movies.md, `-h` |
| `ingest-series` | the same for TV shows, with season folders and episode titles; works in place | docs/commands/ingest-series.md, `-h` |
| `ingest-music` | downloaded music or audio discs go into a lossless library plus portable copies | docs/commands/ingest-music.md, `-h` |
| `ingest-books` | a folder of e-books becomes a uniform epub/pdf library | docs/commands/ingest-books.md, `-h` |
| `ytdlp` | new podcast episodes are to be fetched from the feed tables | docs/commands/ytdlp.md, `-h` |

## Workflow for `ingest-movies` and `ingest-series` (in place)

1. **Agree on the scope**: the exact library folders. Refuse a home directory, a
   drive root or a git repository.
2. **Say what it changes and what leaves the machine** before the first run: the
   "Input" row of the doc's table, and docs/file-safety.md#what-leaves-the-machine.
   Copy first when the user asks or the films cannot be replaced.
3. **Preview the naming** with the dry-run sweeps (`-O` without `-w`; which
   sweeps are dry runs: docs/commands/ingest-movies.md#single-task-sweeps,
   docs/commands/ingest-series.md#single-task-sweeps--o). Summarise the renames
   and the lists they leave, then apply with `-w` only after the user approves.
4. **Report** what the run left under `logs/ingest-movies/` or
   `logs/ingest-series/`, and its safety recap.

`ingest-music` also changes the download folder; offer `-k downloads` when the
user wants it kept as it was (docs/commands/ingest-music.md#keeping-everything--k).
Its tagging reaches online services (docs/file-safety.md#what-leaves-the-machine).

A run that would replace an earlier report asks on standard input
(docs/output.md#overwriting-a-report); in a background run, decide that answer
with the user before you start.

Logins and API keys go in the settings file, set by the user
(docs/settings.md); never put one on a command line.

## Running commands

- Pass `-A` only when the user asks for language-model help
  (docs/models.md#asking-for-it--a).
- A run can take minutes to hours, longer with `-A` or on a large tree. Start
  long runs in the background, or with the shell tool's longest timeout, and
  check on their output instead of waiting in one blocking call that times out
  (stopping one: docs/file-safety.md#stopping-a-run).
- When you run on the same local model server medialib's `-A` uses, you share
  its slots: docs/models.md#sharing-a-server-with-an-agent-session.
