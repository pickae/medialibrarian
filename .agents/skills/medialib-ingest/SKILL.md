---
name: medialib-ingest
description: Use when the user asks to sort, name or import films, TV shows, music downloads, disc rips, e-books or papers into their library (Plex or Jellyfin naming, subtitles, a clean FLAC library, an epub library, Zotero), to clean up a Zotero library (duplicates, missing metadata, PDF names), or to fetch new podcast episodes. Movies and shows are changed in place.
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
| `ingest-papers` | a folder of PDFs goes into Zotero, or the Zotero library itself is to be cleaned, or its scans made searchable (`-O`) | docs/commands/ingest-papers.md, `-h` |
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
   `-O layout` leaves a plan the user can edit; carry out that file with `-w -i`:
   docs/commands/ingest-movies.md#planning-the-layout--o-layout.
   How several cuts of one film differ is a report of its own, `-O multicut`; `-w`
   writes one more file that plays them all, which few players show as cuts:
   docs/commands/ingest-movies.md#several-cuts-of-one-film.
4. **Report** what the run left under `logs/ingest-movies/` or
   `logs/ingest-series/`, and its safety recap.

`ingest-music` also changes the download folder; offer `-k downloads` when the
user wants it kept as it was (docs/commands/ingest-music.md#keeping-everything--k).
Its tagging reaches online services (docs/file-safety.md#what-leaves-the-machine).

For `ingest-papers`, preview first: `-p` for a folder, `-O <phases>` without
`-w` for the library. Show the user what would be added, replaced, merged and
trashed, and run it for real only after they approve. Ask them to close a Zotero
older than 10 first (docs/commands/ingest-papers.md#how-it-reaches-zotero), and
never answer its permission window for them.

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
