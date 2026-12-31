---
name: medialib-survey
description: Use when the user asks what is in their media library or how much of it is what - as a folder census or as a Plex or Jellyfin server recognises it - which episodes, issues or numbered items are missing from a series, or to sync watched history and ratings between Plex, Jellyfin, Letterboxd and Trakt.
---

# Surveying a library with medialib

Doc paths are relative to the medialib repository root. Flags and defaults come
from the command's `-h`; read it before choosing options.

| Command | Use when | Read |
| --- | --- | --- |
| `content-census` | the user wants a file-by-file inventory of a library, or a library on their media server counted as the server recognises it | docs/commands/content-census.md, `-h` |
| `content-census-bi` | the census reports are to be explored as totals and breakdowns, in a database and a page | docs/commands/content-census-bi.md, `-h` |
| `find-gaps` | the user wants to know what is missing from numbered or dated runs | docs/commands/find-gaps.md, `-h` |
| `videoserver-sync` | watched films and episodes, what was begun, ratings and watchlist are to be carried between Plex, Jellyfin, Letterboxd and Trakt; changes the media server or account; Trakt's first sign-in needs the user at a terminal | docs/commands/videoserver-sync.md, `-h` |

## Before a run

- `content-census`: when reports of the same library already exist, update
  that folder so only new and changed files are read
  (docs/commands/content-census.md#updating-the-last-census--u).
- `content-census` against a Plex or Jellyfin server needs that server's
  settings (docs/settings.md); read
  docs/commands/content-census.md#counting-a-plex-or-jellyfin-library--p
  first, since the options and reports differ from a disk walk.
- `find-gaps` asks on standard input before replacing an earlier report
  (docs/output.md#overwriting-a-report); in a background run, decide that answer
  with the user before you start.
- `videoserver-sync`: dry run first, which is what it does without `-w`;
  summarise what would be marked, rated and added, and pass `-w` only after the
  user approves. If renaming media files too, show the user the listed names
  before adding `-w`, and run the same command again once the servers have
  scanned (docs/commands/videoserver-sync.md). Its server address and token
  are settings the user sets themselves (docs/settings.md); never put one on a
  command line.

## Running commands

- Pass `-A` only when the user asks for language-model help
  (docs/models.md#asking-for-it--a).
- A run can take minutes to hours, longer with `-A` or on a large tree. Start
  long runs in the background, or with the shell tool's longest timeout, and
  check on their output instead of waiting in one blocking call that times out
  (stopping one: docs/file-safety.md#stopping-a-run).
- When you run on the same local model server medialib's `-A` uses, you share
  its slots: docs/models.md#sharing-a-server-with-an-agent-session.
