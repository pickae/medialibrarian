# `videoserver-sync`

Carries what was watched, when and how often, what was begun, how it was rated
and what is still wanted from one provider to another: Plex, Jellyfin,
Letterboxd and Trakt, in any pair. Films go everywhere, episodes everywhere but to
Letterboxd.

    videoserver-sync [options] --from <provider>[=<which>] --to <provider>[=<which>] [<path>...]

    videoserver-sync --from plex --to jellyfin
    videoserver-sync --from plex --to jellyfin -w "/tv/Moss Harbour (2005)"
    videoserver-sync --from plex --to jellyfin -wr /films
    videoserver-sync --from letterboxd=export.zip --to plex -b
    videoserver-sync --from plex --to letterboxd -w
    videoserver-sync --from plex --to trakt -bw

| At a glance | |
| --- | --- |
| **Takes** | two providers, and the settings a server is reached with: `plexUrl` and `plexToken`, or `jellyfinUrl`, `jellyfinApiKey` and `jellyfinUser`; for Trakt `traktClientId` |
| **Writes** | nothing without `-w`; with it, what `--to` lacks, on the server, on Trakt, or into a CSV for Letterboxd's importer |
| **Input** | `--from` is only read, except with `-b`; media files are renamed only with `-r` and `-w`, and never changed |
| **Network** | the servers named, plex.tv (Plex's watchlist), Letterboxd's RSS feed when given an account's name, trakt.tv when it is one of the two, TheMovieDB when `tmdbApiKey` is set, and, under `-A`, a configured language model when `letterboxdMatchLlm` is on |

## Default behavior

With no options, a run:

- reads both providers, and says what `--to` lacks of `--from`: films and
  episodes watched, the days they were watched and how often, how far something
  begun was played, ratings, and what is on the watchlist
- says a show's episodes in one line, and each of them with `-v`
- **changes nothing.** `-w` writes what the run says. A run without it keeps
  only its copy of a server's library and the ids TheMovieDB gave, so that the
  next one is faster
- goes one way. `-b` also brings `--from` up to date with `--to`, worked out
  from the same read; `-bw` writes both
- only ever adds. Nothing is marked unwatched, no rating is replaced, and
  nothing is taken off a watchlist. What is rated differently on the two sides is
  listed, and neither rating is changed
- moves a position only to something neither watched nor begun on `--to`
- counts what `--to` cannot take, such as episodes for Letterboxd

`-O` limits a run to some of `watched`, `ratings`, `progress` and `watchlist`,
and `-s` to some of a server's libraries.

Between two media servers, a `<path>`, a file or a folder on this computer,
limits the run to the films and episodes in it. The servers may have the same
files under other paths: a film is known by its folder and file name, an episode
by its show's folder too. Any number of paths can be given. With Letterboxd
or Trakt, which keep no files, a path is refused.

A watchlist belongs to the account, so neither `-s` nor a path limits it.

## Renaming for the other server (`-r`)

`-r <path>...` also renames the films and shows in each path, where `--to` would
misread their names. A path can be a library, a shelf, a film, a show or a file.
Only what would be misread is renamed. Without `-w` the new names are listed and
nothing is renamed.

| For | What is renamed |
| --- | --- |
| **Jellyfin** (12 or later) | the versions of a film that has several, with their sidecars: `Your Film (2020) {imdb-…} {edition-Colorized}.mkv` becomes `Your Film (2020) {imdb-…} - Colorized.mkv`, parts become ` - Part1`, and `(old)` becomes ` - old`. The folder gets the id tag where only its files have it |
| **Plex** | the id tag, `[imdbid-…]` to `{imdb-…}`, on a film's folder and files and on a show's folder; and the folders `extras`, `extra` and `clips`, to `Other` |

- **Everything else is left alone.** Jellyfin 12 reads Plex's id tags, episodes and
  films with one version as they are. An id tag is never turned into the form
  with square brackets, which Plex does not read.
- **For Plex, version labels stay** (` - Colorized`). `-E` writes them as
  `{edition-Colorized}` where a film has several versions; a resolution, `AV1` and
  `old` stay labels, and so does a name over 32 characters, Plex's limit.
- **`-k` writes names that both servers read**, for a library that Plex and Jellyfin
  serve side by side. The same files are renamed, but a cut keeps Plex's tag:
  `Your Film (2020) {imdb-…} - {edition-Colorized}.mkv`. Plex still shows it as an
  edition; Jellyfin takes it for a version of the film and shows the braces with it.
  For Plex, `-k` writes labels as editions like `-E`.
- **A folder is left as it is, and listed**, where a video in it is not named for
  the folder, two files would get one name, or a name would be too long.
- **A single file** is renamed with its sidecars. The run names what else in its
  folder has to be renamed before the server reads it right.
- Nothing is overwritten. A folder whose files could not all be renamed keeps its
  name, and the run ends with an error.
- Every rename is written to `logs/videoserver-sync-renames-<date>.tsv`, the old
  path and the new one, as it is made.
- The converted copy of a split episode is listed: Jellyfin takes its parts for
  versions of their own, and no name changes that.

**Then set `mediaServer`** ([settings](../settings.md)) to the new server. Otherwise
the next `ingest-movies` or `ingest-series` that tags the library writes the old
names back. After `-k`, set `mediaServerNaming` to `both` instead. The run reminds
you of it.

**Run it twice.** A server may take a renamed film for a new one that nobody has
watched. So both servers are read first, and what they say of each renamed film
or episode is kept. After the renames both are asked to scan the folders again,
and the run says how many items wait for that. The same command, run once the
servers have scanned, carries them over and renames nothing. If either server
cannot be read, nothing is renamed.

A renamed edition may lose its watched state on the `--from` server, and on Plex
its edition name too. What is kept goes to `--to` only. A `--from` server that forgets a renamed film gets it
back with `-b`.

## The providers

| | **`plex`** | **`jellyfin`** | **`letterboxd`** | **`trakt`** |
| --- | --- | --- | --- | --- |
| **`=<which>`** | an account's number, only as the source | a user's name | an export zip or an account's name; needed as the source | an account's name |
| **Takes** | films and episodes | films and episodes | films | films and episodes |
| **Days it is given** | none | the last | every one | every one |
| **Number of plays** | not taken | taken | one row for each day | one play for each day |
| **How far something was played** | taken | taken | not taken | not taken |
| **What it does not have** | left out, and counted | left out, and counted | added | added |
| **Watchlist** | films and shows | favourites, of what its library holds | films | films and shows |

**What a move loses.** From Plex to Jellyfin, only the latest day of each film or
episode arrives, since Jellyfin keeps no more. From Jellyfin to Plex, no day and
no number of plays does. To keep every day, sync Letterboxd from the old
server before it is switched off, or Trakt, which keeps those of episodes too.

**A day counts only where a play or a diary says so.** A server that is told a
film was watched may date it to that moment. Such a day is remembered as no real
one, and is never passed on.

### Plex

Plex marks a film played as of the moment it is told to, so the day a film was
watched cannot reach it, and it keeps no play for it. Each mark adds one play, so
it is made once, whatever the number of plays on the other side. Real days come
from its play history, and never from when Plex last saw a film opened. A film
marked played without a play goes across as watched, with no day.

`plex=<number>` reads another account on the server, by the numbers listed at
`<plexUrl>/accounts`. Only its plays can be read: what it marked as watched, what
it has begun, its ratings and its watchlist belong to a token of its own. It cannot be written to.

Regular runs read only what changed since the last one. Once a week, or with
`-F`, everything is read again, which is the only way something removed from Plex
or marked unplayed is seen.

### Jellyfin

Jellyfin keeps no play history, only when a film was last played. A film gets
the last day the other side knows. Each run remembers the days it has seen; two
plays of one film between two runs are one day.

It stores the user's rating, but its own player does not show it.

It has no watchlist. The favourites that are not watched yet stand for one, and
what is on another provider's watchlist becomes a favourite where the library
holds it. What it does not hold is counted.

Two users of one server can be synced: `--from jellyfin=ann --to jellyfin=ben`.

### Letterboxd

Letterboxd can be read, and takes nothing but a file.

- **As the source**, give its data export (Settings > Data > Export), which
  holds everything, or the account's name, whose public RSS feed holds the fifty
  or so latest diary entries and no watchlist. The first run needs an export.
  After that the feed is enough for regular runs.
- **As the target**, a run writes `logs/letterboxd-import-<date>.csv` (`-o`), to
  upload at <https://letterboxd.com/import/>, and
  `logs/letterboxd-import-<date>-watchlist.csv` for the import on the watchlist
  page. A file already there is kept, and the new one gets a number. Without
  `=<which>`, what Letterboxd was last seen to have is what it has.

In the CSV, a play is a rewatch where the film was watched or logged before it.
A film logged on Letterboxd with no diary entry goes to a server as watched,
without a day: the day it was logged is not the day it was watched.

A row written into a CSV is not written again while it waits to be uploaded.
Once Letterboxd shows it, in the feed or in an export, it is done with. An
export made the day after the CSV or later that still lacks it means it was
never uploaded, and it is offered again.

### Trakt

Trakt needs two things once:

1. **An application.** Make one at <https://app.trakt.tv/settings/apps/api/new>, which
   needs a GitHub account linked to the Trakt one, and set `traktClientId` to its
   client id. No client secret is needed.
2. **A login.** The first run, in a terminal, prints an address and a code. Open the
   address, sign in on Trakt's site and enter the code; the run waits for it, and
   goes on. A run without a terminal, such as a scheduled one, says that nobody is
   signed in.

The login is kept in `trakt-login.json` beside the [settings file](../settings.md),
readable by you alone, and renews itself. `trakt=<name>` uses the account of that
name, with a login of its own, so that two people can each sync theirs. To sign
out, delete the file and disconnect the application in Trakt's settings.

- **Every day arrives as a play**, with its time where the other side knows it, else
  at noon. What was watched without a day is added without one.
- **Two plays on one day are one**, as everywhere here.
- **Films and shows are named by their TMDb, IMDb or TheTVDB id.** What has none, and
  what Trakt does not know, is left out and listed. With `tmdbApiKey` set, films
  without an id are looked up first.
- **Trakt counts episodes as TMDb does.** Where a library follows another order, such as
  TheTVDB's, a play can land on another episode of that show, or on none.
- **A show begun on Trakt counts as watched for a watchlist**, since Trakt lists only
  the episodes that were: it is put on neither side's.
- A free account's watchlist has a limit. What does not fit is listed as an error.
- A list that did not change since the last run is not read again, except once a
  week or with `-F`.

## What is remembered

`data/videoserver-sync/` (`-S`) holds one file for each provider and account,
whichever other provider it was synced with: what it had, the days a run caused
itself, the rows waiting to be uploaded, the ids TheMovieDB gave, and what it said
of renamed files that the other side does not have yet.

**Keep these files.** Without the one of a server, a day a run caused there
would look like a day the film was watched. A file that is there and cannot be
read therefore stops the run.

## Matching

Between two media servers, the same file is the same film or episode, whatever
either server calls it. It is known by the names of the file and its folder, and
for an episode the show's folder too, where only one film on each side has them.

An episode without a file in common, and every one on Trakt, is found by an id of
its show, TheTVDB, TMDb or IMDb, with its season and number. Where one file has
different numbers on the two servers, they count the episodes of that show in
different orders, and only its files are used. A file with two episodes is marked
watched when both are, and marks both.

Where a server keeps several cuts of a film apart and no file says which of them
was watched, the film is listed as a warning and left alone. Several cuts on the
side that is read count as one film: watched if any was.

Letterboxd names a film by its title and year only, so most films are matched by
title. Accents, punctuation, a leading article, "Part II" against "Part 2", "&"
against "and" and a dropped subtitle all still match. The evidence is asked
strongest first: a TMDb or IMDb id both sides carry; the title in the same year;
the title a year apart; the title where one side has no year; in the same year,
one title being a part of the other; and last, the title with one typo in it.
Two films with ids that differ are never matched however alike their titles are,
and a match weaker than an id has to hold both ways.

Where `tmdbApiKey` is set, TheMovieDB is asked for the ids of the films that
carry none and that a title does not settle. It names a film only when it is
certain. The id then finds a film the other side has under another title, or
rules out a likeness that found the wrong one. A film it cannot name is
remembered, and not asked about again.

A film that matches two others equally well is left alone, and listed as a
warning. Where the two sides write a film differently, both spellings are
printed.

### Model suggestions (report only)

When a pair has Letterboxd in it, the run is given `-A`, a language model is
configured (see [language models](../models.md), the `letterboxd-match` task) and
`letterboxdMatchLlm` is `on` (the default), ambiguous matches and unmatched
Letterboxd entries that have close candidates in the server's library are handed
to the model. It is sent the Letterboxd titles and years and the candidate films'
titles, years and ids; it picks one of the candidates or none, and may suggest a
TMDb id, with its confidence and a concise reason.

What it answers is printed and nothing more: no provider, CSV or remembered
state is changed by it. Set `letterboxdMatchLlm=off` to skip this step.

---

**Options:** `videoserver-sync -h` lists every option and its default.
**Shared rules:** [file safety](../file-safety.md) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
