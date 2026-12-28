# `videoserver-sync`

Carries what was watched, when, how it was rated and what is still wanted from
one provider to another: Plex, Jellyfin and Letterboxd, in any pair.

    videoserver-sync [options] --from <provider>[=<which>] --to <provider>[=<which>]

    videoserver-sync --from plex --to jellyfin
    videoserver-sync --from letterboxd=export.zip --to plex -b
    videoserver-sync --from plex --to letterboxd -w

| At a glance | |
| --- | --- |
| **Takes** | two providers, and the settings a server is reached with: `plexUrl` and `plexToken`, or `jellyfinUrl`, `jellyfinApiKey` and `jellyfinUser` |
| **Writes** | nothing without `-w`; with it, what `--to` lacks, on the server or into a CSV for Letterboxd's importer |
| **Input** | `--from` is only read, except with `-b`; no media file is touched |
| **Network** | the servers named, plex.tv (Plex's watchlist), Letterboxd's RSS feed when given an account's name, TheMovieDB when `tmdbApiKey` is set, and, under `-A`, a configured language model when `letterboxdMatchLlm` is on |

## Default behavior

With no options, a run:

- reads both providers, and says what `--to` lacks of `--from`: films watched,
  the days they were watched, ratings, and films for the watchlist
- **changes nothing.** `-w` writes what the run says. A run without it keeps
  only its copy of a server's library and the ids TheMovieDB gave, so that the
  next one is faster
- goes one way. `-b` also brings `--from` up to date with `--to`, worked out
  from the same read; `-bw` writes both
- only ever adds. No film is marked unwatched, no rating is replaced, and
  nothing is taken off a watchlist. Films rated differently on the two sides are
  listed, and neither rating is changed
- covers films. Episodes are not read

`-O` limits a run to some of `watched`, `ratings` and `watchlist`, and `-s` to
some of a server's movie libraries.

## The providers

| | `=<which>` | Days it is given | Films it does not have | Watchlist |
| --- | --- | --- | --- | --- |
| **`plex`** | an account's number, only as the source | none | left out, and counted | yes |
| **`jellyfin`** | a user's name | the last | left out, and counted | none |
| **`letterboxd`** | an export zip or an account's name; needed as the source | every one | added | yes |

**A day counts only where a play or a diary says so.** A server that is told a
film was watched may date it to that moment. Such a day is remembered as no real
one, and is never passed on.

### Plex

Plex marks a film played as of the moment it is told to, so the day a film was
watched cannot reach it, and it keeps no play for it. Real days come from its
play history. A film marked played without a play goes across as watched, with
no day.

`plex=<number>` reads another account on the server, by the numbers listed at
`<plexUrl>/accounts`. Only its plays can be read: what it marked as watched, its
ratings and its watchlist belong to a token of its own. It cannot be written to.

Regular runs read only what changed since the last one. Once a week, or with
`-F`, everything is read again, which is the only way a film removed from Plex
or marked unplayed is seen.

### Jellyfin

Jellyfin keeps no play history, only when a film was last played. A film gets
the last day the other side knows. Each run remembers the days it has seen; two
plays of one film between two runs are one day.

It stores the user's rating, but its own player does not show it.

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

## What is remembered

`data/videoserver-sync/` (`-S`) holds one file for each provider and account,
whichever other provider it was synced with: what it had, the days a run caused
itself, the rows waiting to be uploaded, and the ids TheMovieDB gave.

**Keep these files.** Without the one of a server, a day a run caused there
would look like a day the film was watched. A file that is there and cannot be
read therefore stops the run.

## Matching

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
