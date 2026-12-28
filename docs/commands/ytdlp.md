# `ytdlp`

Downloads the audio of a list of podcast feeds into a library laid out for a
phone, remembering what it has already fetched so a re-run only picks up what is
new. Sponsor segments are cut out, a thumbnail and metadata are embedded, and
Opus is preferred over m4a.

    ytdlp [options] <outputPath> <archiveFile> [<dateRange>]
    ytdlp -l <archiveFile> <archiveFile>...

| At a glance | |
| --- | --- |
| **Takes** | one or more feed tables (`data/podcasts/*.tsv`) |
| **Writes** | the episodes under `<outputPath>`, and what was fetched into `<archiveFile>` |
| **Reruns** | fetch only what is new: the archive says what is already there |
| **Network** | yes — the feeds themselves |

## Default behavior

With no options, a run:

- **updates a nightly yt-dlp first** (`-p`)
- reads the feeds in `data/podcasts/podcasts.tsv` (`-t`), skipping those marked inactive (`-a`)
- downloads audio only with the `youtubeAudio` profile: **sponsor segments cut out**, Opus preferred, thumbnail and metadata embedded ([feed tables](#feed-tables))
- walks back at most 20 entries per feed, and names episodes `<upload date> <title>` (table columns)
- does not tidy up or build the phone's library afterwards (`-c`, `-i`)

**Contents:** [Default behavior](#default-behavior) · [Arguments](#arguments) · [Feed tables](#feed-tables) ·
[One table, both systems](#one-table-both-systems) ·
[Options that shape a run](#options-that-shape-a-run) ·
[Tidying up](#tidying-up-after-a-run--c) · [The phone's library](#building-the-phones-library-from-the-run--i) ·
[Merging archives](#merging-archives--l) · [What a run prints](#what-a-run-prints) ·
[Being refused](#being-refused)

## Arguments

The three arguments are the things that change between runs; everything else
lives in the tables.

| Argument | What it is |
| --- | --- |
| `<outputPath>` | where the library goes — or, with `-i`, the parent of the staging and library trees |
| `<archiveFile>` | the "already have it" record. A bare name is kept in `logs/` in the medialib data directory and read back from there on the next run; a path is taken as given |
| `<dateRange>` | optional upload-date filter (below) |

| `<dateRange>` | Fetches |
| --- | --- |
| `20260607` | everything since that day |
| `20260607..20260707` | a window |
| `..20260707` | everything up to that day |
| `today-2weeks` | relative dates work at either end |
| `..today-10days` | a rolling window: nothing newer than ten days |

## Feed tables

A table holds one row per podcast — its folder, its file-name template, how many
entries back to walk (`0` for the whole feed), any arguments it alone needs, and
its URL — and the argument sets every feed shares live once.

The tables are one machine's library, so there is a sample to start from —
[`medialib/config/podcasts.example.tsv`](../../medialib/config/podcasts.example.tsv), a working table
whose header documents the columns and the directives. Copy it to
`data/podcasts/podcasts.tsv` in the medialib data directory:

    cp medialib/config/podcasts.example.tsv data/podcasts/podcasts.tsv

A podcast is paused by putting a `0` in its `active` column, not by commenting
its row out — so it still shows up as a podcast, in a `grep` and in the count.

### Profiles

`-t` may be given more than once, and each table says what it is with a
`#!profile` line:

| Profile | Fetches | At once |
| --- | --- | --- |
| `youtubeAudio` (default) | audio, sponsor reads cut out | one feed |
| `youtubeVideo` | video into Matroska, sponsor segments marked as chapters | one feed |
| `rssAudio` | audio, whatever the enclosure offers | ten feeds |
| `rssVideo` | video, likewise | ten feeds |
| `siteVideo` | a site that is neither: no SponsorBlock, no format ids, just the page's video | one page |

A `#!jobs <n>` line overrides a table's width and `-j` caps every table's
(downwards only). What may run alongside what is decided by the **provider**, not
by the table: two YouTube tables are one provider being asked for twice as much
at once, which is what gets a client throttled, so however many are given they
queue behind one another — while an RSS table is dozens of unrelated providers
who cannot see each other, so it runs alongside without waiting.

A `#!ingest <args>` line replaces the arguments `-i` runs a table's profile's
conversion with: `<args>` stand in for what the profile alone names, and the
staging folder the feed lands in stays the profile's own. A folder is shared by
every table of the same kind, so the tables of one kind must agree on the
arguments, and a run where they do not is refused before anything is downloaded.

### Which tables there are

One per thing that would otherwise have to be passed differently — the output
root, the download archive, or what the feeds are fetched as. Several may be
given to one run with `-t`, as long as they share that run's output root and
archive.

| Table | Holds |
| --- | --- |
| `podcasts.tsv` | the phone's YouTube feeds |
| `podcastsRss.tsv` | the phone's RSS feeds |
| `youtubeAudio.tsv` | the desktop audio library |
| `youtubeAudioSecondArchive.tsv` | the same feeds, with an archive of its own |
| `youtubeVideo.tsv` | the video library |
| `siteVideo.tsv` | one site walked page by page |
| `youtubeAudioPaused.tsv` | the feeds that are switched off |

## One table, both systems

A row does not say how yt-dlp is called, because that is what differs between
the two systems and is worked out at run time:

| Settled at run time | How | Override |
| --- | --- | --- |
| **which yt-dlp** | a `yt-dlp.exe` in the medialib data directory, one on `PATH`, or an importable `yt_dlp` module — which covers the apt, pip and pipx installs, and the single downloaded binary. On Linux a `yt-dlp-nightly` is taken ahead of the release one. The winner is printed, because "it works on the other machine" usually starts there | `ytdlp` (`YTDLP` is accepted too) |
| **which nightly** | a nightly winner is brought up to date before anything is fetched, through the install's own upgrade path | `skipYtdlpUpgrade=1` (`SKIP_YTDLP_UPGRADE` is accepted too); a preview (`-p`) never upgrades |
| **which ffmpeg** | the [ladder](../requirements.md#which-ffmpeg-a-run-uses) is walked past any build that will not run, and the winner named to yt-dlp | a feed's own `--ffmpeg-location` |
| **which paths** | under Git Bash or Cygwin the output and archive paths are translated to their drive-letter form, since a native `yt-dlp.exe` does not know where the emulated root is mounted | — |
| **where the pieces go** | the fragments, the separate audio and video streams and the thumbnail yt-dlp works from are written in RAM, and only the finished episode is moved to `<outputPath>` — one write to the disk per episode instead of several. A feed stays on disk when there is no RAM filesystem (Windows, macOS, unless `ramScratchBase` names a RAM disk) or less room than its download may need: 1 GiB for an audio table, 8 GiB for a video one | `podcastRamDownloads=off` |
| **which quoting** | `-p` prints the calls instead of running them, quoted for the shell of the host it is printed on | `-s windows` / `-s linux` prints the *other* machine's calls from the same table |

- **Why a nightly.** An extractor a site broke is fixed in a nightly weeks before
  it is in a release (`pipx install --suffix=-nightly --pip-args=--pre yt-dlp`
  puts one there), and a fix that landed this morning is no use to a build from
  last month. The upgrade is pipx for a pipx venv and `-U --update-to nightly`
  for a downloaded binary; a pip or distro install is left to its package
  manager, and a failed upgrade is a warning rather than the end of the run.
- **Why the ffmpeg is named.** yt-dlp does its own muxing through ffmpeg —
  extracting the audio, merging the two streams into Matroska, embedding the
  thumbnail and the chapters — and finds one by searching `PATH` itself. On a
  machine whose only working ffmpeg is a hand-installed build under
  `/opt/ffmpeg` or `~/.local/bin`, naming it is the difference between the
  muxing working and not. A feed's own `--ffmpeg-location` still wins, since
  yt-dlp keeps the last one it is given.

## Options that shape a run

| Option | Effect |
| --- | --- |
| `-t <table>` | a table to read; may be given more than once |
| `-j <jobs>` | caps how many feeds any one table fetches at once (downwards only) |
| `-a` | runs the paused feeds (`active` = `0`) as well |
| `-m <text>` | narrows the run to the feeds whose folder or URL matches |
| `-p` | prints the yt-dlp calls and downloads nothing |
| `-s windows\|linux` | with `-p`, prints the other machine's calls |
| `-v` | runs yt-dlp with `--verbose`, and replays more of a failed feed's output |
| `-q` | prints only failures: no episode lines and no warnings |
| [`-c`](#tidying-up-after-a-run--c) | tidies up after the run |
| [`-i`](#building-the-phones-library-from-the-run--i) | builds the phone's library from the run |
| [`-A`](#chapters-for-the-library--a) | lets language models help: finds host-read ads in RSS and site episodes, and with `-i` chapters every episode in the library that has none |
| [`-P`](#chapters-for-the-library--a) | with `-A` and `-i`, your own instructions for the chapters |
| [`-l`](#merging-archives--l) | merges archives; downloads nothing |

### Tidying up after a run (`-c`)

A yt-dlp run does not leave one file per episode: it leaves the thumbnail it
embedded, any description, metadata json or subtitle files a row's `extraArgs`
asked for, and — if it was interrupted — the `.part` of a fragment. With `-c` the
run clears that up afterwards:

- the sidecars of the episodes **it** downloaded are removed (for video, the
  description and the metadata json are first *attached into* the Matroska,
  since they are the parts of a video that disappear with it);
- anything that is not Matroska is remuxed into one;
- the leavings of interrupted downloads are swept from the output root;
- folders left empty are pruned.

It works from the run's own manifests rather than by scanning the library, which
is what lets it tell a leftover thumbnail from a folder's cover art.

### Building the phone's library from the run (`-i`)

What comes off the network and what the phone plays are not the same file — the
download is the best the feed offers, the library copy is that re-encoded small
enough to carry around — so with `-i` they are not the same tree either.
`<outputPath>` becomes the parent of both:

    phone/Staging/Speech/…       the raw downloads, kept
    phone/Staging/Music/…
    phone/Ingested/…             the library, built out of both

While the other feeds are still downloading, each finished feed's names are
cleaned (`clean-folder-structure`) and its episodes converted into that one
library:

| Staging folder | Converted with |
| --- | --- |
| podcast RSS | `convert-audio -c -d mono` |
| music | `convert-audio -c -b 65` |

What a table's profile is converted with is what the profile names above; a
`#!ingest` line names different arguments for its own profile ([the
profiles](#profiles)).

The raw downloads are kept: they are the only copy of what was published, and the archive file says
they will not be fetched again, so changing one's mind about a bitrate is a
re-run of the last step rather than of the whole night. A video table ignores
`-i` and downloads to `<outputPath>` as usual, since an audio converter would
throw its picture away. Normally given together with `-c`, so the embedded
thumbnail is gone before the library is built out of the folder it was sitting
in.

The library copy runs beside the downloads rather than after them: a feed is
converted as soon as it is finished, a few episodes at a time. When the
downloads are over, the last batch is converted, and so are the staging folders
no table in this run downloads into.

### Chapters for the library (`-A`)

With `-i`, `-A` is passed on to every conversion: every episode in the library
that has no chapters gets some, worked out by a language model from a
transcript of the speech ([`convert-audio -A`](convert-audio.md#chapters-for-what-has-none--a),
with the `llm` settings). That covers the episodes already in a feed's
staging folder as well as the new ones, so the first run with `-A` chapters a
feed's back catalogue too. A run whose model cannot be reached is refused
before anything is fetched.

`-P "<text>"` gives your own instructions for these chapters, as
[`generate-chapters -P`](generate-chapters.md#your-own-instructions) does; it
needs `-A` and `-i`. The search for a cover an episode lacks and the
[search for ads](#ad-reads-in-rss-and-site-podcasts) are given them too: on ads they
can keep any part, and lose only what they name as unwanted themselves
([what `-P` does and does not do](../models.md#your-own-instructions--p)).

Where the transcript comes from depends on the feed:

| Feed | Transcript |
| --- | --- |
| YouTube | YouTube's own captions, fetched with the episode: in the episode's own language when the `spokenLanguages` setting names it, in English when it does not. No speech recognition is run; the model is asked for chapters only. The captions are written into the episode as lyrics even when it has chapters. |
| RSS | transcribed on this machine by `transcribe-audio` |

Only the original-language track of each spoken language and the English ones
are asked for: every caption track is one more request to a provider that
throttles a client asking for too much. The track kept is written beside the
download as `<episode>.srt` and survives `-c`.

### Ad reads in RSS and site podcasts

SponsorBlock only covers YouTube (`youtubeAudio`, `youtubeVideo`); `rssAudio`,
`rssVideo` and `siteVideo` feeds keep whatever host-read ads, sponsor reads and
self-promotion the show baked into its enclosure. Whenever an episode from one
of those profiles has a transcript — from `-i -A`, which embeds it inside the
episode, or a sidecar or embedded subtitle track — `ytdlp -A` asks the
`podcast-ads` model ([language models](../models.md)) to locate those
stretches.

Where SponsorBlock was asked, its answer decides for each episode, whichever
table the feed is in:

| SponsorBlock | Checked by the model |
| --- | --- |
| answered, also when it knew of no segments | no |
| the lookup failed | yes, when the episode has a transcript |
| turned off by the feed (`--no-sponsorblock`) | as its profile: no for YouTube, yes for the rest |

A YouTube feed kept in an RSS or site table asks for it in its `extraArgs`
(`--sponsorblock-remove all`). With `-i` the answer is known for the length of
the run: an episode first converted by a later run is treated as its profile is.

Under `-A`, by default (`podcastAdsLlm=on`, `podcastAdsCut=off`), every validated stretch
is merged into the episode's chapters as `[Sponsor]`, `[Ad]` or `[Self-promo]`
so any player can skip it without losing real chapters or re-encoding the file.
Cutting detected stretches out of the audio or video is a separate opt-in
(`podcastAdsCut=on`) that writes to a staged file and replaces the episode
atomically. Spans outside the episode bounds, overlapping spans, and sets that
would cover more than half the episode are rejected and leave the file
untouched. Set `podcastAdsLlm=off` to skip the pass altogether. An episode
whose check fails is left as it is, said in a warning and tried again on the
next run, and the rest of the batch goes on.

### Merging archives (`-l`)

When the same tables are run on more than one computer, each machine's archive
`.log` drifts apart, and each would re-fetch what the other already has. `-l`
takes two or more `.log` files and nothing else, and writes every line of all of
them — sorted, duplicates dropped, Windows line endings folded in — into the
first, creating it if it is not there. Nothing is downloaded.

## What a run prints

One line per episode, and nothing else. What yt-dlp says is kept rather than
shown, and only a feed that fails has it replayed — its last lines under the
error, with all of it kept in the run's error log under `logs/error/`. `-v` has yt-dlp say more
and replays more of it, its `[debug]` lines left to the kept log. The episodes are counted from what yt-dlp
reports after all post-processing, so the closing figures are of finished files
on disk rather than of feeds walked.

The tables, the date range and the tools are all checked before anything is
downloaded, and one feed failing (a renamed channel, a geo-block) does not stop
the run: the failures are collected and named at the end.

## Being refused

| Refusal | What the run does |
| --- | --- |
| YouTube's *"Sign in to confirm you're not a bot"* | stops **that provider** on the spot (below) |
| a Cloudflare anti-bot challenge (403) | asks that feed again with `--extractor-args generic:impersonate` |

**The bot check.** Every YouTube profile asks as the android client
(`--extractor-args youtube:player-client=android`), which is handed the plain
player response rather than the challenge the default web client gets; a single
feed that needs another client can name one in its `extraArgs`, which come after
the profile's. When the refusal arrives anyway, yt-dlp has no special handling
for it — and because every feed is fetched with `-i`, so that one dead episode
does not end a feed, it would walk into the refusal once more for every
remaining episode, which is exactly what deepens the block. So the run watches
for it and stops that provider: the feeds and tables queued behind it are not
started, while tables of other providers carry on untouched. It is said once
where it happens and once more at the end, and the run does not report success.

**The Cloudflare challenge** is the opposite case: yt-dlp answers the 403 by
naming the argument that gets past it, so the run simply asks that feed again
and reports the episodes it then gets, rather than the refusal. Nothing else in
the run is affected, and a feed whose `extraArgs` already asks to impersonate is
left to its own answer. Getting past the challenge needs yt-dlp's
[impersonation dependency](https://github.com/yt-dlp/yt-dlp#impersonation);
without it there is nothing to retry with, and the run says so once and reports
the feed as failed.

---

**Options:** `ytdlp -h` lists every option and its default. **Shared rules:**
[file safety](../file-safety.md) ·
[stopping a run](../file-safety.md#stopping-a-run) — a stopped `ytdlp` finishes
the download in flight first ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[which ffmpeg](../requirements.md#which-ffmpeg-a-run-uses) ·
[what leaves the machine](../file-safety.md#what-leaves-the-machine) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
