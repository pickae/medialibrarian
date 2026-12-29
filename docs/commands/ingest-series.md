# `ingest-series`

Sorts, names and improves a library of TV shows in place: one folder per show
with a `Season NN` folder per season, every episode named after its title in
the catalogue, the show folder tagged with its TMDb (or TheTVDB) id - and each
episode put through the same per-file improvements an ingested film gets.

    ingest-series [options] <seriesDir>...

| At a glance | |
| --- | --- |
| **Takes** | one or more folders of shows, or one show's own folder - as video files, or as a season's DVD, Blu-ray or 4K Blu-ray discs: images (`.iso`) or disc folders (`VIDEO_TS`, `BDMV`) |
| **Writes** | in place: the improved `.mkv` and `.srt` sidecars; the sweeps also write lists under `logs/ingest-series/` |
| **Input** | changed — that is the job; each remuxed original is kept as `<name> - old.mkv` |
| **Reruns** | an episode that already has its `(old)` backup is not remuxed again, and a disc's titles already ripped are not ripped again |
| **Network** | TMDb, TheTVDB (with `tvdbApiKey`), OpenSubtitles, SubDL, and your own media server |

It is the counterpart of [`ingest-movies`](ingest-movies.md), and shares its
options, phase names and settings: what works on one video file - the track
flags, the lossless audio, the commentary transcription, the improved-copy
remux, the subtitles' sync test, the backups - is the movie ingest's, run on
each episode. What answers *which show is this, and what is each episode
called* is this command's own.

## What the names look like

The names are written for the server the `mediaServerNaming` setting names
(or else `mediaServer`), and names written for either are read back:

| | Plex | Jellyfin |
| --- | --- | --- |
| Show folder | `Show Title (2005) {tmdb-123}` | `Show Title (2005) [tmdbid-123]` |
| Season folder | `Season 01` (specials: `Season 00`) | the same |
| Episode | `Show Title (2005) - s01e02 - Episode Title.mkv` | `Show Title (2005) S01E02 Episode Title.mkv` |
| Two episodes in one file | `Show Title (2005) - s01e02-e03 - First Title.mkv` | `Show Title (2005) S01E02-E03 First Title.mkv` |
| `-r` converted copy | `… - s01e02 - Episode Title [AV1].mkv` | `… S01E02 Episode Title - AV1.mkv` |

- **A show already named for the other server is left as it is**, where this one
  reads it: every episode, and a show folder with its id in curly brackets
  (Jellyfin reads those from version 12 on). Plex does not read square brackets,
  so a folder that has them is renamed for it. A converted copy follows the
  spelling of its episode.
- The id tag goes on the **show folder only**: both servers read it there.
- The show's title stays in every episode name, so an episode copied out of
  its folder still says which show it is, and subtitle sites matching on the
  file name find it. Where a name would be too long, the episode title is
  shortened first.
- Jellyfin reads anything after ` - ` as a version label, so its episode title
  follows the token with a space only.
- The converted copy of `-r` sits beside its episode as a **second version** of
  it: Plex merges the two, Jellyfin offers the label. Episodes have no
  editions.
- An episode's own extras are named after it: `<episode>-deleted.mkv`,
  `<episode>-featurette.mkv` (`-deleted2` for the second).

## Default behavior

With no options, a run goes through every phase over the folders given:

- deletes release junk, as `ingest-movies` does (`movieJunkExtensions`)
- **rips a season's discs** into its episodes and extras, keeping the disc
  ([below](#discs))
- remuxes non-Matroska video into `.mkv`
- **lays the shows out**: a loose episode goes into a folder for its show with
  the subtitles and transcripts named after it
  ([how names are read](#how-an-episodes-name-is-read)), a
  season pack (`Show.S02.1080p…`) becomes that show's `Season 02`; `S1`,
  `Staffel 1`, `Series 2` folders are renamed `Season 01`/`02` (merged where two
  name one season); loose episodes go into the season folder their token names
  and specials into `Season 00`; extras whose file names say nothing are
  named after what they are, with `-A`
  ([below](#extras-whose-names-say-nothing)); extras folders are sorted into the folders the
  servers read (`Behind The Scenes`, `Deleted Scenes`, `Featurettes`, …) at show
  or season level - by the innermost folder that names a category
  (`Featurettes/Season 2/Interviews/`), else by the file's name, and into
  `Season 02` where a folder names a season the show has - and an extra that
  names an episode is put beside it, named after it; subtitles a release kept in a
  `Subs` folder go beside their episode as `<episode>.<xx>.srt`
- with `-A`, splits a file holding several episodes ([below](#splitting-a-multi-episode-file-split))
- refreshes track flags and finds the subtitle and audio roles and
  commentaries the file does not flag
- **carries over** from the media server's copy of each episode what the new
  one lacks ([below](#media-server-comparison-and-carry-over-plex))
- transcodes lossless audio, transcribes commentaries - each line put down to
  its speaker, as [ingest-movies does](ingest-movies.md#who-says-each-line) -
  and **remuxes each
  episode once** into an improved copy, keeping the original as
  `<name> - old.mkv` - with the same track choices `ingest-movies` makes: the
  languages kept are the show's own (the catalogue's original and spoken
  languages) and `keepLanguages`, at most one surround tier survives per
  language, audio descriptions and excess picture subtitles go, the commentary
  moves below the other audio; `-k` keeps what it names
- tests and syncs the subtitles that came with an episode before its remux
  takes them in
- **names each show and episode** ([below](#identifying-a-show)), and gives
  each episode's title tag and video track its new file name, in place
- downloads, syncs and tests the missing subtitles, searched for by the show's
  IMDb id with the season and episode; one that comes as ASS is kept with a
  plain `.srt` made from it, as in
  [ingest-movies](ingest-movies.md#subtitles)
- names numbered commentaries ([below](#commentary-names-names)) and gives the
  episodes their disc's chapters ([below](#chapters-chapters))
- compares each episode with the media server's copy
- with `-r`, converts the remuxes last of all

A folder that holds a film - one feature-length video, no season folder and no
episode token - is left alone and listed in
`logs/ingest-series/ingest-series-films-<folder>.txt`: it is
`ingest-movies`' to ingest. The reverse holds too: `ingest-movies` passes over
a folder that holds a show, says so, and lists it at the end of its run.

## How an episode's name is read

| Written | Read as |
| --- | --- |
| `S01E02`, `s1e2`, `SE01-E02`, `S01E02-E03`, `1x02` | season 1, episode 2 (and 3) |
| `Season 1 Episode 2`, `S1 Ep. 2`, `2nd Season Episode 3`, `Season Two Episode Five`, `Episode 6 of Season 24` | the season and episode it says |
| `Staffel 2 Folge 3`, `Saison 2 Épisode 5`, `Temporada 3 Capítulo 4`, and the Dutch, Italian, Portuguese, Scandinavian, Finnish, Polish, Czech, Hungarian and Turkish words | the same |
| `Episode 4`, `Folge 4` in a season folder | that season's episode 4 |
| `01 - Title`, `Show - 01`, `EP-01` in a folder numbered so throughout | that episode of the folder's season, or of season 1 loose in the show's folder |
| `301 Title` in season 3's folder | season 3, episode 1 |
| `2011-11-15` | the episode that aired that day |

**Counted episodes** are given their token by the layout (`01 - Title.mkv`
becomes `s01e01 - Title.mkv`), where at least three files, and nearly all of a
folder's, are numbered in the same place. Seasons counted straight through (1-13,
then 14-26) start at 1 again. Left as they are: a count that begins later than
its season, two files with one number, and specials.

**Season folders** are also known by a bare number (`1`), a number and a name
(`3 Winter`, holding 301, 302, …), a letter and a number (`R2`), or by all
their episodes being of one season.

**A show inside another folder** is a show of its own, and stays where it is: each
one in a collection (`A Presenter/First Show`, `A Presenter/Second Show`), and a
spin-off kept in its parent's folder.

**Loose episodes** go into a folder for the show their names give, one folder
however each spells it. A loose episode whose name gives no show
(`S01E02.mkv`) goes with the others when they are all of one show, and stays
where it is otherwise.

**With `-A`, a language model reads the rest**: the `episode-names` task
([models](../models.md)), turned off with `episodeNamesLlm=off`, is told the
folder's name and the file names. It places episodes whose names no rule can
read, loose ones whose show is unclear, and - in the tagging - a show folder no
catalogue knows by its name, such as a translated or abbreviated title. Its
answer counts only when it says it is sure and TMDb or TheTVDB has that show
with that season and episode, and never against a season the name itself gives;
everything else is left as it is, and said so.
Without `tmdbApiKey` or `tvdbApiKey` no episode name is asked about.

## Discs

**A season's discs - images (`.iso`) or disc folders (holding a `VIDEO_TS`
or `BDMV`) - are ripped into its episodes and extras before anything else
looks at the folder**, with MakeMKV's `makemkvcon`, the way
[`ingest-movies` rips a film's](ingest-movies.md#disc-images): the same
finding, reading and ripping, the same record of what is in place
(`logs/ingest-series/ingest-series-discs-done.txt`, by what the disc *is*,
so a rerun rips only what failed and does not read a finished disc again),
and the disc is always kept untouched - its structure held out of every
other phase. What differs is what a disc is taken for.

**Which show and season** is read off the folders the disc sits in and its
own name, as a release's files are:

| The disc | Is of |
| --- | --- |
| `Show (2005)/Season 1/Disc 1.iso`, `…/Season 1/Disc 2/VIDEO_TS` | the show of the folder, season 1, discs 1 and 2 |
| `Show (2005)/Season 1/VIDEO_TS` | the show, season 1: the season folder is the disc |
| `Show.S02D1.iso`, `Show S02 Disc 1.iso`, `Show Season 2 DVD1.iso` loose | the show its name gives (a new `Show/` folder, or the folder given when it is named for that show), season 2, disc 1 |
| `Show.S02.1080p/Disc 1.iso` | a season pack: the show, season 2 |
| `Show S01E05-E08.iso` | the show, season 1, starting at episode 5 |
| `… Bonus Disc.iso`, `… Extras.iso`, `… Special Features.iso`, a disc folder named `Bonus` | extras only: of its season, or with none, of the whole show |

A disc that names no season - `Show (2005) Disc 1.iso` - is left alone
with a warning: it may be a film's, and `ingest-movies` rips that. The other
way round, `ingest-movies` passes over a disc whose name or folder names a
season and leaves it for this command.

**Which titles are episodes.** Of every title a minute long or longer, the
same clips twice and a "play all" (three or more titles of the disc one
after the other, or two where a Blu-ray's clips say so) are left out; of
the rest, the titles that run as long as most of them do - from 0.6 to 2.2
times that length, so a short episode and a double-length pilot count - are
the episodes, and everything else is an extra. A bonus disc holds none.

**Which numbers.** The episodes are numbered in the order of the discs -
by their number in the set (`Disc 2`, `DVD2`, `BD2`, the `D2` of `S01D2`),
or from the first episode a disc's name gives - and of their titles on each
disc. A season's discs must be numbered 1 to N with none missing, as one
missing disc would shift every number after it; a single unnumbered disc
starts at episode 1. As everywhere in this command, **the numbers are not
changed afterwards to fit a catalogue**: a set that lists its episodes out
of order is named out of order, which the episode titles the tagging writes
make plain.

**Where they go.** Each episode is written `Show (2005) - s01e05.mkv`
(`S01E05` for Jellyfin) into the season folder the disc sits in, or a new
`Season NN`; the tagging adds its title. The extras go into that season's
`Featurettes` - a season-less bonus disc's into the show's - named from the
disc's own names, the rest `Extra 01`, `Extra 02` and so on, which are
[named](#extras-whose-names-say-nothing) with the season's other extras whose
names say nothing; then all are sorted into the folders the servers read. A
loose disc is moved into the folder its rips went to.

## Extras whose names say nothing

An extra named only by a ripper or a disc - `title_t03.mkv`,
`Show (2005)_t05.mkv`, `Title 3.mkv`, `00800.mkv`, `VTS_01_1.mkv`, a
numbered `Extra 01.mkv` (a disc's rip the disc left unnamed among them), or
the show's own name again - in a show's or a season's extras folders is
named after what it is just before the extras sorting, which reads the
names to put each extra in its folder on every run. With `-A`, a
web-searching language model (the `disc-extras` task, turned off with
`discExtrasLlm=off`) is asked once per show and season about all of them:
told the show and season, the names of the discs kept in the folder, and
each extra's length, chapter count, size, file name and languages, read with
`mkvmerge`. Only a name it is sure of is taken. dvdcompare.net is not asked,
as `ingest-movies` does first: its listings are of a film's releases.

The file is renamed in its folder with the sidecars that share its name, a
name taken counted clear of it. One the model could not name keeps its name,
and is not asked about again until `-P` says something else: what it was asked about is kept in
`logs/ingest-series/ingest-series-extras-asked.txt`, by content. A run
without `-A` asks nothing and records nothing.

## Identifying a show

1. The folder's title and year are looked up on TMDb (`/search/tv`), under
   every spelling the film matching knows (accents, numerals, articles, …).
2. A candidate needs a season for every season on disk, each with at least as
   many episodes as the highest episode number on disk.
3. Where several still fit, the episodes' measured lengths are compared with
   the catalogue's runtimes, and then whether the disk holds all of just one of
   them; a show is named only when exactly one is left.
4. When TMDb names none that fits, **TheTVDB** is asked the same way
   (`tvdbApiKey`, and `tvdbPin` for a subscriber-supported key), its show tried
   in its aired, DVD and absolute orders. A show only TheTVDB names is tagged
   `{tvdb-…}`, and the run says which order the server must be set to read it
   in (Plex: the show's *Episode ordering*; Jellyfin: the TheTVDB plugin).
   Without `tvdbApiKey` this step is skipped, and said so.
5. A folder whose own name finds nothing is looked up by the title most of its
   files carry.
6. Where no show holds every episode on disk, the only one of that title that
   lists nearly all of them is taken (at most one in ten missing from it), or
   the only one that holds them counted straight through its seasons. In a
   season with more episodes than the catalogue lists, an episode keeps its own
   name unless the catalogue's title is in it.
7. With `-A`, a show still unnamed is
   [put to a language model](#how-an-episodes-name-is-read), and the title it
   gives is looked up the same way.

**Episode numbers are never changed to fit a catalogue.** A show already
tagged is looked up by its tag. An episode named by its air date
(`Show - 2011-11-15.mkv`) is matched to the episode that aired that day, and an
`Episode 4` in a season folder is that season's episode 4.

### The lists tagging writes

All under `logs/ingest-series/`, one set per folder given:

| List | What it holds |
| --- | --- |
| `ingest-series-unmatched-<folder>.tsv` | shows nothing identified - fill in the id after the tab and feed it back with `-i` |
| `ingest-series-ambiguous-<folder>.txt` | shows more than one catalogue entry fits |
| `ingest-series-renames-<folder>.txt` | every rename made (or, in a dry run, that would be) and the order hints |
| `ingest-series-nearmisses-<folder>.txt` | what the catalogues were asked and answered, for the shows left alone (dry run) |
| `ingest-series-conflicts-<folder>.txt` | renames held back, the name being taken |
| `ingest-series-duplicates.txt` | shows kept in more than one folder |

## Planning the layout (`-O layout`)

    ingest-series -O layout Shows
    ingest-series -wO layout -i logs/ingest-series/ingest-series-layout-Shows.txt Shows

`-O layout` alone moves nothing. It lists every move and deletion the layout
would make, for you to edit and hand back, exactly as
[ingest-movies](ingest-movies.md#planning-the-layout--o-layout) does. A library
kept by hand is best brought in this way: lay it out by the plan, then
`-O tagging`.

## Feeding ids back (`-i`)

    ingest-series -O tagging -i logs/ingest-series/ingest-series-unmatched-Shows.tsv Shows
    ingest-series -wO tagging -i logs/ingest-series/ingest-series-unmatched-Shows.tsv Shows

The id after the tab is a TMDb number (`1234`), a TheTVDB one
(`tvdb-81189`), or an IMDb id (`tt0000001`). A dry run unless `-w` is given.

A show a model named in a dry run under `-A` is in the list with its id and a
`# model` note, so the run that carries it out needs no `-A`.

## Single-task sweeps (`-O`)

`-O` runs the named phases on their own, in the order typed: `layout`,
`roles`, `ocr`, `tagging`, `subtitles`, `commentary`, `names`, `chapters`,
`extras-chapters`, `split`, `plex` and `backups`. `layout`, `tagging`,
`subtitles`, `names` and `backups` are dry runs unless `-w` is given. `extras-chapters` and
`split` need `-A`. `-wO tagging` also sets the title inside each `.mkv` it
renames to the new file name, in place.

`-P "<text>"`, with `-A`, gives your own instructions for the extras' chapters,
the choice among ChapterDB's chapter sets, and the names of extras, numbered
commentaries and the speakers in their transcripts, each in the phase
[`ingest-movies -P`](ingest-movies.md#your-own-instructions--p) lists. With `-O`,
at least one of those phases has to be named
([what `-P` does and does not do](../models.md#your-own-instructions--p)).

Subtitles a `-wO subtitles` run has finished are recorded in
`logs/ingest-series/ingest-series-subtitles-done.txt`, by the show's id and the
episode, and skipped by later runs.

## Splitting a multi-episode file (`split`)

A file holding several episodes keeps its range name (`s01e02-e03`) unless the
run is given `-A`. With it, the file is cut into one file per episode:

1. the catalogue's runtimes of the episodes give where each seam should be,
   narrowed by the file's own chapter marks near it;
2. black frames and silences in a window round that point give the candidate
   seams - a seam is where black and silence meet;
3. a language model (the `episode-seam` task, see [models](../models.md)) reads
   what is said either side of each candidate and picks one, or answers
   *unsure* - which leaves the file whole and lists it in
   `ingest-series-unsplit-<folder>.txt`;
4. `mkvmerge` cuts at the chosen times without re-encoding, so the cut lands on
   the nearest keyframe. The original is kept as `<name> - old.mkv`.

A file that holds several cuts (ordered Matroska editions) is left whole.

## Media server comparison and carry-over (`plex`)

Each episode is looked up in the media server's show libraries by its show's
ids - the folder's tag and every other id the catalogue gives the show, since
the server may hold it under TheTVDB's where the folder carries TMDb's - and
its season and episode, and compared with the copy there the way
`ingest-movies` compares a film.

In a full ingest the same look-up starts as soon as the layout is done, and
what the server's copy has that the new one lacks is carried into the improved
copy, exactly as `ingest-movies` carries a film's: a soundtrack in a language
the remux keeps, a better one in a language the episode has, a commentary (with its transcript, or transcribed), the
commentary names and the chapters (named over numbered over none, timed by
the subtitles where the soundtracks cannot be). `-o plex` leaves both out.

## Commentary names (`names`)

A commentary the file only numbers ("Commentary 1") is named after who
introduces themselves in its first minutes, read by the commentary-names
model under `-A` from the episode's subtitles or a transcript of its opening.
The disc database is not asked: dvdcompare lists a show's commentaries per
disc, not per episode, and a track named after another episode's speakers is
worse than one left numbered. The list of what was named and what was left
alone is `ingest-series-commentarynames-<folder>.txt`.

## Chapters (`chapters`)

An episode of a tagged show with no chapters, or only numbered ones, is looked
up in ChapterDB under its show's title. A set is taken only when its title
names this episode - its `S01E02`, or its title - or, for an episode that
already has numbered chapters, when the set's marks fall where those are: the
episodes of one show run to the same length, and the length alone says nothing
about which episode a set is of.

`-R chapters` looks up the episodes that have named chapters too, and under `-A`
gives the extras that have chapters new ones, as
[`ingest-movies`](ingest-movies.md#chapters) does. `-R names` and, under
`-O subtitles`, `-R subtitles` ask again about the extras a model could not name
and go through the subtitles recorded as done.

## Not done for shows (yet)

- commentary names from the disc database (see above);
- a language model's help choosing between shows that fit equally well.

## Settings

`ingest-series` reads `ingest-movies`' settings - the logins, `spokenLanguages`,
`keepLanguages`, `losslessAudioTarget`, `carryBetterAudio`, `mediaServer`, `mediaServerNaming`,
`movieJunkExtensions` and the model switches it shares - plus its own:

| Setting | What it is for |
| --- | --- |
| `tvdbApiKey` | TheTVDB's v4 project key, for the fallback lookup |
| `tvdbPin` | the subscriber PIN a user-supported TheTVDB key needs; most need none |

The full list is on the [settings page](../settings.md).
