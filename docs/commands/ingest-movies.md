# `ingest-movies`

Sorts, cleans and improves a movie library in place: one folder per film, Plex
names with the IMDb id, subtitles in the languages the `spokenLanguages`
setting names (six by default), lossless audio converted to the target codec,
transcribed commentaries and the chapters the disc had.

    ingest-movies [options] <movieDir>...

| At a glance | |
| --- | --- |
| **Takes** | one or more folders of films, as video files, or as DVD, Blu-ray and 4K Blu-ray discs: images (`.iso`) or disc folders (`VIDEO_TS`, `BDMV`) - see [what a library can look like](#what-a-library-can-look-like) |
| **Writes** | in place: the improved `.mkv` and `.srt` sidecars (the converted lossless audio is made in RAM and only ever lands inside the improved `.mkv`); the sweeps also write lists under `logs/ingest-movies/` |
| **Input** | changed — that is the job; each remuxed original is kept as `<name> - old.mkv`, and a disc is kept untouched |
| **Reruns** | change nothing that is done: a film that already has its `(old)` backup is not remuxed again, and a disc's titles already ripped are not ripped again ([details](#running-it-again-changes-nothing)) |
| **Network** | TMDb, OpenSubtitles, SubDL, IMDb's title lists, ChapterDB and dvdcompare.net — the last two a few seconds apart, with some jitter — and your own Plex server |

## Default behavior

With no options, a run goes through every phase in one pass over the folders
given (one level deep, not the whole tree):

- **rips discs** - a DVD's, a Blu-ray's or a 4K Blu-ray's `.iso`, or its `VIDEO_TS` or `BDMV` folder - into the film and its extras, keeping the disc, naming the extras from the disc, dvdcompare.net's listing or, with `-A`, a web search ([details](#disc-images))
- **deletes release junk**: files with the `movieJunkExtensions` suffixes (`txt nfo exe doc sfv` by default - an empty setting deletes none), samples, `.mkv`s under 1000 KiB outside an extras folder, folders named `.unwanted` (qBittorrent's skipped files), and folders left empty
- **remuxes non-Matroska video** (avi, mp4, mov, …) into `.mkv`, deleting the source
- sorts loose films into a folder each, their subtitles and transcripts going with them, with extras where Plex looks for them (by keyword first, and optionally by a light language model for unmatched extras — `bonusCategoryLlm=off` skips the model)
- cleans folder, film and subtitle names; one already tagged with its year and id
  keeps its title as it is
- **joins a split film's parts**: `Your Film (2020) Part1.mkv` and `… Part2.mkv` become one `Your Film (2020).mkv` ([details](#split-films))
- **transcodes lossless audio to Opus** — or FLAC, the `losslessAudioTarget` setting — leaving lossy tracks as they are
- **finds forced and SDH subtitles the file does not flag**, and puts their flags right ([details](#subtitles-the-file-flags-wrong))
- **finds commentaries the file does not flag** and flags them before anything else reads the tracks ([details](#commentaries-the-file-does-not-flag))
- **reads picture subtitles into text** where a language has no text subtitle (needs `seconv`) ([details](#picture-subtitles-read-into-text))
- transcribes commentary tracks with whisper, and names numbered ones after who speaks in them (dvdcompare.net)
- **remuxes each film once into an improved copy**, keeping the original as `<name> - old.mkv` ([details](#what-a-full-ingest-does))
- tags names with the IMDb id (needs `tmdbApiKey`), gives each film's title tag and video track its new file name (in place, no further remux), looks up chapters, and downloads missing subtitles (needs an OpenSubtitles or SubDL login)
- last, **compares each film with the copy your Plex library already has**, if any ([details](#plex-comparison))
- with `-r`, after all of that, **converts the remuxes** and writes each converted copy beside its film ([details](#remux-conversion--r))
- with `-o`, any of the phases above is left out ([details](#leaving-phases-out--o))

Each phase can also be run on its own, over a whole library, and several in a
row: see [single-task sweeps](#single-task-sweeps) and [`-O`](#single-task-sweeps-chained--o).

**Contents:** [Default behavior](#default-behavior) · [Settings](#settings) · [Single-task sweeps](#single-task-sweeps) ·
[What a library can look like](#what-a-library-can-look-like) · [Disc images](#disc-images) · [Extras whose names say nothing](#extras-whose-names-say-nothing) · [What a full ingest does](#what-a-full-ingest-does) ·
[Naming films](#naming-films) · [Feeding ids back](#feeding-ids-back--i) ·
[Subtitles](#subtitles) · [Commentary transcripts](#commentary-transcripts) ·
[Commentary names](#commentary-names) · [Chapters](#chapters) ·
[Plex comparison](#plex-comparison) · [Remux conversion](#remux-conversion--r) · [Keeping everything](#keeping-everything--k) ·
[Leaving phases out](#leaving-phases-out--o) · [Chaining sweeps](#single-task-sweeps-chained--o) ·
[Several folders](#several-folders)

## Settings

Every step below that asks a language model does so only under `-A`
([models](../models.md#asking-for-it--a)); its setting turns it off under `-A`.

These are read from the environment:

| Variable | Needed for | Without it |
| --- | --- | --- |
| `tmdbApiKey` | naming films (TMDb lookups) | the lookup is skipped, and the run says so |
| `undatedYearLlm` | asking a web-searching language model (the `film-year` task in [models.md](../models.md)) for the release year of a folder that carries no year in its folder or file names; the model is told the undated folder name, file names, measured runtime and container write year | `on`; set to `off` to skip the model lookup (or skipped automatically when no web-capable model is configured) |
| `openSubtitlesUser`, `openSubtitlesPassword` | downloading missing subtitles from OpenSubtitles.org, the first source | the other sources below are still asked, and the run says OpenSubtitles was skipped |
| `openSubtitlesComUser`, `openSubtitlesComPassword` | asking OpenSubtitles.com second — a separate service, with free accounts of its own | it is not asked |
| `subDlApiKey` | asking SubDL third — the key a free account at subdl.com gets | it is not asked |
| `spokenLanguages` | the languages whose subtitles are fetched and tested; a code the language table does not know stops the run before a film is touched | the six it knows by default (en, de, fr, nl, es, it) |
| `subtitleAdsLlm` | whether a subtitle in a language subcleaner has no word list for (or when subcleaner is absent) is handed to a language model (`subtitle-ads`, see [docs/models.md](../models.md)): its first and last 20 cues are sent | `on` |
| `mediaServer` | the media server the library is kept for — `plex` or `jellyfin`: the one the library comparison reads, and the one the names are written for | `plex` |
| `mediaServerNaming` | the server the names are written for, where it is not `mediaServer`; `both` writes names that Plex and Jellyfin read, with an edition as ` - {edition-…}` | `mediaServer`; the names are then written and read the way that server spells them |
| `subtitleOcrEngines` | the engines a picture subtitle is read with, in the order to try them | the order below |
| `llmModels`, `llmUrl`, … | the language-model roster (see [Language models](../models.md)): a model that sees pictures serves the `vision` OCR engine (`subtitle-ocr` task) | `vision` is not tried; paddle and tesseract still are |
| `multiCut` | what a full ingest does about a film kept in [several cuts](#several-cuts-of-one-film): `off`, `report` how they differ, `insert`, which also writes [one file that plays them all](#one-file-that-plays-every-cut--wo-multicut) where the shorter ones are the longest with scenes left out, or `all`, which writes it too where they have scenes of their own | `off` |
| `joinFilmParts` | joining a split film's stacked parts into one file ([details](#split-films)) | `on`; `off` leaves the parts stacked, as the server stacks them |
| `losslessAudioTarget` | the codec the lossless audio is converted to | `opus`, at a per-channel target bitrate; `flac` takes the channels as they are, up to eight of them |
| `carryBetterAudio` | taking a [better soundtrack](#plex-comparison) from the library's copy in a language the film has: `on`, `add` or `off` | `on` |
| `carryAcrossCuts` | taking chapters and tracks from [another cut](#from-another-cut-of-the-film) of the film in the library: `off`, `cutOnly` for what only has to be cut, or `padding` for tracks that lack some scenes too | `off` |
| `bonusCategoryLlm` | sorting extras whose file name matched no keyword with a light language model (`bonus-category` task, see [docs/models.md](../models.md)): sends the extra's name, film title/year and any cached dvdcompare extras listing | on by default when a model is set up; `off` leaves unmatched extras in `Featurettes` |
| `discExtrasLlm` | asking a web-searching language model (the `disc-extras` task in [docs/models.md](../models.md)) to name the [extras whose file names say nothing](#extras-whose-names-say-nothing) - a disc's rips and files alike - that dvdcompare.net's listing does not: it is told the film, the names of the discs kept beside it, each extra's length, chapters, size, file name and languages, and the listing | `on`; set to `off` to leave those extras as they are named |
| `trackRoleLlm` | asking a light language model to classify a borderline subtitle or audio track from sampled cues, a short transcript, and its title/language (`on`/`off`) | `on`; skipped when no model is configured, or set to `off` to keep the deterministic rules alone |
| `plexUrl` | the Plex server the films are compared with | the server on this machine, `http://localhost:32400` |
| `plexToken` | that server's X-Plex-Token | the server is asked without one, which it refuses unless told to trust this address; the comparison is then skipped |
| `listProposalsLlm` | proposing additions to the hand-kept word and extension lists from logged refusals, near-misses, unmatched/ambiguous folders, and skipped files (the `curated-lists` task in [docs/models.md](../models.md), preferring a local reasoning model); writes proposals to `logs/ingest-movies-list-proposals-<timestamp>.txt` for manual review and never edits source files automatically | `on`; set to `off` to skip without asking any model (also skipped quietly when nothing was logged or no model is configured) |

With none of the three set, no subtitle is downloaded; the ones already beside
a film are still tested.

## Single-task sweeps

A full ingest does everything in one pass. Each of these phases, named in `-O`, does **one**
phase of it and nothing else: no conversion, no remux and none of the other
phases. They walk the **whole tree** below each folder given, so they can be
pointed at a library.

| Phase | Does only | By default | With `-w` | Leaves behind | Run it after |
| --- | --- | --- | --- | --- | --- |
| `-O layout` | the layout: junk deleted, discs ripped, videos remuxed into Matroska, a folder per film, extras sorted, names cleaned, split films joined, subtitles moved beside their film | dry run: lists every move and deletion | carries the layout out | [the plan](#planning-the-layout--o-layout), `logs/ingest-movies/ingest-movies-layout-<folder>.txt` | — |
| [`-O layout -i <file>`](#planning-the-layout--o-layout) | the moves and deletions in the plan you edited, then the remuxing and joining | dry run: counts them | carries them out | — | `-O layout` |
| [`-O roles`](#subtitles-the-file-flags-wrong) | measuring the subtitles for forced and SDH, and fixing those flags | writes as it goes | left off | — | — |
| [`-O ocr`](#picture-subtitles-read-into-text) | reading picture subtitles into `.srt` sidecars | writes as it goes | left off | sidecars beside the films | — |
| [`-O tagging`](#naming-films) | the server naming: IMDb id, editions, stacking token | dry run: prints every rename | carries the renames out, and sets the title inside each renamed `.mkv` to its new name | [lists](#the-lists-tagging-writes) in `logs/ingest-movies/` | — |
| [`-O tagging -i <file>`](#feeding-ids-back--i) | the same naming, from the id list you filled in | dry run: prints, writes only the conflicts and duplicates lists | renames, and brings the file up to date | — | `-O tagging` |
| [`-O subtitles`](#subtitles) | testing the subtitles already there | dry run: says which would be kept | syncs, deletes the out-of-step ones, downloads the missing | `logs/ingest-movies/ingest-movies-subtitles-<folder>.txt` | `-wO tagging` |
| [`-O commentary`](#commentary-transcripts) | transcribing commentary tracks | writes as it goes | left off | transcripts beside the films | — |
| [`-O names`](#commentary-names) | naming numbered commentary tracks | dry run | names the tracks | `logs/ingest-movies/ingest-movies-commentarynames-<folder>.txt` | `-O commentary` |
| [`-O chapters`](#chapters) | chapters from the ChapterDB archive | writes as it goes | left off | — | `-wO tagging` |
| [`-O extras-chapters`](#chaptering-the-extras--a) | chapters for the extras, worked out by the language model; needs `-A` (`-P` adds instructions) | writes as it goes | left off | — | — |
| [`-O plex`](#plex-comparison) | comparing with the Plex library | changes nothing | left off | — | `-wO tagging` |
| [`-O multicut`](#several-cuts-of-one-film) | reporting how the cuts of one film differ, and writing one file that plays them all | dry run: reports, and says which films could be one file | [writes that file](#one-file-that-plays-every-cut--wo-multicut) beside the cuts, which stay as they are | `logs/ingest-movies/ingest-movies-multicut-<folder>.txt` | — |
| [`-O backups`](#dropping-the-old-backups) | dropping the `(old)` originals the checks passed | dry run: says which would be dropped and which would stay, with the reason | tags the copies and drops the originals | `logs/ingest-movies/ingest-movies-backups-<folder>.txt` | `-wO tagging` |

`-O subtitles`, `-O commentary`, `-O names` and `-O chapters` take the films in name order and open each with
`[n/total] <film>`, its place in the folder, so a film nothing is done to still
shows up. What is said about that film follows, indented under it. For `-O commentary`
that is one line per commentary track. A transcription or a chapter write
that finishes later names its own film.

**`-w` on its own is refused.** Without `-O` naming `layout`, `tagging`, `subtitles`, `names`, `multicut` or `backups`
there is no dry run to carry out, and the run it would otherwise start is a full ingest.
Named with `roles`, `ocr`, `commentary`, `chapters`, `extras-chapters` or `plex` only, it is refused as well:
the transcription and the chapter lookups are not dry runs and the comparison changes
nothing, so there is nothing for `-w` to carry out. Beside a phase that has a dry
run it is left off those.

Following those dependencies, a library is brought up to date in this order:

```bash
ingest-movies -O tagging ~/Films     # review what the naming would do
ingest-movies -wO tagging ~/Films     # tag the films with their ids
ingest-movies -wO subtitles ~/Films     # subtitles, now searched for by id
ingest-movies -O commentary ~/Films     # transcribe the commentaries
ingest-movies -wO names ~/Films     # name them from those transcripts
ingest-movies -O chapters ~/Films     # chapters for the tagged films
ingest-movies -O plex ~/Films     # which of them the Plex library already has
ingest-movies -wO backups ~/Films     # drop the (old) originals the checks passed
```

## What a library can look like

Whatever a film arrives as, it ends up as **one folder per film**, with the
film, its other cuts as editions, its extras in the folders the server reads,
and its sidecars beside it:

```
Films/
  Your Film (2020) {imdb-tt0000000}/
    Your Film (2020) {imdb-tt0000000}.mkv
    Your Film (2020) {imdb-tt0000000} {edition-Director's Cut}.mkv
    Your Film (2020) {imdb-tt0000000} - old.mkv      <- the original, until -O backups
    Your Film (2020) {imdb-tt0000000}.en.srt
    Behind The Scenes/  Deleted Scenes/  Featurettes/  Interviews/
    Other/  Scenes/  Shorts/  Trailers/
    Your Film (2020).iso                             <- a disc, kept as it came
```

The id tag and the edition are written the way `mediaServerNaming` says
([The Plex names](#the-plex-names)); a split film's parts are
[joined](#split-films) into one file, and end in `Part1`, `Part2` only
where they cannot be. Films are expected one level below each folder given, which is as
deep as a full ingest looks; a folder holding film folders (a box set) is
fine for the sweeps, which walk the whole tree. These are the shapes that
get there - with a year in the name wherever there can be one, since the year
is what a folder is cut at and what the catalogues are asked by:

| Arrives as | Recognised when it looks like | Becomes |
| --- | --- | --- |
| **disc images** | `Your Film (2020).iso` loose in the folder given | its film's folder `Your Film (2020)/`, and the image is moved into it |
| | `Your Film (2020) Disc 1.iso`, `… Disc 2.iso` loose side by side - the names differing only by which disc of the set it is: `Disc N`, `Disk N`, `DVD N`, `BD N` | one film: the film from the disc it is longest on, the extras from them all |
| | `… Bonus Disc.iso`, `… Extras.iso`, `… Special Features.iso` beside them (or a disc folder named `Bonus`) | the same film's: extras only - the film and its other cuts are never taken from it, and on its own it gives extras alone |
| | `Your Film (2020) Part 1.iso`, `… part2.iso` (`pt`, `cd` the same) | the same film, split: each part's disc gives that part, its word as the disc writes it and its number held tight: `Your Film (2020) Part1.mkv`, `… part2.mkv`, which are then [joined](#split-films) into one `Your Film (2020).mkv` |
| | `Your Film (2020) {edition-Director's Cut}.iso`, `Your Film (2020) - Director's Cut.iso`, `Your Film (2020) Director's Cut.iso` | the same film: that disc's film is the edition `Director's Cut`, and an extra its disc repeats from another cut's disc is ripped once |
| | any images inside `Your Film (2020)/`, or inside `Your Film (2020)/Disc 1/`, `…/Disc 2/` | one film, named for the folder, whatever the images are called |
| | a folder of images named for different films (`Harbours/Film A (2001).iso`, `Harbours/Film B (2003).iso`) | a folder per film inside it |
| **disc folders** | `Your Film (2020)/BDMV/…` or `Your Film (2020)/VIDEO_TS/…` | the film and extras written into that same folder, beside the disc's structure |
| | `Your Film (2020)/Disc 1/BDMV`, `…/Disc 2/BDMV` | one film, in `Your Film (2020)/` |
| | `Your Film (2020) Disc 1/BDMV`, `Your Film (2020) Disc 2/BDMV` side by side | one film in a new `Your Film (2020)/`, the disc folders moved into it |
| **video files** | `Your Film (2020).mkv` loose in the folder given (or `.mp4`, `.avi`, … - remuxed into Matroska) | its folder `Your Film (2020)/` |
| | `Your Film (2020) Extended Edition.mkv` beside it | the same folder, as the edition `Extended Edition` |
| | `Your Film (2020) Part 1.mkv`, `Your Film (2020) Part 2.mkv` (or `cd1`, `cd2`) | the same folder, [joined](#split-films) into one `Your Film (2020).mkv` where the parts append cleanly, else left as the parts the server stacks (`Part1`, `Part2`) |
| **film folders** | `Your Film (2020)/` holding the film - under any release name (`Your.Film.2020.1080p.BluRay.mkv`), which is cleaned and put in step with the folder's | that folder, renamed |
| | several cuts in it, each the folder's name plus what tells it apart (`Your Film (2020) {edition-Director's Cut}.mkv`, `Your Film (2020) - Director's Cut.mkv`, `Your Film (2020) Director's Cut.mkv`) | the film's editions, picked between in the server |
| | the extras in a subfolder of the film's folder whose name ends in `Extras`, `Specials` or `Bonus` (in any case), or in `Featurettes` - what is inside may be nested | flattened into `Featurettes`, then sorted by their names' keywords, in some twenty languages and with or without their accents - and with `-A` a light model - into the other bonus folders |
| | extras named only by a ripper or a disc - `title_t03.mkv`, `Title 3.mkv`, `00800.mkv`, `VTS_01_1.mkv`, `Extra 01.mkv`, the film's own name again - in any of those folders | first [named after what they are](#extras-whose-names-say-nothing), where the listing or the model knows it, then sorted as above |
| | the extras already in `Behind The Scenes`, `Deleted Scenes`, `Interviews`, `Other`, `Scenes`, `Shorts` or `Trailers` | left where they are |

A disc whose name or folder names a season (`Show S01 Disc 1.iso`,
`Show/Season 1/Disc 1.iso`) is a show's: it is passed over, said so, and
[`ingest-series`](ingest-series.md#discs) rips it.

Not recognised, and reported rather than guessed at: a folder holding two
different films (the ambiguous list), a disc named only `Disc 2` beside
several films' discs, a Blu-ray protected with decoy playlists, and extras
lying loose beside the film in its folder rather than in a bonus folder -
they make the folder read as holding several films, and it goes on the
ambiguous list.

### Split films

A split film's parts - ripped from a split film's discs, or arrived as
files - are joined into one file at the end of the layout, so every phase
after it sees one film. The parts of one cut are the files in a film's
folder that name the same film and edition once the part token (`Part`,
`pt`, `cd`) comes off:

| Arrives as | Becomes |
| --- | --- |
| `Your Film (2020) Part1.mkv`, `… Part2.mkv`, `… Part3.mkv`, numbered 1 to N, with the same tracks in the same order (type, codec, language), the same picture (resolution, frame rate) and the same audio (channels, sample rate) | `Your Film (2020).mkv`: every track kept, subtitles included, and each part's chapters run on from the parts before it. The parts are kept as `Your Film (2020) Part1 - old.mkv`, … |
| `Your Film (2020) {edition-Director's Cut} Part1.mkv`, `… Part2.mkv` | `Your Film (2020) {edition-Director's Cut}.mkv`, beside the other cuts |
| parts whose tracks, picture or audio differ | left stacked, with a warning naming the part and track that differ |
| a part missing (`Part1`, `Part3`), doubled, or numbered with two words (`Part1`, `cd2`) | left stacked, with a warning naming the part |
| parts whose joined file is not as long as the parts together (two seconds a part either way), lacks their tracks, or has chapters that do not run on | left stacked: the joined file is thrown away |
| parts whose joined name, or one of whose `- old` names, is already taken | left stacked: nothing is overwritten |
| a part that itself holds several cuts (ordered Matroska editions) | left stacked, with a warning naming the part |
| a lone `Your Film (2020) Part1.mkv` | left as it is |
| `Your Film (2020) Part1 - old.mkv`, `… Part2 - old.mkv` beside `Your Film (2020).mkv`, from an earlier run | left as they are: a joined film is joined once |

`-O layout` joins too, and `joinFilmParts=off` leaves every split film
stacked. [`-O backups`](#dropping-the-old-backups) does not drop the parts'
`- old` copies, since no film carries a part's name any more: delete them by
hand once the joined film plays. A subtitle sidecar written for one part
(`… Part1.en.srt`) stays where it is, as its timing fits only that part.

### Running it again changes nothing

Every step can be run any number of times over the same library, and a run
over a finished one does no work:

- **A disc is ripped once.** Which titles of which disc are in place is kept
  in `logs/ingest-movies/ingest-movies-discs-done.txt`, by what the disc
  *is* - an image's size and first megabyte, a disc folder's size and its
  index file - and not where it is, so the renames that follow do not lose
  it. A disc whose titles are all in place is not even read again; one that
  got only some of them has only the rest ripped, under the names the first
  run would have given them. The disc itself is never changed. To have one
  ripped again, delete its line *and* what was ripped from it. The line also
  keeps which clips of the disc each title plays, which `-O multicut` checks
  its result against.
- **An extra is asked about once.** The extras the model was asked to
  name are kept in `logs/ingest-movies/ingest-movies-extras-asked.txt`, by
  content, so one it could not name is not asked about again, unless `-R names`
  is given (with `-A`; with `-O`, the `layout` phase does it) or your
  [instructions](#your-own-instructions--p) have changed; one it named
  no longer has a name that says nothing. A run without `-A` asks nothing
  and records nothing.
- **Nothing is overwritten.** A rip, a rename or a folder move whose name is
  taken is skipped and listed at the end of the run ([file
  safety](../file-safety.md)).
- **A name in its final form stays as it is**, and a folder that carries its
  id is not looked up again.
- **A split film is joined once**: its parts are kept as
  `<part> - old.mkv`, which no run reads as a part again.
- **A film is remuxed once**: its `(old)` backup, or the tag `-O backups`
  leaves in the backup's place, says it is done.
- **The sidecars and records say the rest**: a commentary with its transcript
  is not transcribed again, a film in the subtitles record is not tested
  again, a film with named chapters is not looked up, and an extra already in
  a bonus folder stays put.

## Disc images

**A disc - an image (`.iso`) or a disc folder (one holding a `VIDEO_TS` or
`BDMV`) - is ripped into the film and its extras before anything else looks
at the folder**, so every later phase finds the Matroska files it finds in any
rip. A DVD's, a Blu-ray's and a 4K Blu-ray's are all read by MakeMKV's
`makemkvcon`, which is needed only when a folder given holds a disc (MakeMKV
is not packaged by any distribution: build `makemkv-oss` and `makemkv-bin`
from its [forum's release post](https://forum.makemkv.com/forum/viewtopic.php?t=224)).
MakeMKV does the decryption; a disc it cannot decrypt is left as it is. An
SACD's `.iso` is not a video disc, and is passed over: it is
[`ingest-music`](ingest-music.md#disc-images)'s.

**The disc is always kept, untouched.** An image stays an image, and a disc
folder's structure is held out of every other phase of the run, so its VOBs
are not taken for samples or remuxed, its empty `AUDIO_TS` is not pruned and
its upper-case names are not lowered. A loose disc is moved into its film's
folder once something has been ripped from it.

[What a library can look like](#what-a-library-can-look-like) says which
discs are taken as one film's. A disc holds many more titles than it has
things on it, so of every title a minute long or longer:

| Title | Ripped as |
| --- | --- |
| the longest, the sharper picture winning a tie (a 4K set's film comes from the 4K disc), not on a bonus disc | the film, under the folder's name - or a loose disc's, without the disc words - as the edition or part its disc's name says, where it says one; each edition's or part's discs give a film of their own |
| of feature length (45 minutes, and three quarters of the film's) and a minute or more longer or shorter than the film, on one of the film's own discs | another cut, as an [edition](#the-plex-names) of the film |
| the film again: the same clips, or its length to within a minute (another language's credits, the Blu-ray copy in a 4K set) | not ripped |
| a piece of the film: a Blu-ray title made only of the film's own clips (the scene menu) | not ripped |
| a "play all": other extras of the disc one after the other - by their clips on a Blu-ray, by their lengths on a DVD | not ripped |
| anything else | an extra, into `Featurettes`, from which the bonus sorting spreads it over the other bonus folders |

A Blu-ray with several titles of the film's length made of the very same clips
in another order is a protected one, only one of whose playlists plays the
film right, and which one cannot be told from the disc: it is left as it is,
with a warning.

**Each extra is named by the first of these that knows it:**

1. the disc itself, where the title carries a name that is not a number, a
   file name or the disc's own name;
2. [dvdcompare.net](https://www.dvdcompare.net)'s listing of the film's releases (for a disc whose name
   carries the film's year), where exactly one listed extra runs the title's
   length to within two seconds, and no other title fits that extra.

An extra neither names is ripped as `Extra 01`, `Extra 02` and so on, and
another cut as `Alternate Cut` - and each such extra is then named, with
`-A`, the way [any extra whose name says nothing](#extras-whose-names-say-nothing)
is.

**Each title stands on its own.** It is ripped into a scratch directory - beside
the film on the same disk when it is too large for the RAM scratch - checked
against the length the disc gives it, and put in place at once. A title that
fails is warned about and left for the next run; the others are kept, and the
run ends saying how many of the film's titles are in place.

## Extras whose names say nothing

An extra that came named only by the ripper or the disc - `title_t03.mkv`,
`Film (2001)_t05.mkv`, `Title 3.mkv`, `00800.mkv`, `VTS_01_1.mkv`, a numbered
`Extra 01.mkv` (a disc's rip the disc left unnamed among them), or the
film's own name again - is named after what it is just before the bonus
sorting, which reads the names to put each extra in its folder. It is looked
for in every extras folder of a film (`Featurettes`, the other bonus
folders, or one ending in `Extras`, `Specials` or `Bonus`), and read with
`mkvmerge` for its length, chapters, picture and languages. Its name comes
from the first of these that knows it:

1. dvdcompare.net's listing of the film's releases - the release its
   picture says (4K, Blu-ray or DVD) - where exactly one listed extra runs
   the file's length to within two seconds, and no other file fits it;
2. with `-A`, a web-searching language model (the `disc-extras` task, turned
   off with `discExtrasLlm=off`), asked once per film about every extra
   still unnamed: told the film, the names of the discs kept in its folder,
   each extra's length, chapter count, size, file name and languages, and
   the listing. Only a name it is sure of is taken.

The file is renamed in its folder with the sidecars that share its name, a
name taken counted clear of it (`Harbour Lights (2).mkv`), and the bonus
sorting that follows, which every run does over `Featurettes`, places it by
its new name. One an earlier run had already sorted into another bonus
folder by the name that said nothing goes back into `Featurettes` when its
new name's keywords say another folder, to be sorted again. One nothing names
keeps its name, and the model is not asked about it again until `-P` says
something else or `-R names` is given
([reruns](#running-it-again-changes-nothing)).

## What a full ingest does

ChapterDB and dvdcompare.net are asked at a polite pace, a few seconds apart
(each site's row in [`sitepaces.tsv`](../../medialib/config/sitepaces.tsv);
the `sitePacesTable` [setting](../settings.md) points at your own table) -
and one that asks for fewer requests is left alone for 30 seconds, then longer
each time it asks again, up to an hour -
so asking them about a whole library takes a while. The full ingest doesn't
wait for that: once the names have settled, early in the run, each site is
asked in the background about every film that will need it, while the
run carries on with the transcoding, transcription and remux. The tagging
names more folders, so those are handed over too. Commentary naming and
chapters come last, after the subtitle downloads, and by then the answers are
usually all in. If those lookups are still going, the run says so and waits
for them.

The work on the films themselves overlaps the same way, each kind on the part
of the machine it uses:

- **Subtitles are fetched ahead.** In the background, the run asks TMDb
  which film each folder is (the same questions the tagging asks at the end,
  whose answers it then reuses) and downloads the missing subtitles of every
  film it got an id for while the rest of the run goes on. They are still
  fetched one film at a time, and this is finished before the tagging
  renames anything. A film it did not get to is fetched after the tagging.
- **The lossless transcode beside the transcription.** With whisper on the GPU, the
  transcode runs at the same time as the commentary transcription, one job
  narrower so whisper keeps its cores. With whisper on the CPU they would only
  fight over the same cores, so the transcode goes first.
- **Each film is remuxed as soon as it is ready**: once its own converted
  lossless tracks and transcripts are done and its subtitles have been
  fetched, one film at a time, while the transcode and the transcription
  carry on with the others. The films it didn't get to are remuxed after the
  transcription.
- **One disk-heavy job at a time per spinning disk.** A lossless transcode, a
  commentary extract, a remux and a subtitle sync against the film all read a
  whole film, and on a hard disk two of them at once are slower than one after
  the other. So they take turns on each spinning disk, which the run detects,
  encrypted and LVM disks included. An SSD or NVMe disk is shared.

Each film's lines from the background work are printed together when that film
is done, rather than mixed into the other work's output.

### Subtitles

Subtitles are downloaded after the films are tagged with their IMDb ids, and a
tagged film is searched for by its id, so only a subtitle catalogued under that
very film is taken — never one for a remake or another film of the same name. A
downloaded subtitle is kept only when it lines up with the film's speech at one
offset far better than at any other, however far that offset is from where it
started; a subtitle that fits nowhere in particular belongs to some other film
or cut and is thrown away, to be tried again on the next run.

The sources are asked in turn, each only once its login is set (see
[Settings](#settings)): OpenSubtitles.org, then OpenSubtitles.com, then SubDL.
When a source has none, or the ones it had were thrown away, the next is asked —
up to two subtitles from each source and five in all, every one put to the same
test whichever source it came from. A thrown-away subtitle is not offered again
in that run, but nothing remembers it past the run.

A source can hand over an ASS subtitle rather than SubRip. It is kept as
`<name>.xx.ass`, and a plain `<name>.xx.srt` is written from it for the players
that show no ASS. The `.srt` goes through the test; the `.ass` follows its
verdict. When the `.srt` is kept, the `.ass` loses the cues the advert cleaning
took out of the `.srt` and is synced to it. When the `.srt` is thrown away, the
`.ass` goes too. An `.ass` that an older run left without its `.srt` gets one
and is tested the same way.

Before it is tested, a downloaded subtitle has its adverts taken out — the cues
a catalogue or an uploader adds before the film starts or after it ends — by
[subcleaner](https://github.com/KBlixt/subcleaner). It is optional, and not
packaged anywhere:

```bash
git clone https://github.com/KBlixt/subcleaner ~/.local/share/subcleaner
chmod +x ~/.local/share/subcleaner/subcleaner.py
ln -s ~/.local/share/subcleaner/subcleaner.py ~/.local/bin/subcleaner
```

subcleaner only knows the words of a few languages by heart; for the others to
be cleaned too (German, French and Italian among ours), set
`require_language_profile = false` in its `subcleaner.conf` — the file appears
in `~/.local/share/subcleaner` the first time it runs. Where subcleaner has no
word list for a language (or is not installed) and a language model is set up
(the `subtitle-ads` task, see [docs/models.md](../models.md)), the first and
last 20 cues are shown to the model and only advert cues from those shown cues
are removed (`subtitleAdsLlm=off` turns this off). When neither cleans a
language, the run warns once a language.

Where the film carries a picture subtitle of its own (a Blu-ray's or a DVD's,
not forced), the times its lines are on screen stand in for the speech: they
are exact, and they still work where speech detection does not — a musical,
whose sung lines over an orchestra it cannot pick out. A subtitle that does not
line up with them is still tried against the speech before it is thrown away.

### Subtitles the file flags wrong

Many discs carry a forced or SDH subtitle that is neither flagged nor named as
one, and a film in a foreign language often flags its one full subtitle as
forced. So when the track flags are refreshed, each film's subtitles are
measured, and a flag the measurement disagrees with is set or cleared in the
same header edit:

| Measured | What it says |
| --- | --- |
| how many lines a subtitle has, beside the longest other subtitle of the film | under a quarter of it is **forced** (the signs and the odd foreign line); a track flagged forced with more than 60% of it is the **whole dialogue**, and loses the forced flag and the word "forced" from its name |
| the text of a text subtitle that says it is the plain one | when one line in ten or more is a sound in brackets, a note of music or a speaker's name in capitals, it is **SDH** |

The line counts come from the statistics tags mkvmerge writes into a file; for a
file without them, ffprobe counts the packets, which reads the whole film. A
Blu-ray's picture subtitle spends two packets on each line. Nothing is measured
against a subtitle of fewer than 100 lines, one counted at over 5000 (a picture
subtitle that redraws its lines packet by packet), or a commentary, and a
commentary subtitle is never changed. Each correction is logged in one line
saying what the file said and what was measured. Only the flags (and that
name) change: no track is dropped for its role, so `-k tracks` keeps every
one, and `-o roles` leaves the flags as the file has them.

A downloaded `<name>.xx.srt` whose text reads as SDH is muxed in flagged SDH and
named "SDH". The sidecar keeps its `.xx.srt` name, which is what tells the next
run's download that the language is there.

Where a subtitle sits near one of those thresholds, could not be measured
against a reference track, or carries an unrecognized descriptive title, a
light [language model](../models.md) (the `track-role` task) can be asked with
sampled subtitle cues and the track's title and language. Clear tracks never
call a model, only high-confidence answers change the role, and setting
`trackRoleLlm=off` turns this off.

An audio track is read the same way when neither a flag nor a known name
settles it but its title says more than its language and channels: the
model gets the title, language and flags. What it reads changes the flags:

- **A commentary or an audio description** is flagged as one, and an interview
  as a commentary, which has no flag of its own.
- **A score or effects track** gets no language (`zxx`).
- **None of them** is the film's default or original track.

### Picture subtitles read into text

A Blu-ray's subtitles (PGS) and a DVD's (VobSub) are pictures of the lines: a
player shows them, but nothing can search, restyle or sync them. Where a film
has no text subtitle in a language `spokenLanguages` names, and no sidecar for
it beside the film — none was downloaded ahead of the remux, or none passed the
sync test — its picture subtitle in that language is read into one by OCR, just
before the remux, and muxed in like a download. Each role gets its own sidecar
(see [Subtitles the file flags wrong](#subtitles-the-file-flags-wrong)):

| Picture subtitle | Read into |
| --- | --- |
| the plain one — the longest, where there are several | `<name>.xx.srt` |
| the SDH one | `<name>.xx.sdh.srt`, muxed flagged for the hearing impaired; and `<name>.xx.srt` when there is no plain one and no SDH text subtitle |
| the forced one | `<name>.xx.forced.srt`, muxed flagged forced |
| a commentary's, or a broadcast's (DVB) | nothing: it stays a picture |

Its lines keep the picture subtitle's own times, so it is in step with the
film by construction, and is not put to the sync test.

The reading is done by Subtitle Edit's `seconv`, which is optional: without it
picture subtitles stay pictures, and the run says so once at the start. It is
a self-contained download from the
[Subtitle Edit releases](https://github.com/SubtitleEdit/subtitleedit/releases):

```bash
tar xzf SeConv-Linux-x64.tar.gz -C ~/.local/share/seconv
ln -s ~/.local/share/seconv/seconv ~/.local/bin/seconv
```

A film's subtitles may be in any language, so an engine that reads them all is
preferred wherever the machine can run it at speed. Each is tried where it is
ready, and one that fails or reads nothing hands the subtitle to the next:

| Order | Engine | Languages | Needs |
| --- | --- | --- | --- |
| 1 | `vision`, a vision model | any | a vision model in the [model roster](../models.md) for the `subtitle-ocr` task (local and cheap preferred, light lean) |
| 2 | `paddle` (PP-OCR) on the GPU | a hundred-odd | `paddleocr` with a CUDA build of paddle, and 2 GiB free on the card — asked afresh for each subtitle, since another program may hold it |
| 3 | `tesseract` on the CPU | the ones whose data is installed: `apt install tesseract-ocr-fra` for French, `tesseract-ocr-all` for all | `tesseract` |
| 4 | `paddle` on the CPU, the GPU hidden from it | a hundred-odd, at about a second a line | `paddleocr` |

`paddleocr` installs with `pipx install --python python3.12 paddleocr`, then
`pipx inject paddleocr "paddlepaddle<3.3"` (3.3 fails on the CPU). For the
GPU, a CUDA build takes its place - here for CUDA 12.9, about 8 GB installed:

```bash
pipx runpip paddleocr uninstall -y paddlepaddle
pipx runpip paddleocr install "paddlepaddle-gpu==3.2.2" \
  --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ \
  --extra-index-url https://pypi.org/simple
```

A GPU too full for paddle after all is one
more failure the next engine answers, so the run never stops over it. A
language tesseract has no data for is said once. `subtitleOcrEngines` names
other engines or another order.

Measured on a French Blu-ray, against the pictures:

| Engine | Forced track, 57 lines | Full track, 1,342 pictures | Reads |
| --- | --- | --- | --- |
| `vision`, a 35B-A3B model, 16 pictures a request | 3 s | 43 s | best: accents, quotes and line breaks right; a slip in a word now and then |
| `vision`, the same, one picture a request | 2 s | 210 s | as well, but a blank picture gets an apology and two-line pictures lose their break |
| `vision`, a 27B model, one picture a request | 5 s | 237 s | as well |
| `tesseract` | 9 s | 232 s | well, but `V` comes out as `\/`, `Il` as `\|\|` and accented capitals lose their accent |
| `paddle` on the CPU | 90 s | 27 min | garbles about half the lines, with seconv's picture cleaning or without it |

The `vision` engine walks the `subtitle-ocr` ladder from
[`models.toml`](../models.md) (or the single-model `llm…` settings), starting
the first server with `serve` when the GPU has `serve_mib` free, and falling
through to the next model or server — and then to paddle and tesseract — when
none can be had. Up to 16 pictures go in one request at a 4,096-token context
(scaled down for smaller contexts; `subtitleOcrBatch` sets the most, see
Batching in [models.md](../models.md)), with concurrency held to the model's
`jobs` setting since batching carries the speed.

For example, a small vision model started on port 8082 when the card is
free, falling back to the larger model on port 8080 when that server holds
the card:

```toml
[models.vision-local]
url = ["http://127.0.0.1:8082/v1", "http://127.0.0.1:8080/v1"]
serve = "llama-server --model /models/vision.gguf --mmproj /models/mmproj.gguf --port 8082"
traits = { vision = true }
```

The film's picture subtitles are taken out with `mkvextract` first, all in one
pass: `seconv` handed the film itself would hold the whole of it in memory.

`-o ocr` leaves the picture subtitles as they are.

### Commentary tracks

A track counts as a commentary when its mkv commentary flag says so *or* when its
name does — in any of the supported languages, so a German disc's
"Audiokommentar" is picked up as readily as an "Audio Commentary". Other words for
people talking count too: an interview, a discussion, a panel, a Q&A, a lecture,
an audio essay, "in conversation with" - the words that sort a bonus file into
`Interviews`, unless the name also gives a surround layout, which makes it a
soundtrack. Commentary is
transcribed **in the language it is spoken in** — read from its track name or
language tag, and heard by whisper when neither says:

| Commentary spoken in | Transcripts written |
| --- | --- |
| English | `<name>.en.srt` |
| another supported language | the native `<name>.xx.srt` *and* an English translation |
| anything else | only the English translation |

### Commentaries the file does not flag

A disc's commentary often arrives with neither the flag nor a name that says
what it is — "English", "Stereo", or no name at all. Left like that it is not
transcribed, and the remux may even drop it as a lesser copy of the main mix.

So before anything reads the tracks, each film still to be improved has its
mono and stereo audio tracks after the first one listened to: three minutes,
in three windows from the middle of the film, of each of them and of the
film's first audio track, heard by whisper. A commentary gives itself away
twice over:

| Signal | A commentary | A downmix, the original mono, a dub, a score |
| --- | --- | --- |
| how much of it is speech | far more than the film: it is talked over end to end | about as much as the film, or none at all |
| how many of its words the film's track also has | few: the dialogue is ducked under the commentators | most of them — except a dub, which is in another language |

A track both say so of is flagged as a commentary and named "Commentary N" in
place, which the commentary naming later replaces with who speaks in it. When
only one signal fires and a language model is set up (the `commentary-judge`
task, see [models](../models.md); turned off with `commentaryJudgeLlm=off`),
the model is sent the whisper transcripts already taken from the main and
suspect tracks, along with their names and languages. Only a high-confidence
`commentary` (flagged and named like above) or `description` (flagged for the
visually impaired) is acted on automatically; any other opinion — a dub, an
isolated score, music and effects, unsure, or lower confidence — leaves the
track unflagged and adds the model's opinion to the end-of-run list to be
listened to. Without a model, the track is left as it is and listed at the end
of the run. A track flagged for the visually impaired, or named as an audio
description, a score or music, is not listened to at all.

A commentary the file does flag but leaves without a name is numbered the same
way, among the others in file order. Otherwise its transcript would be called
just "Commentary", like every other unnamed one, and the commentary naming
could not tell them apart.

This needs whisper, so it runs only when the transcription does, and only on
films that have not been improved yet.

### The remux

As the last work on each film it remuxes an improved copy in **one** `mkvmerge`
call, so the film is remuxed once and only one output exists at a time:

| What | What the remux does |
| --- | --- |
| Lossless audio converted to the target codec | the `losslessAudioTarget` setting: `opus`, the default, at a per-channel target bitrate, a lower one for commentaries, or `flac`, which takes the channels as they are, up to eight of them. A track the target cannot take stays lossless. A TrueHD Atmos bed loses its objects either way, since both carry the discrete bed. The conversion is swapped in place, keeping index, language, name and flags; it is encoded into RAM and never written beside the film, and a run cut short encodes it again next time |
| Excessive audio and image-subtitle tracks | dropped: everything not in a kept language - the `keepLanguages` setting, a comma list of ISO 639-1 codes, `en` by default - or the film's own language. That is TMDb's original language (with `tmdbApiKey` set), asked by the id the folder carries or the tagging would give it, and the first audio track's as well when TMDb lists it as spoken in the film or lists no spoken languages - TMDb has some films' original language wrong, and some films are made in several. With no answer, or no soundtrack in the original language, it is the first audio track's alone. Chinese varieties (Cantonese, Mandarin, ...) count as one language, as do the written Norwegians, Serbo-Croatian, Arabic, Persian and Malay, since discs tag them unevenly. Commentary **audio** is exempt from the excessive-language rule, so a foreign-language commentary is never dropped from the film its subtitles were just made for |
| Downloaded subtitles (`<name>.xx.srt`) that passed the sync test, and the ones read off a picture subtitle, with their `.forced.srt` and `.sdh.srt` siblings | muxed in (one downloaded as ASS twice, the `.ass` first and its `.srt` after it), placed after the other subtitles and before the commentary ones, a forced one flagged forced and an SDH one flagged for the hearing impaired — unless the film already carries a text subtitle of that language and role. A plain `.xx.srt` that reads as SDH goes in flagged SDH. A picture subtitle, or a text one of another role, doesn't count, so the sidecar goes in beside it. The `.srt` stays beside the film |
| Commentary audio | moved below the other audio tracks |
| Commentary transcripts | appended, each tagged with its own language; one that tells its speakers apart goes in twice under the same title, the `.ass` with the names first and the plain `.srt` after it — a film already carrying one of the two gets only the other |
| The **original** flag | set on the soundtracks and full subtitles in the film's original language (TMDb's, when the file has a soundtrack in it) and cleared on every other audio and subtitle track, commentaries, audio descriptions and forced or SDH subtitles included. The track-flag refresh sets it the same way once the folder carries its id; with no original language known it is left as the file has it. Jellyfin shows it; Plex is not known to read it |
| Dual-layer Dolby Vision profile 7 | **normalised to single-layer profile 8.1**, so DV survives on hardware that cannot read the enhancement layer. HDR10+ in the base layer is kept next to it, so a player that has only HDR10+ still gets it. Metadata only — the video is **never re-encoded**. Needs `dovi_tool` |
| A Dolby Vision level that overstates the video, whatever the profile | **corrected**, in the container metadata only: a player refuses a file that asks for more than its hardware has |
| Profile 5, profile 8.x, HDR10, HDR10+ and SDR | left untouched |
| An attached image (cover art, a thumbnail) | **deleted**, in place and with or without a remux: players that read it as a second video stream give up on direct play — the Plex app on Android TV falls back to a transcode that loses Dolby Vision and Atmos. Fonts and other attachments are kept |
| A Dolby Vision claim the video does not back up | **dropped**, so the file stops lying about itself (below) |

What the container reports is only a claim, so every DV file's stream is probed
for an RPU that is really there, and a hollow claim is stripped, leaving the
file reporting what its bitstream really is. A file whose RPU is really there is
only checked, never rewritten, and a copy that came out less HDR than the source
is thrown away and the original left alone.

The original is preserved as `<name> - old.mkv`, so nothing is lost but an
attached image, which is deleted before the remux, and a rerun is a no-op — which is also what makes the Dolby Vision work a one-time job per
film: a film that already has its `(old)` backup is not remuxed again. Once the
copy has stood the checks, [`-O backups`](#dropping-the-old-backups) drops that
backup.

### The Plex names

Last, once each film is the file it is going to stay, the folder and everything
in it are renamed — renamed only, in place — into the three names the server
reads:

| Name | Goes on | What it does |
| --- | --- | --- |
| `{imdb-ttXXXXXXX}` | the folder and every file | forces the match |
| `{edition-...}` | a folder's second, third and fourth *version* of one film | the server collapses them into one film with a named picker: `Your Film (2020) colorized.mkv` becomes `Your Film (2020) {imdb-tt0000000} {edition-Colorized}.mkv` |
| `Part1` / `cd1` | a split film's parts, where they are not [joined](#split-films) | stays **last**, because that is where the server's scanner reads it — a tag appended after it would stop the parts stacking at all |

The `mediaServerNaming` setting names the server the names are written for —
`plex` (the default) or `jellyfin`. For Jellyfin the id tag is written
`[imdbid-ttXXXXXXX]` or `[tmdbid-XXXXXXX]`, and an edition as a version label
after the whole name instead of a tag: `Your Film (2020) [imdbid-tt0000000]
- Colorized.mkv`. The parts of a split film follow a dash there too,
`… - Colorized - Part1.mkv` beside `… - Part1.mkv`: without it Jellyfin takes
the two versions for two films. A name written either way is read back the same, so a library
may be switched to the other server and the run still tells every film apart:
the id is read off both spellings, and the record a run keeps across runs
answers a film under either of its names.

An edition tag says what a cut **of the film** is, never what the file
holding it is: a resolution, an audio track or codec, a source (Blu-ray,
DVD, streaming, broadcast), an encoder or a release group stay out of it,
and it is normal for a film to have no edition tag at all. Three steps
settle what comes off a name and what stays. First, any blacklisted name
fragments (`data/fragments.txt`, or the file given with `-f`) and the
download's own marks come off — in `-O tagging` just as in layout: a
leftover wearing a whole release's worth of them names nothing and renames
clean, a bracketed download-detail group beside a real edition comes off
leaving the edition standing ("50th Anniv (1080p BluRay x265 10bit
Tigole)" is "50th Anniv"), and one stray mark comes off leaving the
film's own words standing ("2001 Restoration 1080p" is the edition
"2001 Restoration"). What is left becomes an `{edition-...}` tag only
where its words settle as a cut of the film against the vocabulary shipped
with the code (`medialib/lib/editions.py` — extended there when a real
library shows a cut it misses); bare nouns need a qualifier carrying them,
so "Final Cut" settles and a title's own "The Cut" does not. Whatever
settles on neither stays on the name under the id tag, for whoever shelves
the film to decide. In a run that could ask a model what a cut is (`-A`
with a web-capable one set up) the rules settle nothing themselves: every
file whose words still stray past the film's name after fragments and
download details come off is put to the model, and its sanitized answers
are what get written into those names — an empty answer means no edition
and the words stay. A tag or version label already written on a name reads
back verbatim whatever it says: these rules govern what gets written, not
what stands, and neither the folder's own wording nor the pipeline's
markers (`AV1`, `Multi-Cut`) is ever undone.

Every sidecar follows its own film, including a commentary transcript whose name
extends the film's. The `(old)` backup keeps its own name, and running the
ingest again changes nothing.

## Naming films

**`-O tagging` does only this phase** — no conversion, no remux, no downloads, no
transcription — and does it as a **dry run** unless `-w` is given, printing
every rename it would make. With `-w`, a renamed `.mkv` also gets its new file
name as its title and its video track's name, written in place with
`mkvpropedit`; films that keep their name are not opened.

Nothing is renamed for a film TMDb could not name,
nor for a folder holding a film that is not its own; those go on
[the lists](#the-lists-tagging-writes) instead. Requests to TMDb are paced to ten a
second.

### A year Plex cannot see

Before anything is looked up, a folder whose **year is not written where a
reader can see it** is renamed onto one where it is:

| Written as | The problem |
| --- | --- |
| a separator where the space before the bracket should be (`The Movie-(1999)`) | not a year to Plex's scanner |
| a run of spaces instead of one | the title carries a trailing space into every lookup |
| a year that kept only one of its two brackets | not a year to Plex's scanner |

The name is put right on the disk, so the folders no catalogue can name are
fixed along with the ones it can.

### Undated folders

When a film, concert, special or documentary has no year in either its folder
name or its file names — and a web-capable language model is configured for
the `film-year` task ([models.md](../models.md)) — the tagging pass asks the
model for the original release year unless `undatedYearLlm=off`. It sends the
undated folder's name, its file names, and (when available) the measured
running time and container write year.

A returned year is accepted only when the model reports high confidence and
the year is a plausible 4-digit release year (`1888` through next year) not
later than the file's written year. It is **never** used to rename files on
its own: it only feeds the deterministic TMDb identification ladder, which
still verifies the candidate's title, runtime and container-year guards (and
falls back to undated identification if TMDb does not confirm it). Dated
folders never call the model.

### When a title matches

A film is named when **one** candidate carries its title — primary, original or
any alternative — and was released in the folder's year *in some country*, which
is what keeps a festival premiere and a release a year later from being two
different films. "Carries its title" is not a string compare. All of these are
one title said differently, and the readings **compose**, so a name that went
wrong in several ways at once is still found:

- an accent dropped, or written out the way a language writes it when it cannot
  be reached — `ä` reads as `a` and as `ae`, `ø` as `o` and as `oe`;
- a dash, apostrophe, comma or point written as a space, or as nothing at all,
  which is also how an abbreviation with its points meets one without;
- a roman numeral or a spelled-out one for an arabic one — `Part II`, `Part
  Two` and `Part 2` are one number — and the word that only *labels* a number
  dropped beside it, so `The Hills Beyond 2` meets `The Hills Beyond Part 2`
  and `Falkenauge 2. Teil`;
- a trailing `1` dropped altogether — the first of a series is written
  `Nordwind I`, `Nordwind 1` and `Nordwind` and meant identically. Only the
  first at the end: a trailing `2` is the sequel. A number with title on
  **both** sides of it may go at any value — `Nordwind 2: Der Sturm` is also
  written `Nordwind Der Sturm`, and what surrounds the number still says which
  film it is;
- the name a sequel has of its own, which nobody says out loud: `Missing Since
  2` is the film a catalogue holds as `Missing Since 2: The Beginning`, and a
  catalogue that runs a market's title on after the film's own is the same
  thing from the other side. Only after a series **number**, and only where a
  separator introduces it — a title with no number in it is only its name, and
  what follows one with no introduction is what a library writes after a title:
  a source, a resolution, a language, an extension. A year in what is cut comes
  back with the title, so `Falkenauge 2 (1985)` and `Falkenauge 2 (1999)` stay
  two films;
- a possessive `'s` that one side has and the other does not;
- an article gone from anywhere in the name, or several of them, or moved to
  the end the way a catalogue that sorts by the first real word moves it;
- `&` written out, in any of the Latin-script languages the table knows;
- upper case, lower case, or any mixture;
- a letter from the wrong keyboard — a Cyrillic or Greek letter that is the
  same *shape* as a Latin one reads as the Latin one, so a name that looks
  identical on screen is treated as identical.

### What a name carries besides the title

**What kind of thing the file is.** A `Movie`, `Film` or `Documentary` written in
front of a title, into the middle of it or on to the end of it says the same
nothing in each position, so `Quiet Harbour Documentary` is the film
catalogued as `Quiet Harbour`. In front of the title it comes off on sight —
nothing standing before the title is the title; further in it has to have a
title in front of it to be a label at all.

**Two titles at once.** A folder called `Falcons Forever aka Nordwind Rising
(1998)`, where whoever named it could not choose between the film's names and
wrote both. Nothing was ever released under that, so it is taken apart at the
`aka` — in any of the spellings a keyboard makes it, `AKA`, `a.k.a.`, `a/k/a`,
`also known as`, and the bracket a library holds the second name at arm's length
in — and the titles it holds are asked about **left to right**, the order they
were written in, until one answers. Whichever does names the film, and the
folder is written under that one alone. Only where the marker plainly holds two
titles apart: `Nakamura Lane` keeps its name, and so does a film actually called
`Aka Ruri`.

### Asking again

A film nothing is found under is looked for again under the spellings a library
adds and a catalogue does not — a "Movie"/"Special" in front of the name, the
"Documentary" written into it, a franchise repeated on every film in it, its
numerals as figures. And under the one it *leaves out*: a library that keeps a
franchise in a folder of its own writes half the title on each, so the folder
above is read as the first half and the two together are asked about as one
title. A tail that is only a number is never asked about on its own — a
catalogue asked for `Part 2` answers with every film ever released in halves.

**Where TMDb cannot name a film, `-O tagging` asks a local copy of IMDb's own title
lists** — the romanisations its search does not find, and the films it states
no runtime for, which is what a folder with no year is settled on. The lists
are fetched into `data/imdb` in the medialib data directory the first time
(about 750 MB),
refreshed when they are a month old, and read with `duckdb`; without it the
pass runs on TMDb alone. IMDb offers them for personal, non-commercial use
only. A full ingest never asks them.

Only the first handful of TMDb's results are read in full: those already
carrying the folder's title first, then the rest by how near their names are to
it, popularity only breaking a tie.

### Choosing between candidates

Before the length is asked, three narrowings settle most cases:

- **A candidate with no IMDb id is set aside.**
- **A title as written beats one reached through a reading, and a film's own
  name beats one of the names it is also known by** — a folder called `1815`
  is not left unnamed because some other film also answers to it through a
  dropped article.
- **A re-release does not answer for the film it was timed to** — where another
  candidate was *first* released around the wanted year, the older one is set
  aside.

All three narrow and never widen: where every candidate is equally strong — or
equally useless — they all stand and the length decides.

**Then the film's own length decides.** Where that leaves several candidates or
none, the folder is tagged only if exactly one candidate's runtime fits what is
on the disk and every other is ruled out, which is also what lets a folder whose
year is off by one be named at all. A folder of named editions offers no length
— which of the cuts the catalogue's one runtime is for is exactly what is not
known — so it falls back to the year alone.

### How the name is written

Once a film is named, **TMDb's own spelling of whichever title matched is what
the folder and every file in it are written under** — including a film found
only by reading the folder above it as the first half of its title, which is
then written out in full — the one spelling of the several that is known to be
right. Whichever title matched, and not the catalogue's primary one: a French
film found under its French name stays French, because the English title it is
also catalogued under folds to something the folder never said.

That is also what settles most of the folders no id can otherwise reach:

- A file whose name says the folder's film in another hand is respelled onto the
  folder's own rather than reported as a second film.
- A `Part 1` written with the number held off becomes the `Part1` Plex stacks on.
- A `(1)`, `(copy)` or `- Copy` that a file manager left is taken off, unless
  doing so would put two files under one name, which is a real duplicate and is
  still reported.

### Folders whose names cannot agree

Where the names genuinely cannot be made to agree — a second feature in the
folder, parts that each have a title of their own — **the id still goes on**,
provided every id already written in the folder is the same id. Nothing else
moves. One id that disagrees stops it: two ids in a folder is how a sequel ends
up filed under the film before it, and that is a mistake to be shown rather than
a spelling to be tidied.

**The same film named in another language.** One kind of disagreement the names
themselves can never settle: a folder whose files are the same film named in
another language. `Die Stille Insel` and `L'Isola Quieta` share not a syllable with
each other, and TMDb lists both as titles of the film the folder matched. Where every file in a folder is accounted for
that way, the folder takes TMDb's spelling and the id, and **every file keeps
its own name** — which of a film's languages a file is named in is a thing you
chose, and a lookup is no reason to overwrite it. All that is added is the id,
so Plex knows they are one film. One file the catalogue cannot account for and
the folder is left alone: a second feature is still a second feature.

Nothing is renamed for those folders, so no other list would mention them — they
get one of their own, `ingest-movies-othertitles-<folder>.txt`, naming each file
and the catalogued title it answered to. It is written on real runs as well as
dry ones, because it records what *happened*. Such a folder **stays on the
lists** either way, marked `id applied, names still to settle`. The id is no
longer missing; the names still are, and whether they really could not be
settled is exactly the thing worth looking at — an id going on quietly is what
would keep the folder off the list it belongs on.

**A language kept as an edition** is the other half of that. A library that
cannot mux every language into one file keeps one file per language and writes
the language after the year. Once the catalogue confirms the film, that suffix
becomes an `{edition-}` tag and the title in front of it takes the folder's
spelling — Plex then collapses them into one film with a named picker, and the
language survives in the tag. A file whose title is the *only* thing
distinguishing it keeps its name, because there is no tag for the language to
survive in.

**When nothing answers to the folder's own name, its files are asked under
theirs**: a library holding a film under two languages often names the folder in
a third, and the files are then the only names a catalogue has ever heard of.
Every film in the folder must answer, and all of them to the same id — a folder
whose films answer to two ids is a folder holding two films.

### When a language model helps settle an unmatched film

Where TMDb and the local IMDb lists offered candidates but could not settle on
one, and a model is configured in the [model roster](../models.md) (the
`film-identify` task, preferring web search and reasoning), the folder's name,
file names, runtime on disk, earliest container creation year, near-miss notes
and the offered candidates are handed to the model.

The model may only choose one of the ids already offered, or none — any
invented id is ignored and noted. Controlled by the `filmIdentifyLlm`
[setting](../settings.md):

- **`on`** (default): accepts a pick outright only when the model marks it
  `high` confidence, the candidate was not released after the file was written,
  a year is known, and the disk runtime also fits the candidate's stated runtime
  (5 min / 7%). Every other offered pick is written as a pre-filled suggestion
  row in `ingest-movies-unmatched-<folder>.tsv` with its confidence and reason
  in a trailing `# model (...): ...` comment.
- **`suggest`**: never accepts outright; writes every pick as a pre-filled
  suggestion row for review.
- **`off`**: never asks a model.

An accepted pick writes the match into the name: the folder and its files take
the catalogue's own writing of the film and the year it dates it to — the title
among the candidate's that the folder's words answer to, or its lead where they
answer to none. What the folder was called before the pick no longer matters; a
release name is no title, and the id in the name is the film.

**Where nothing was offered**, because no catalogue knows the film by the
folder's name - a translated, abbreviated or garbled title - the model is asked
what the film is called instead. TMDb is asked again under the titles it gives,
by the same rules as any folder. The film is accepted only with `on`, when the
model is sure, the running time fits, and the folder's own year, if it has one,
is within a year of the film's; the folder then takes the catalogue's title.
A folder of a named cut has no running time to compare, so there TMDb must have
one film of that exact title and exactly the folder's year.
Otherwise the candidates that lookup brought up go through the pick above.

Every model decision is printed in the run's output and recorded in the reports
(`ingest-movies-renames-<folder>.txt`, `ingest-movies-unmatched-<folder>.tsv`
and `ingest-movies-nearmisses-<folder>.txt`), so a dry run (`-O tagging`) shows
what the model would do.

### The lists tagging writes

Each folder given gets these lists, in `logs/ingest-movies/` in the medialib
data directory:

| List | What is in it | Written |
|---|---|---|
| `ingest-movies-unmatched-<folder>.tsv` | films TMDb could not name — fill in their ids and feed the file back with `-i` | always |
| `ingest-movies-ambiguous-<folder>.txt` | folders holding more than one film, which no id can settle — give the files names that say which release each one is (with model suggestions appended when `ambiguousEditionsLlm` is on and a web-capable model is configured) | always |
| `ingest-movies-othertitles-<folder>.txt` | folders holding one film under several of its titles ([above](#folders-whose-names-cannot-agree)) | always |
| `ingest-movies-conflicts-<folder>.txt` | renames held back because the name was already taken — most often by the same film, tagged before | always, `-i` too |
| `ingest-movies-renames-<folder>.txt` | every rename the run would make | dry run only |
| `ingest-movies-nearmisses-<folder>.txt` | for each folder in the first two: what TMDb was asked, what it offered, and why each offer was refused | dry run only |

**A list an earlier run left is not replaced without asking**, for
`-O subtitles`, `-O names` and `-O commentary` too: see
[overwriting a report](../output.md#overwriting-a-report).

**Model suggestions for ambiguous folders and differing cuts.** When a
web-capable language model is set up (the `ambiguous-editions` task in
[language models](../models.md)), tagging asks it about each ambiguous folder's
stray video files — whether each is another edition of the same film (with a
suggested `{edition-...}` name), a sequel, another film, an extra, or `unsure`
— and the Plex comparison asks it about cuts differing by more than a minute
without distinct edition tags, using the film's title, year, TMDb/IMDb id, file
names and runtimes to suggest which known cut each runtime matches. Both of
those decisions are printed in the run's output and written into
`ingest-movies-ambiguous-<folder>.txt` as a suggestion only; files are never
renamed or moved on their word. Tagging asks the model a third question too —
which edition each named film's stray words carry — and that one is answered
by writing: the sanitized edition names go into the files' names, and an
empty answer leaves the words standing under the id tag ([above](#the-plex-names)).
Set `ambiguousEditionsLlm=off` in
[settings](../settings.md) to switch it off.

A folder is on the unmatched list or the ambiguous one, never both.

**A film kept twice is warned about.** When two separate folders carry the
same id, whether it was already on them or the run gives it to them, `-O tagging`
lists both in `ingest-movies-duplicates.txt` — one file for the whole run, since
they may be side by side, in different corners of the library, or in two of the
folders given (two disks, say). That is nearly always one film kept twice by accident, so which copy to
keep is left to you. The several files inside one folder are its versions and
are never counted.

## Planning the layout (`-O layout`)

`-O layout` without `-w` moves nothing. It writes what the layout would do to
`logs/ingest-movies/ingest-movies-layout-<folder>.txt`:

```
Your Film (1975).mkv
    -> Your Film (1975)/Your Film (1975).mkv
Your Film (1975)/Extras/
    -> Your Film (1975)/Featurettes/
release.nfo
    -> (delete)
```

Change a target, take an entry out to leave that file alone, or add one of your
own, then hand the file back:

```bash
ingest-movies -O layout ~/Films
ingest-movies -wO layout -i logs/ingest-movies/ingest-movies-layout-Films.txt ~/Films
```

- **The plan is carried out as it stands.** The rules are not applied again and no
  model is asked, so run the dry run with `-A` once and `-w -i` without it: what
  the models answered is in the plan, marked with a `#` note.
- An entry ending in `/` is a folder, with every file in it that has no entry of
  its own.
- A name already taken is never overwritten, a folder is never deleted, and a
  path that leads out of the folder is refused.
- What could not be placed is listed at the end of the file.
- The remuxing into Matroska and the joining of split films follow the moves.
  **Discs are not in a plan**: `-wO layout` without `-i` rips them.

`-wO layout` alone lays the folder out by the rules, without a plan.

## Feeding ids back (`-i`)

A line of the unmatched list, filled in:

```
Your Film (1975)	tt0000002
```

Rows pre-filled by a language model carry a third-column `# model (...): ...`
comment after the id; `-i` reads the id column and ignores the comment, so you
can keep the id as suggested, edit it, or clear it to leave the row blank. A film
the model named outright in a dry run is in the list too, so carrying it out
with `-w -i` asks no model again.

An id is read however you have it to hand (`tt0000002`, `imdb-tt0000002`, a bare
TMDb number), answers before the network is asked, and stays in the file so the
lookup you did by hand is not lost.

Feeding that list back is **`-O tagging -i <file>`**, the same tagging phase going on what you
filled in — and a **dry run** too, unless `-w` is given. It prints what your ids
would rename and writes neither `-O tagging`'s worklists nor the file you are still
filling in. Only the conflicts and duplicates lists are left, since they record
what the run found rather than asking you anything. `-wO tagging -i` carries the renames out and brings
the file up to date.

| Row in the file | What happens |
| --- | --- |
| an id you filled in | **used, not checked.** TMDb is not asked to agree with a lookup you did by hand, because it is the one that failed to name the film in the first place |
| a row left **blank** | not asked about again either, for that same reason — the run says how many there were, once, at the end, and nothing per film |
| a row that names no folder in the library | an error naming that row, and the run carries on to the next |
| a file that **cannot be read** | **stops the run**: counted as no ids at all, a path typed wrong would throw away every id in the real file and put the whole library back through the lookups that already failed on it |

## Subtitles

**`-O subtitles` does only the subtitles.** Every `<movie>.xx.srt` already beside a film
is put to the test a downloaded subtitle is kept by: its best alignment with the
film's speech has to stand out from every other. Commentary transcripts are
never tested — they are named after their track — and neither are forced
subtitles or the languages the `spokenLanguages` setting does not name.

| | Dry run (`-O subtitles`) | `-wO subtitles` |
| --- | --- | --- |
| subtitle in step | said to be kept | adverts taken out, synced |
| subtitle out of step | listed in `logs/ingest-movies/ingest-movies-subtitles-<folder>.txt` | deleted |
| subtitle missing | — | downloaded, synced and tested, exactly as a full ingest does — so one thrown out is fetched again in the same run |
| subtitle ffsubsync cannot align at all | left alone | left alone, since it may be one that cannot be fetched again |

A dry run tests each subtitle on a copy, its adverts taken out first, and says
how many advert cues the real run would remove.

With `-wO subtitles` each film's missing subtitles are downloaded before the run moves on to
the next film. Under the film, one line per subtitle says what it was aligned
to, by how much, and what became of it:

```
==> [3/120] The Movie (1999)/The Movie (1999).mkv
==>   English: in step with the film's subtitle track (shifted +1.2 s, confidence 4.81) - synced and kept
==>   German: out of step with the audio (confidence 0.42) - thrown out
==>   German: none found to download
==>   French: 2 advert cues removed
==>   French: downloaded from OpenSubtitles.org, in step with the audio (shifted -0.4 s, confidence 2.10) - synced and kept
```

**Films already done are skipped.** Testing and syncing a whole library takes
hours, so every film `-wO subtitles` gets through is recorded by its id tag in
`logs/ingest-movies/ingest-movies-subtitles-done.txt` as soon as it is
finished, and every later `-O subtitles` or `-wO subtitles` run skips the films recorded there,
saying how many it skipped. A run that is stopped halfway keeps every film it
finished. A film is known by its `{imdb-…}` or `{tmdb-…}` tag, plus its
edition and part when it has them, so moving or renaming it does not undo the
record. Each line also records the languages its run got through, and a later
run skips a film only when that list holds every language it wants, and none
under `-R subtitles`, which goes through them all again — a
language added to the `spokenLanguages` setting is fetched for a film once,
the first run after the change, and never again. These films are never recorded:

- a film with no id tag, since its name is only a guess at which film it is
- a film with a subtitle ffsubsync could not align at all
- a film the run was interrupted on
- any film of a `-wO subtitles` run made with no subtitle source's login set, since
  nothing was downloaded

To have a film done again, delete its line from the file. To redo every film,
delete the file.

## Commentary transcripts

**`-O commentary` does only the audio commentary phase.** Every commentary track that does
not already have its transcript beside the film is transcribed next to it — in
the language it is spoken in, on the GPU when whisper can use it (the largest
model the free memory fits), on every CPU thread with `base.en` otherwise — and
nothing else: no subtitle downloading, no renaming of
titles, no conversion, no remux, no tagging. The transcripts stay beside the
films rather than muxed into them, and a rerun over the same library finds every
commentary already transcribed and does nothing. A film whose name lacks the dot
before its `.mkv` is first renamed to its folder's spelling; one that cannot be
is left untranscribed and reported at the end.

A transcript already beside a film is left alone, with two exceptions:

- **Too small to be real.** A real transcript runs to the order of a kilobyte
  per minute of film, and a sidecar under half of that is the one an older run
  wrote forcing a non-English commentary through the English model. That one is
  discarded and the commentary is transcribed for real.
- **Numbered for a track that has moved.** A transcript an older run wrote
  numbered for the track it then stood under, when the film's tracks have since
  moved and that number no longer names this commentary, is renumbered to the
  track's current number rather than transcribed again — where the rest of the
  name still says which commentary it is. The srt itself is left untouched, and
  the renumbered sidecar is judged by the size rule like any other.

A transcript is synced to its own audio and thrown out when that fails or the
fit is refused as too poor. A recording with a noisy hall or music underneath is
always scored poor, so a refused transcript whose best fit is within a second of
where whisper put it is kept as it is.

A transcript is named after the whole name of the film file it belongs to —
title, year, id tag and edition — then a dot, the track's number and name,
and its language: `<film>.<track> <track name>.<language>.srt`, for example
`Rivertown (2049) [imdbid-tt0000001] - Director's Cut.2 Commentary with the
Director.en.srt`. Jellyfin shows `2 Commentary with the Director` as that
version's subtitle title, and offers the commentary's `.opus` extract, named
the same way, as an extra audio track; Plex reads no title from a sidecar's
name either way. Transcripts an older run wrote with a space instead of the
dot are still found, and the tagging renames them in place — none is
transcribed again.

### Who says each line

With the `huggingFaceToken` setting set ([requirements](../requirements.md#telling-speakers-apart)),
a commentary transcript tells its speakers apart: it is made with WhisperX,
which puts every word down to the voice heard over it. Under `-A` the
`speaker-names` task ([models](../models.md)) names the voices from how they
introduce themselves and, where the model can search, what it finds out about
the commentary; a voice it is not sure of is `Speaker 1`, `Speaker 2`, in the
order they are first heard, and so is every voice without `-A`.

Such a transcript is written twice, under the same name:

- `<film>.<track> <track name>.<language>.ass` — each speaker's name in a
  smaller, faded grey line above what they say;
- `<film>.<track> <track name>.<language>.srt` — the same cues without the
  names, for players that show no ASS.

Both are made from one transcription; the `.srt` is the `.ass` with the names
taken off. A transcript an older run wrote with `Name: ` at the start of every
cue is left as it is.

| Situation | Transcript |
| --- | --- |
| token set (the default, `commentaryDiarize=on`) | an `.ass` with the speakers' names and a plain `.srt` |
| the track is named for one person (`Commentary by film historian Jane Doe` — no "and", list, "with" or group such as the cast) | transcribed without telling speakers apart, which is quicker |
| every voice comes out as the same name (one voice heard, or each named the same person) | without speakers — the labels would say nothing |
| no token | as before, without speakers — said once a run |
| `commentaryDiarize=off` | as before, without speakers |
| diarization fails for a track (a token the model refuses, say) | that track is transcribed again without speakers, and the rest of the run makes no more attempts |
| transcribed on the CPU (no usable GPU, or the GPU run failed) | without speakers — telling them apart there takes longer than the commentary plays; said once a run |

Speakers are told apart on the GPU only; a diarizing run holds at least
about 3.5 GB of the card, so on a small card fewer may run at once.

## Commentary names

**`-O names` names numbered commentary tracks.** A rip often calls its commentaries
`Commentary 1`, `Commentary 2` — the disc said which was which only in its
menu. `-O names` looks the film up on [dvdcompare.net](https://www.dvdcompare.net),
which lists every release's commentaries by who speaks in them, and gives each
track its real name: `Commentary by director …`. Only a film whose every
commentary is still merely numbered is touched — in any of the languages the
table knows, and spelled a letter wrong or not (`Kommentar 2`,
`Audiosommentary 3`) — and
nothing else is done. It is a **dry run** unless `-w` is given.

It names a film only when it is sure:

- The **picture size says which kind of disc** the file came from — 4K,
  Blu-ray or DVD — and only that kind's releases count (a Blu-ray is also looked
  for among the Blu-ray discs of the 4K sets).
- The file has **exactly as many commentaries** as such a release lists, and
  every release that lists that many agrees on what they are.
- For **two or more**, a listing's order is its menu's and says nothing about
  the order of the disc's audio, so **the transcripts beside the film decide
  which track is which**: commentators nearly always open by saying who they
  are, and each track's opening minutes have to introduce one listed
  commentary's people and nobody else's, in one way of pairing them only. One
  commentary whose people never introduce themselves may take the track that
  is left over. Run `-O commentary` first, so the transcripts are there.

The disc's own subtitles for a commentary (`English (Commentary #2)`), the
transcripts the ingest appended to the film, and the transcripts and extracts
beside it (`… 2 Commentary 1.en.srt`) are renamed along with the track. Every
folder given leaves `logs/ingest-movies/ingest-movies-commentarynames-<folder>.txt`: what was
named — or would be — and every film left alone, with the reason. The pages
asked for are kept in `data/dvdcompare` in the medialib data directory. The site is asked about
five seconds apart, give or take two, and after it fails to answer once it isn't
asked again that run. With `-w`, each film is renamed while the next one is
being looked up, so the lookup never waits on a rename.

**When the rules alone cannot decide**, and a language model is configured for
the `commentary-names` task (`commentaryNamesLlm=on`, the default; see
[models](../models.md) and [settings](../settings.md)), the model is asked as a
guarded fallback in three places:

- **Two or more fitting disc pages** on dvdcompare.net: the model is shown the
  candidate pages alongside the film's title, year, TMDb/IMDb id and
  alternative titles, and may only pick one of the offered pages or say
  `"unsure"`.
- **Unproved track order or disagreeing listings**: when every numbered
  commentary track has a transcript, the model is shown the first ten minutes
  of each transcript and the candidate listings, and may only pick one of the
  offered listings and a permutation of its tracks — never invent names — or
  say `"unsure"`.
- **Speaker introductions in the first 5 minutes** for tracks named only
  `Commentary` or `Commentary N`: when dvdcompare.net cannot settle the film
  (no matching disc page, wrong count, mixed named and generic tracks, or
  subtitle-only commentary tracks), the first 5 minutes of the commentary are
  taken directly from an existing sidecar or embedded text subtitle when one is
  present, or otherwise transcribed from the audio track (reusing the
  commentary whisper probe). Equivalent audio, embedded subtitle and sidecar
  subtitle surfaces for the same commentary — including multiple language
  translations of the same track — are grouped together, analysed **once**, and
  renamed together when the speakers clearly introduce themselves.

Every model decision is printed in the run's output and written into
`ingest-movies-commentarynames-<folder>.txt`, and model usage is recorded and
summarised at the end of the run. On `"unsure"` or an invalid answer, the
tracks stay numbered with the original reason. Set `commentaryNamesLlm=off` to
keep commentary naming purely rule-based.

The full ingest does this too, and writes: after the transcription, which the
transcripts come from, and after the tagging, so each film is looked up by the
title TMDb gave its folder, and the same list is written.

## Chapters

**`-O chapters` does only the chapters.** Every tagged film under the given folders that
has no chapters, or only numbered ones (`Chapter 01`, `Kapitel 3`, a bare
number or time), is looked up in the read-only
[ChapterDB archive](https://chapterdb.plex.tv/): chapter times read off DVDs and
Blu-rays, mostly with the names from the disc's menu. The full ingest does the
same lookup near its end, after the tagging, since a film is looked up by the
title its folder now carries — an untagged folder is never looked up.

The archive is searched through its own list of every set it holds, a file of
about 5 MB. It is downloaded once, kept as `chapterdb-index` in medialib's cache
folder (`~/.cache/medialib`), and fetched again only when the archive publishes
another. When the list or the archive can't be read, the run says that the
archive did not answer and looks up no more films in that folder; it never counts
them as missing from the archive.

**A set must be the disc the film was ripped from.** It has to run as long as
the film to within **two seconds**, which rules out every other cut and every
PAL transfer. It also has to have at least three chapters, start at the start,
be in order, and reach past the middle of the film. Of the sets that fit:

| The film has | What it gets |
| --- | --- |
| no chapters | the best named set, or a numbered one when that is all there is |
| numbered chapters | **replaced** only by a named set with the same number of chapters, each starting within a second of the film's own: the same marks, now with names. Numbered chapters at other times — a different authoring, or marks a muxer put every five minutes — are kept, since there is no point dropping marks the film already has |
| named chapters | not looked up at all, unless `-R chapters` is given: then another named set that fits takes their place |
| several cuts in one file (ordered Matroska editions) | not looked up either: each cut has chapters of its own, and one list would replace them all. The run says so, and the closing count names such films |

Among sets that fit, English names win deterministically, then the set more
people confirmed. When fitting named sets compete across languages or when
the deterministic winner does not match your library's primary language (the
first language in `spokenLanguages`), the run is given `-A` and a language
model is set up (`chapterDbLlm` is `on` by default, using the `chapterdb-choose` task in
[docs/models.md](../models.md)), the model is sent the film title, the
fitting candidate sets and their chapter names and may either choose one of
the offered sets or translate its chapter names into your primary language.
Timestamps and chapter counts are never altered; on any invalid answer,
`unsure`, model error, or when no model is available, the deterministic
choice stands. When the deterministic winner already clearly matches your
primary language, no model is called.

`-P "<text>"` reaches this choice too: which set a film gets, and how its titles
are translated, such as "keep the names of songs in the original language". It
does not make a model look at a film it would not be asked about.

**Looked up again with `-R chapters`.** Films that have named chapters are then
looked up like the others, and the extras that have chapters are given new ones
under `-A`. A film no set fits, and an extra the model finds none for, keeps what
it has. The chapters replaced are kept as text under
`logs/ingest-movies/replaced/`
([more on `-R`](generate-chapters.md#making-them-again--r)). With `-O`,
`chapters` or `extras-chapters` has to be among the phases.

**Written in place, never remuxed.** `mkvpropedit --chapters` replaces every
chapter the film had, so it never ends up carrying two sets. It writes as it
goes: there is no dry run, and no `-w`. Each film's set is written while the
next film is looked up, so the lookup never waits on a write. The archive is
asked about three seconds apart, give or take one. The archive takes no new
sets, so a recent film will not be in it; if it stops answering, the rest of
the run does without it. Needs `curl`.

## Plex comparison

**Is the film already in the library, and which copy is better?** The full
ingest asks this last, once each film is the file it will stay; `-O plex` asks it
alone, of every film under the folders given. The server is the one
`mediaServer` names — Plex at `plexUrl`, or Jellyfin at `jellyfinUrl`, each
else the one on this machine; the library is read once per run. A film is found by
its id tag — Plex keeps the IMDb and TMDb ids of every film it matched — or, for
one the tagging could not name, by its title and year. A copy in the film's own
folder is the film itself, or a version kept beside it on purpose, and does not
count.

**What the library's copy has and the film lacks is carried over** by the full
ingest, into its one remux, before the film is written: the names of
commentaries the film only numbers (as many, in the same languages), the
chapters — named ones where it has numbered ones or none, numbered ones where
it has none — moved to its timing, and the
audio it lacks — a soundtrack in a language it keeps, the commentaries with
their transcripts, an isolated score or an audio description — at the
measured offset. A lossless track goes to the target codec, put to the film's
speed where the two differ. A lossy commentary at another speed is encoded to
opus for that; any other lossy track at another speed is left. The picture
and the subtitles are never carried. `-o plex` carries nothing.

**A better soundtrack in a language the film has is taken too**, under the name
it has in the library: beside the film's own, or in place of it. The two are
weighed as they will be in the improved copy, and only against their own kind:

- **AC-3 and E-AC-3 from 5.1 up**, by the order the improved copy itself picks
  the best of them.
- **Everything else**: more channels, then a lossless source over a lossy one.
  Converted, a lossless track loses its Atmos or DTS:X objects, so an E-AC-3
  track that has them is worth adding beside it.

One of a kind the film lacks is added, and so is surround sound beside mono or
stereo, which may be the original mix. One that is not even as loud at the same
moments as the film's own is another recording, and added too. An added track
comes below the film's own and is never the default one.

In place of the film's own goes only a better one whose sound matches it at
three of the five points or more. It takes over the position and the default and
original flags. The run names both tracks, the replaced one stays in the
`- old` original, and `-O backups` names it again before that is dropped.

An added track is put in step by the soundtracks of its own language, where
those can be measured. One that they show to be cut differently from the film
stays where it is. The `carryBetterAudio` setting `add` adds the ones that
would go in place of the film's own as well, as `-k tracks` does, and `off`
adds none.

A film not in the library says so. One that is gets the library's file printed,
so you do not have to search for it, and a verdict. The closing count lists
every such film again with its library copy beside it, MIXED first.

| Verdict | When |
| --- | --- |
| the new file is better | it wins on something and loses on nothing |
| the existing file is better | the other way round |
| equivalent | neither wins on anything |
| **MIXED** | each has something the other lacks — these want you, and the run lists them first at its end, with what could not be carried over and why |
| **different version** | both files name an edition and the names differ, only one does and the soundtracks do not show one cut, the soundtracks show that the two are cut differently inside, or, where they do not say, the lengths differ by a minute or more (a 4% difference is called out as a PAL speed-up) |

What is weighed: the resolution (2160p, 1080p, 720p, SD — by width as much as
height, so a scope film's 1920×800 is 1080p), the HDR (Dolby Vision over HDR10+
over HDR10 over SDR), the soundtrack of each language (channels, then object
audio, then lossless), a language only one of them has, the number of
commentaries (interviews and other talked tracks among them), the other bonus
audio by kind (isolated score, music and effects, audio description) and the chapters (named over numbered over
none). **Subtitles are not weighed.** Whatever either file wins is listed
under the verdict. A file that holds several cuts (ordered Matroska editions) is
compared by its default one, the cut a player starts with: its length and its
chapters. The one holding more cuts wins on that, so it is never called
replaceable. Chapters are never carried into such a file.

**A few seconds apart is mostly the same cut.** A length difference under a
minute is most often a studio logo more or less in front of the film. The offset the
library file's tracks then need is measured on one soundtrack both share, at
five points of the film: the loudness of the two is matched first, which
survives a different mix or codec, and then the waveform places it to the
millisecond. Offsets that lie on one straight line, to within 40 ms, are one
cut — a logo more or less in front, or another speed (24 against 23.976
frames a second, or PAL) — whatever the lengths. Ones that stray from it by up
to 250 ms are one cut as well, from two masters a few frames apart here and
there: the verdict treats them as one, but no single offset puts their audio in
sync, so none is carried on it. Ones that stray further mean the
cuts differ inside the film: the two are different versions, however close
their lengths, and neither can go for the other. The offset is measured whenever
the existing file has something worth carrying over, or the lengths differ by
half a second or more. Needs `curl`, `mkvmerge`, `mediainfo`, `ffprobe`,
`ffmpeg`, and numpy for the offset.

**A missing edition tag is not another edition.** Where only one of the two files
names an edition and the soundtracks show one cut, they are compared as copies of
one film, and the run says which edition was named. An edition that differs in the
picture alone, such as a colorized one, sounds the same: tag both files to keep
them apart.

**Chapters fall back on the subtitles.** Where the soundtracks cannot be put
in sync — one of them has none, no stretch of them matched, or the offset wanders —
the chapters are timed by a subtitle both copies have in one language instead: the
full one beside each file, else one inside it, English first. At each of the five
points the cue starts of the two are matched, and the offsets most cues agree
on must lie on one line to within 300 ms: loose for audio, close enough for a
chapter. The audio is never carried on that timing.

`-O plex` changes nothing, on disk or on the server.

### From another cut of the film

With the `carryAcrossCuts` setting at `cutOnly` or `padding`, a full ingest takes from a
library copy that is another cut, such as the extended one of a film that comes in
as its theatrical cut:

- **Chapters**, under the same rules as above, each moved to where its scene is. One
  that starts in a scene the film has not starts where the film goes on.
- **Tracks the film lacks**: a soundtrack in a language it keeps, commentaries with
  their transcripts, isolated scores and audio descriptions. The scenes the film has
  not are cut out of them. The name says where a track is from, as in
  `Commentary with the director (Extended Cut)`, and it is never the default one.

With `cutOnly`, only a track with a sound for every scene of the film is taken.
Where the film has a scene of its own, as a longer cut has beside a shorter one, the
library's tracks stay where they are and the run says how much they lack.

With `padding`, those tracks are taken too. In a scene they have no sound for, the
film's default soundtrack is heard:

- A dub changes language there, which is why a carried track is never the default one.
- The name says so, as in `German (Theatrical Cut, padded)`, and so does a
  `MEDIALIB_PADDED` tag on the track, with the places and the language.
- The library's cut must have at least 70% of the film.
- A complete track replaces a padded one when the film is ingested again and the
  library has one. A padded track is never taken to another cut.

AC-3, E-AC-3, AAC, MP3 and Opus are cut
without encoding them again; a lossless track goes to the target codec, and other
formats become Opus. So does a padded track whose filling has more channels, such as
a stereo AC-3 commentary in a film with 5.1 sound. With `-k audio` lossless tracks
and those that need padding stay behind.

Both files are read and compared frame by frame first, as for
[`-O multicut`](#several-cuts-of-one-film), which takes minutes a film. It is only
done where the library's cut has something the film might take. `-O plex` says what
would be taken. Better soundtracks and commentary names are not taken from another
cut.

## Several cuts of one film

**`-O multicut` says how the cuts of a film differ, to the frame**: which stretches
they share, which scenes only one of them has, and whether one Matroska file could
play both. Without `-w` it reads the files and changes nothing.

It looks at every film there are several files of: in one folder, named as one film
in several editions, or one here and one in the media server's library. The copies
`-r` converted, multi-cut files and the parts of a split film are left out. The longest cut is held
against each of the others.

```
longer:  Your Film (2020) {imdb-tt0000000} {edition-Extended}.mkv (Extended)
shorter: Your Film (2020) {imdb-tt0000000}.mkv (no edition name)
shared: 1:52:10.250 in 3 stretches, by sound and picture
only in the longer cut: 2 scenes, 0:08:41.312
  0:31:07.115 - 0:35:20.700  (6080 frames)
  1:20:44.090 - 1:25:11.817  (6419 frames)
could be one file: the shorter cut is the longer one with scenes left out, so no picture has to be added
```

- **How it measures.** The sound shows where the two run together, then every frame
  of both is compared as a small grey copy. Other black bars, grading, grain or
  resolution do not matter, and neither does another language. A flash or a fade that
  one master washes out, as an SDR and an HDR one differ, is no scene of its own. A wide
  picture and a full one are compared by the part both show. Two cuts ripped from one disc are
  also checked against the disc's own lists of clips.
- **What it cannot map.** Two cuts at different speeds, such as a PAL disc beside a
  film-speed one, and two that share less than 70% of the shorter one. The report
  says which it was.
- **What it costs.** Both files are read and decoded whole, which takes minutes a
  film.

**With `-A` the cuts are looked up as well.** A cut whose file has no edition name is
named by dvdcompare.net where it lists one of that length, or else by a web-capable
language model (the `ambiguous-editions` task in [language models](../models.md)). The
model also looks for the published length of the differences, and the report compares it:

    measured: 3 scenes, 11 min 48 s; documented: 3 scenes, about 12 min 00 s; agrees

Where the two clearly contradict each other, a full ingest writes no
[multi-cut file](#one-file-that-plays-every-cut--wo-multicut) of that film; `-wO multicut`
still does. What is published never changes where a scene starts or ends, and no file is
renamed. `multiCutLlm=off` in [settings](../settings.md) looks nothing up.

A full ingest does this last of all where the `multiCut` setting says `report`,
`insert` or `all`. It is `off` by default.

### One file that plays every cut (`-wO multicut`)

**`-wO multicut` writes one more file, which a player offers as separate cuts.** The
`multiCut` setting has a full ingest do it too: with `insert` for the films whose
shorter cuts are the longest one with scenes left out, with `all` also for those whose
shorter cuts have scenes of their own.

    Your Film (2020) {imdb-tt0000000} {edition-Multi-Cut}.mkv

> **Try one film first.** mpv plays such a file as separate cuts, chosen with
> `--edition` or the `E` key. Plex shows one film, as long as the longest cut and the
> scenes added behind it. Other players and TVs differ.

- **Your files stay.** The cuts' own files are only read: they are not changed, renamed
  or deleted, and nothing counts them as replaced.
- **The picture** is the longest cut's, copied as it is and never encoded, so the
  shorter cuts play in that file's resolution and quality.
- **Scenes only a shorter cut has** are stored after the end of the longest one, where
  only that cut plays them. They are copied where codec, size, bit depth and dynamic
  range are the film's. Otherwise those scenes alone are encoded in its format: scaled
  and padded to its frame, and brought to its dynamic range. The report names each
  scene, and why it was encoded. A scene whose picture carries no color tags is read
  as bt709, the standing of SDR pictures, and the report says so.
- **Sound and subtitles** are the longest cut's, and go on through the added scenes in
  that cut's own sound and, for text subtitles, its lines. A soundtrack that would have
  to be encoded whole for that ends with the longest cut; where it is the default one,
  no file is written. Soundtracks only another cut has,
  such as a commentary or a dub, are added,
  [filled with the film's own sound](#plex-comparison) in the scenes they lack and named
  for their cut: `Commentary: Director (Theatrical Cut, padded)`. Subtitles only another
  cut has are not added.
- **Sound at the joins.** Where a cut's own sound differs beside a scene left out, such
  as music that runs on over it, that cut's soundtrack is added as well, for you to
  choose while watching that cut.
- **Chapters** are the longest cut's, or another cut's where only that has named ones.
  Each cut lists those it plays.
- **It is checked before it gets its name:** every frame of every cut against the cut's
  own file, the length, the tracks, and the sound after every join. A file that fails is
  not kept, and the report says why. A scene that had to be encoded anew is compared
  with its source converted the same way, as another dynamic range has other
  brightnesses.
- **A tenth of a second may be missing in mpv** where a scene left out begins on a
  keyframe of an open-GOP encode, as most HEVC films are: mpv then skips up to three
  frames before it. The file has them.
- **Running it again** does nothing while the cuts are unchanged. If one was changed,
  the file is written anew. A file of that name this command did not make is left alone,
  and nothing is written.
- **An interlaced or VC-1 cut** is joined by its converted copy, where
  [`-r`](#remux-conversion--r) made one that is finished.
- **Not written:** an interlaced or VC-1 longest cut without such a copy; and, where the shorter cut has
  scenes of its own, a longest cut in Dolby Vision or in a codec other than H.264, HEVC
  and AV1, unless the other is the same, and an interlaced shorter one.
- **Room:** it is as large as the longest cut, and needs that much free space beside it.
  With scenes added it needs about three times as much while it is made.

## Chaptering the extras (`-A`)

**`-A` adds the extras to a full ingest.** Every bonus video — anything under
a Plex bonus folder (`Featurettes`, `Deleted Scenes`, `Interviews`, …),
never a film's main movie — that has no chapters is given some, worked out by
the language model the `llm` [settings](../settings.md) name, the way
[`generate-chapters`](generate-chapters.md) does it. An extra that has chapters
keeps them unless `-R chapters` is given, and one too short to divide is left alone. This is separate from
the [ChapterDB lookup](#chapters), which is only for films.

What is said is read from the extra's dialogue subtitle, or else transcribed
with whisper, chosen the way [`convert-video -A`](convert-video.md#chapters--a)
chooses.

The chapters are written in place with `mkvpropedit`, so the extra is not
remuxed. That cannot add a subtitle track, so a transcript whisper made is used
for the chapters and then discarded.

**It runs in the background, beside the rest of the run.** Extras are done one
at a time. An extra with a dialogue subtitle is chaptered from the start,
beside the transcode and the commentary transcription. An extra that has to be
transcribed waits until the commentary transcription is finished, and is then
transcribed while the remux goes on. All of it is finished before the tagging
renames anything.

**The model and whisper take turns on the GPU.** A model served from this
machine is unloaded while whisper transcribes, and loaded again for the next
request. A model another medialib command is using stays: the run waits for
that command to end, and says so. When the run ends, however it ends, a model
it loaded is unloaded
([Sharing a server](../models.md#sharing-a-server-with-an-agent-session)). On
a card with room for both, set the `llmVramGB` [setting](../settings.md) to
what the model needs, and they run side by side. A server the run
starts itself (`llmServe`, see
[Language models](../models.md#several-servers-one-card)) is started
only with that room; without it, the next server listed is asked. A hosted
model, or a machine with no NVIDIA card, never waits. The progress row shows
it as `chapters`. The model is asked for up front, so a run whose model is not
set up is refused before any ingesting. Needs the settings `llm*` and,
for a transcribed extra, the same whisper set-up as the commentaries.

## Your own instructions (`-P`)

`-P "<text>"`, with `-A`, gives your own instructions for these steps
([what `-P` does and does not do](../models.md#your-own-instructions--p)). With
`-O`, at least one of their phases has to be named:

| `-O` phase | What the text steers |
| --- | --- |
| `extras-chapters` | the [extras' chapters](#chaptering-the-extras--a), as [`generate-chapters -P`](generate-chapters.md#your-own-instructions) does |
| `chapters` | the [choice among ChapterDB's chapter sets](#chapters) |
| `layout` | the names of [extras whose names say nothing](#extras-whose-names-say-nothing) |
| `commentary` | the speakers' names in the [commentaries' transcripts](#commentary-transcripts) |
| `names` | what a [numbered commentary](#commentary-names) is called, where a model tells it from how its speakers introduce themselves |

No other step `-A` helps with is given the text. Matching commentaries to a disc's
listing and choosing the listing are such steps: the names there are the listing's.

## Remux conversion (`-r`)

**A full ingest with `-r` converts the remuxes as its last step.** A film counts
as a remux when any of these holds:

| Test | Read from |
| --- | --- |
| its name, or a folder above it, contains `remux` | the name it arrived under, before the cleaning removes the word |
| 2160p HEVC with dual-layer Dolby Vision profile 7, at a generous bitrate (twice what [`convert-video -t`](convert-video.md#only-what-has-room-to-save--t) counts as adequate) | the original kept as `(old)`, because the remux has turned profile 7 into 8.1 by then |
| any other 2160p HEVC — HDR10 alone, or profile 8.1 with no `(old)` copy left — at a very generous bitrate (four times adequate: about 45 Mbit/s for 16:9, above what web releases spend) | the same |
| SDR 1080p H.264 at a very generous bitrate (four times adequate: about 20 Mbit/s for 16:9) | the same |

The remuxes of a folder go to **one** `convert-video -k` run, with convert-video's
default video settings. Each finished video is combined with the audio,
subtitles, attachments, chapters and tags of the ingested film, unchanged, and the
result is written beside the film:

    Film (2020) {imdb-tt0000000}.mkv
    Film (2020) {imdb-tt0000000} {edition-AV1}.mkv     <- the converted copy

The copy is named as an [edition](#the-plex-names), written the way the server
writes editions, so it shows the two files as one film with a version picker.
A film that already has an edition gets `AV1` added to it
(`{edition-Director's Cut AV1}`), and a split film's part token stays
last, so the converted parts stack.

The film itself is not changed. Later phases and later runs skip the copy in the
same way they skip the `(old)` original: it is not tagged, transcribed, remuxed or
fetched subtitles for, and a later `-O tagging` rename does not rename it. Converting the
same remux again is left to convert-video: a copy as long as its film is skipped,
and an unfinished one is redone.

## Dropping the `(old)` backups

**`-O backups` drops the `(old)` originals the improved copies were kept beside, and
nothing else.** It is the end of the remux's work: a film whose original still
stands beside it as `<name> - old.mkv` is asked about its copy, and the backup
goes where the copy is the whole of the original.

The copy is asked three things:

| Check | Standard |
| --- | --- |
| the same length as the original | the library's own length measure — the one the ingest applied when it accepted the copy |
| a video stream | the copy is the film, not a soundtrack that lost its picture |
| at least the tracks the rules keep | the rules' own answer for the original's tracks — the same decision the copy was made by. A copy the rules would not have made is not the one that stands in for the original |

Where either file holds several cuts (ordered Matroska editions), its length does not
say whether the other is all there, so the original is kept.

**A dry run unless `-w` is given.** It says which original would be dropped and
which would stay, with the reason, and changes nothing on disk. The ones kept
are listed per folder, one per line under a heading that says why:

    logs/ingest-movies/ingest-movies-backups-<folder>.txt

With `-w` the copy that passes is tagged first — `MEDIALIB_INGESTED`, written
with mkvpropedit the way the tagging writes and the file's time put back — and
only then is its original dropped. A copy the tag cannot be written on keeps
its original: the tag is what would stand in for the backup, and the backup is
not dropped in favour of nothing.

The tag is what tells a later run the film is done: the "already remuxed" check
accepts either the `(old)` backup or the tag in its place, so a film whose
backup has been dropped is not remuxed a second time.

## Keeping everything (`-k`)

**A full ingest with `-k` takes nothing away.** The `-k` is given in parts -
`audio`, `tracks` and `dv`, comma-separated - and a bare `-k` keeps all three.
`audio` encodes nothing of what it carries: lossless audio stays lossless
rather than going to the target codec, and a track of the library's copy that
would need
encoding (put to another speed) is not carried. `tracks` drops nothing: no
audio or subtitle track is dropped - not another language, not an image
subtitle, not an audio description, not the lesser of two surround tiers - and
what is carried over from the Plex library's copy is its soundtracks in every
language, lossless as they are. `dv` keeps the enhancement layer of a
dual-layer Dolby Vision profile 7. A part settles only its own measure, so
`-k audio` still drops the excessive languages, and `-k tracks` still converts
the lossless audio to the target codec. Everything that only adds or corrects still
happens with every part: the cleaning, renaming and IMDb tagging, the track
names and flags, the subtitles downloaded and the commentary transcripts muxed
in, the chapters, a false Dolby Vision claim or an overstated level corrected.

The word after `-k` is claimed by `-k` when it is a part: a folder literally
named `audio` is written `./audio`. `-k` is refused with `-r`, which encodes.

## Leaving phases out (`-o`)

**A full ingest with `-o` does everything except the phase it names.** The
phases are `junk` (the release junk is left where it is), `subtitles` (nothing
is fetched and the missing subtitles are not downloaded), `ocr` (the picture
subtitles are not read into text), `roles` (the subtitles are not measured for
being forced or SDH, and their flags stay as the file has them), `commentary`
(commentaries are not listened for, transcribed or named), `chapters` (the
chapter archive is not asked), `plex` (the films are not compared with the Plex
library and nothing is carried over from its copy) and `tagging` (the films are
not tagged with their IMDb ids). A bare `-o` leaves them all out. A phase
left out is named only under `-v` (see [phases](../output.md#phases)).

The phases are comma-separated, in any order, and a phase the run will not omit
is refused with the page, like a bad option. A folder literally named after one
of them — `plex` is the likeliest — is written `./plex`: the word after `-o`
goes to `-o` when it is a phase. Omitting `tagging` is the one with a
downstream effect: the later phases then see untagged folders.

## Single-task sweeps, chained (`-O`)

**`-O <phases>` runs single-task sweeps by name**, in the order typed, as if each
had been typed as its own command on the same folders. The phases are
`layout`, `roles`, `ocr`, `tagging`, `subtitles`, `commentary`, `names`,
`chapters`, `extras-chapters`, `plex`, `multicut` and `backups`, comma-separated like `-o` and
`-k`; the [sweeps table](#single-task-sweeps) says what each does:

```bash
ingest-movies -O tagging ~/Films
ingest-movies -wO tagging,subtitles ~/Films       # tag, then the subtitles
ingest-movies -O commentary,names,chapters ~/Films
ingest-movies -wO layout,ocr,roles ~/Films
ingest-movies -A -O extras-chapters -P "a chapter per scene" ~/Films
```

Nothing is reordered or checked for sense, so the order is the one the
[sweeps table](#single-task-sweeps) gives. A phase that fails stops the chain.
`-i <file>` is a list a dry run left: the id list for `tagging`, or the plan for
`layout`.
`-O` is refused with `-r`, `-k` and `-o`, which belong to a full ingest. `-O extras-chapters` needs `-A`.

## Several folders

**Several folders may be given**, and each is worked through in full before the
next is started, in the order they were typed. Each leaves lists of its own,
named after it — `ingest-movies-unmatched-Films.tsv`,
`ingest-movies-ambiguous-Films.txt` — so two libraries' worklists never land in
one file. An `-i` list you named yourself is the exception: it is read for every
folder and, under `-wO tagging -i`, written back once, holding them all. Two folders of the
same name are refused before anything is touched, since their lists would be
written to one path.

---

**Options:** `ingest-movies -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[which ffmpeg](../requirements.md#which-ffmpeg-a-run-uses) ·
[what leaves the machine](../file-safety.md#what-leaves-the-machine) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
