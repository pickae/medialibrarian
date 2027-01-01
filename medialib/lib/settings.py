"""The settings a user gives these commands: what each is called, what it is
for, which commands read it, and where a run finds it.

Every setting is an environment variable, and every command finds it in the
same two places: the environment the command was started in, and a settings
file - ``~/.config/medialib/settings``, or ``$XDG_CONFIG_HOME/medialib/settings``
where that is set. The environment wins, so a value given for one run
overrides the file without editing it. Beneath both sits
``medialib/config/settings.defaults``, shipped with the package, which holds
every default that is a value; code asks :func:`value` and carries none.

The file is one ``name=value`` per line, the way a shell writes an
assignment, so a line copied out of a shell profile works as it is: an
``export`` in front is allowed, a value may be quoted, and a line starting
with ``#`` is a comment. It is read when a command starts, into that
command's environment, which is how a tool or a helper the command starts
gets the value too.

Three things are refused rather than guessed at. A file that holds a secret -
a password, a key, a token - and that another account on the machine can
read stops the run until it is made private, because a settings file is
exactly where those end up. A line that is not an assignment stops the run
too, naming the line. A name nothing here reads is only warned about, with
the setting it most looks like, because a typo is the likeliest reason for it
and a run that refused over it would be refusing over nothing.

:data:`SETTINGS` is the one list of the names. Nothing reads a setting the
list does not hold - the tests read every module and fail on one - and
`docs/settings.md` is written from it, so the page cannot fall behind either.
Variables the commands set for one another, in upper case, are not settings
and are not listed: nobody is meant to set them.
"""

from __future__ import annotations

import difflib
import functools
import math
import os
import shlex
import stat
import sys
from typing import NamedTuple

from medialib.lib.enums import shell_lower

__all__ = ["Setting", "SETTINGS", "INTERNAL", "SettingsError", "config_home",
           "cache_home", "settings_file", "shipped", "value", "load",
           "read_file", "shell_value", "page", "OFF_VALUES", "switched_on",
           "number"]

# Where a run is told to look instead, for the suite - which must never read
# the settings of the machine it runs on - and for anyone keeping two.
FILE_VARIABLE = "CLI_SETTINGS_FILE"


class Setting(NamedTuple):
    """One setting: its name, what it does, the commands that read it, its
    default as a user would describe it, whether it is a secret, and whether
    it is a tuning knob or test hook rather than something a user sets."""

    name: str
    about: str
    commands: tuple
    default: str = "unset"
    secret: bool = False
    tuning: bool = False


class SettingsError(Exception):
    """The settings file cannot be used as it stands."""


_NARRATION = ("read-library",)
_COMICS = ("content-census", "convert-comics")
# Every command that may pick an ffmpeg build.
_FFMPEG = ("concat-audio", "content-census", "convert-and-concat", "convert-audio",
           "convert-video", "ingest-movies", "ingest-music", "ingest-series",
           "read-library", "transcribe-audio", "ytdlp")
# Every command that keeps scratch in RAM.
_SCRATCH = ("concat-audio", "content-census", "content-census-bi", "convert-and-concat",
            "convert-audio", "convert-comics", "convert-images", "convert-video",
            "find-covers", "generate-chapters", "ingest-books", "ingest-movies", "ingest-music",
            "ingest-papers", "ingest-series", "ocr-documents", "read-library",
            "transcribe-audio", "ytdlp")

# Every command that transcribes speech with whisper, itself or through a
# transcribe-audio it starts.
_WHISPER = ("convert-and-concat", "convert-audio", "convert-video",
            "generate-chapters", "ingest-movies", "ingest-series",
            "transcribe-audio", "ytdlp")
# Every command that runs convert-audio, itself or as a step of its own.
_CONVERT_AUDIO = ("convert-and-concat", "convert-audio", "ingest-music",
                  "read-library", "ytdlp")

# Every command that asks a language model.
_AI_CHAPTERS = ("concat-audio", "content-census", "convert-and-concat",
                "convert-audio", "convert-comics", "convert-video",
                "find-covers", "find-fragment-candidates", "find-gaps",
                "generate-chapters", "ingest-books", "ingest-movies",
                "ingest-music", "ingest-papers", "ingest-series",
                "ocr-documents", "read-library", "videoserver-sync",
                "ytdlp")

# Every command in the repository (info logs and error logs).
_ALL_COMMANDS = (
    "clean-folder-structure", "clean-folder-structure-adb", "concat-audio",
    "content-census", "content-census-bi", "convert-and-concat",
    "convert-audio", "convert-comics", "convert-images", "convert-video",
    "cue-to-chapters", "find-covers", "find-fragment-candidates", "find-gaps",
    "generate-chapters", "ingest-books", "ingest-movies", "ingest-music",
    "ingest-papers", "ingest-series", "ocr-documents", "read-library",
    "transcribe-audio", "videoserver-sync", "ytdlp",
)

SETTINGS: tuple[Setting, ...] = (
    # --- logins and keys
    Setting("tmdbApiKey", "TheMovieDB API key, for naming films - and tagging their "
            "folders with an id, or matching them to Letterboxd's; without it the "
            "lookup is skipped",
            ("ingest-movies", "ingest-series", "videoserver-sync"), secret=True),
    Setting("tvdbApiKey", "TheTVDB project API key (v4), for naming a show "
            "TMDb cannot name, or can only name in an order the episodes on "
            "disk do not fit; without it ingest-series asks TMDb alone",
            ("ingest-series",), secret=True),
    Setting("tvdbPin", "The subscriber PIN a user-supported TheTVDB key "
            "is exchanged with; most keys need none",
            ("ingest-series",), secret=True),
    Setting("plexUrl", "The Plex server, e.g. `http://192.168.1.10:32400`",
            ("ingest-movies", "ingest-series", "videoserver-sync"),
            "unset - ingest-movies then asks `http://localhost:32400`"),
    Setting("plexToken", "That server's X-Plex-Token",
            ("ingest-movies", "ingest-series", "videoserver-sync"), secret=True),
    Setting("mediaServer", "The media server the library is kept for: `plex` "
            "or `jellyfin`. ingest-movies' library comparison talks to it, and "
            "the names are written for it unless `mediaServerNaming` says "
            "otherwise. videoserver-sync does not read it: its --from and --to "
            "name the servers",
            ("ingest-movies", "ingest-series"), "plex"),
    Setting("jellyfinUrl", "The Jellyfin server, e.g. `http://192.168.1.10:8096`",
            ("ingest-movies", "ingest-series", "videoserver-sync"), "`http://localhost:8096`"),
    Setting("jellyfinApiKey", "An API key that Jellyfin server made "
            "(Dashboard > API Keys)",
            ("ingest-movies", "ingest-series", "videoserver-sync"), secret=True),
    Setting("jellyfinUser", "The Jellyfin user whose plays and ratings are read "
            "and written, by name", ("ingest-movies", "ingest-series", "videoserver-sync"),
            "unset - the server's one user, where it has only one"),
    Setting("traktClientId", "The client id of an application at Trakt, made at "
            "<https://app.trakt.tv/settings/apps/api/new>. The account itself is "
            "signed in by a code, and its login kept in `trakt-login.json` beside "
            "the settings file", ("videoserver-sync",)),
    Setting("openSubtitlesUser", "OpenSubtitles.org login; with "
            "`openSubtitlesPassword`, subtitles are looked for there first",
            ("ingest-movies", "ingest-series"), secret=True),
    Setting("openSubtitlesPassword", "OpenSubtitles.org password",
            ("ingest-movies", "ingest-series"), secret=True),
    Setting("openSubtitlesComUser", "OpenSubtitles.com login - a separate service, "
            "asked second", ("ingest-movies", "ingest-series"), secret=True),
    Setting("openSubtitlesComPassword", "OpenSubtitles.com password",
            ("ingest-movies", "ingest-series"), secret=True),
    Setting("subDlApiKey", "API key of a free SubDL account, asked third for subtitles",
            ("ingest-movies", "ingest-series"), secret=True),
    Setting("spokenLanguages", "The languages you speak: ingest-movies fetches "
            "and tests subtitles in them, and ytdlp -A takes a YouTube "
            "episode's transcript in its own language when it is one of them, "
            "in English when it is not. A comma list of ISO 639-1 codes, in the "
            "order to fetch them; track names are also read in the names these "
            "languages give each other", ("ingest-movies", "ingest-series", "ytdlp")),
    Setting("latexEngines", "The TeX programs a recreated document is typeset "
            "with: a comma list of `lualatex`, `xelatex`, `tectonic` and "
            "`pdflatex`, tried in the order named until one has all it takes",
            ("ocr-documents",), "all of them, in this order"),
    Setting("latexOverride", "The TeX engine binary a recreated-document run "
            "uses, by its path; a run refuses to start when it is not "
            "executable or cannot typeset a test page", ("ocr-documents",),
            "unset"),
    Setting("latexLadder", "The directories searched for local TeX "
            "installations after `PATH`, separated as `PATH` is",
            ("ocr-documents",),
            "upstream TeX Live (`/usr/local/texlive/<year>/bin/*`, "
            "`/opt/texlive/...`, `~/texlive/...`), MacTeX (`/Library/TeX/texbin`), "
            "MiKTeX, TinyTeX, Homebrew, Cargo, `/usr/local/bin`, `/usr/bin`"),
    Setting("latexFontSize", "The size of a recreated document's text in points, "
            "8 to 14", ("ocr-documents",), "10"),
    Setting("latexPaper", "The paper of a recreated document: `a4`, `a5`, `b5`, "
            "`letter`, or `scan` for the one of these nearest the scan's pages",
            ("ocr-documents",), "a4"),
    Setting("pdfOcrEngines", "The OCR engines a scanned PDF is given a text "
            "layer with: a comma list of `vision`, `paddle` and `tesseract`, "
            "tried in the order named until one reads the PDF",
            ("ingest-papers", "ocr-documents"),
            "under `-A` a vision model from the roster's `pdf-ocr` task where "
            "there is one (docs/models.md), paddle on the GPU where it fits, "
            "tesseract, then paddle on the CPU"),
    Setting("pdfOcrLanguages", "The languages tesseract looks for in a scanned "
            "PDF, by its data files' names, e.g. `eng+deu`; fewer are faster",
            ("ingest-papers", "ocr-documents"), "every one tesseract has data for"),
    Setting("pdfOcrExtras", "What a scanned PDF is given beside its text: a "
            "comma list of `bookmarks`, `links` (the contents, web addresses "
            "and DOIs), `pagenumbers` (the printed ones) and `tags` (the "
            "structure a screen reader goes by, with figures described under "
            "`-A`) and `archive` (the claim to PDF/A and PDF/UA, made where "
            "`verapdf` is installed and confirms it), or `none`",
            ("ingest-papers", "ocr-documents"), "all of them"),
    Setting("documentScanPrep", "What is done to the scanned pages of a "
            "document before they are read, any of `clean` (specks are covered "
            "with the colour of the paper), `split` (a sheet that shows "
            "two facing pages becomes two pages), `straighten` (crooked "
            "pages are turned straight) and `crop` (the paper around the print "
            "is hidden, as with `-c`), or `none`", ("ocr-documents",)),
    Setting("paperScanPrep", "The same as `documentScanPrep` for the scanned "
            "papers of a library. Splitting changes the page numbers of a "
            "paper, which notes and citations may refer to",
            ("ingest-papers",)),
    Setting("pdfOcrPictures", "How the pages of a scanned PDF are stored when "
            "it is given its text: `keep` them as they are, `lossless` "
            "(smaller, every pixel the same), `jpeg2000` (about half the size "
            "for grey and colour, the same at reading size; black and white "
            "stays `lossless`) or `layers` (a fraction of the size: sharp "
            "print over a coarser background)", ("ingest-papers", "ocr-documents")),
    Setting("subtitleOcrEngines", "The OCR engines ingest-movies reads a film's "
            "picture subtitles with: a comma list of `vision`, `paddle` and "
            "`tesseract`, tried in the order named until one reads the "
            "subtitle", ("ingest-movies", "ingest-series"),
            "a vision model from the roster's `subtitle-ocr` task where there "
            "is one (docs/models.md), paddle on the GPU where it fits, "
            "tesseract, then paddle on the CPU"),
    # --- the paper library
    Setting("zoteroUrl", "Where a running Zotero is asked: its local API's "
            "address on this machine", ("ingest-papers",)),
    Setting("zoteroDataDir", "Zotero's data folder, the one holding "
            "`zotero.sqlite` and `storage`", ("ingest-papers",),
            "the one Zotero's own profile names, else `~/Zotero`"),
    Setting("zoteroApiKey", "A key for changing the library through that local "
            "API (Zotero 10 and later)", ("ingest-papers",),
            "unset - Zotero asks in a window once, and the key it gives is kept "
            "in `zotero-local-key` beside the settings file", secret=True),
    Setting("zoteroCollection", "The collection ingest-papers files new papers "
            "into, made where there is none", ("ingest-papers",),
            "unset - no collection"),
    Setting("paperFileName", "How ingest-papers names a PDF, without the "
            "`.pdf`. The fields are `{authors}` (one, `A and B`, or `A et al.`), "
            "`{author}` (the first), `{title}` (without its subtitle), "
            "`{fulltitle}`, `{year}` and `{date}`; a part in square brackets is "
            "left out where a field in it is not known", ("ingest-papers",)),
    Setting("paperTitleLength", "The most characters of the title in that name; "
            "a longer one is cut between two words", ("ingest-papers",)),
    Setting("paperLookup", "Whether papers are looked up at arXiv, Crossref, "
            "DataCite, OpenAlex and Semantic Scholar, which are sent an "
            "identifier, or a title and an author's name: `on` or `off`",
            ("ingest-papers",)),
    Setting("paperContactEmail", "An address sent along with those lookups, "
            "which Crossref and DataCite answer faster for; they can write to "
            "it when a run misbehaves", ("ingest-papers",),
            "unset - none is sent"),
    Setting("openAlexApiKey", "A free OpenAlex key, for ten times the lookups "
            "a day", ("ingest-papers",), "unset - asked without one",
            secret=True),
    Setting("semanticScholarApiKey", "A free Semantic Scholar key; without one "
            "it turns most requests away, so it is not asked",
            ("ingest-papers",), "unset - not asked", secret=True),
    Setting("paperReadLlm", "Whether the first pages of a PDF that is still "
            "unidentified are shown to a vision model, to read the title and "
            "the authors off them (the `paper-read` task, see docs/models.md). "
            "One that does not read like a paper is shown to a local model "
            "only: `on` or `off`", ("ingest-papers",)),
    Setting("paperIdentifyLlm", "Whether a paper no catalogue could identify is "
            "handed to a language model to search the web for (the "
            "`paper-identify` task, see docs/models.md): it is told the PDF's "
            "file name and the text of its opening page, read by OCR for a "
            "scan. What it finds is believed only where the page carries that "
            "title and author. Only a model that can search is asked - Claude, "
            "or one behind `llmHarness`: `on` or `off`", ("ingest-papers",)),
    Setting("paperCollectionLlm", "Whether, under `-A`, a language model picks "
            "existing Zotero collections that each new or unfiled paper "
            "naturally fits into from the folder names and what is already in "
            "them (the `paper-collection` task, see docs/models.md): `on` or "
            "`off`", ("ingest-papers",)),
    Setting("paperDateLlm", "Whether `-O dates -A` asks a web-searching "
            "language model directly for missing publication dates and for "
            "missing months and days on partial dates (the `paper-date` task, "
            "see docs/models.md): `on` or `off`", ("ingest-papers",)),
    # --- what a run keeps
    Setting("keepLanguages", "The languages ingest-movies' improved copy keeps "
            "beside the film's own language: a comma list of ISO 639-1 codes; "
            "the film's own language is kept whatever it says",
            ("ingest-movies", "ingest-series")),
    Setting("losslessAudioTarget", "The codec ingest-movies' improved copy "
            "converts the lossless audio to: `opus` (the default, at a "
            "per-channel target bitrate) or `flac`, which takes the channels "
            "as they are, up to eight of them",
            ("ingest-movies", "ingest-series"), "opus"),
    Setting("carryBetterAudio", "Whether a full ingest takes a better "
            "soundtrack from the library's copy in a language the film already "
            "has: `on`, `add` (beside the film's own, never in its place) or "
            "`off`", ("ingest-movies", "ingest-series"), "on"),
    Setting("carryAcrossCuts", "Whether a full ingest takes chapters and "
            "soundtracks from another cut of the film in the library: `off`, "
            "`cutOnly`, the ones that only have to be cut, having a sound for "
            "every scene of the film, or `padding`, those too that lack some "
            "scenes, filled with the film's own sound; both files are read whole to compare "
            "them, several minutes a film", ("ingest-movies",), "off"),
    Setting("mediaServerNaming", "The server the names are written for: "
            "`plex`, `jellyfin` or `both`. The id tag is written the way that "
            "server reads it - `{imdb-tt…}` and `[imdbid-tt…]` - and an edition as "
            "its tag, or its version label after the name; `both` writes Plex's "
            "tags, which Jellyfin 12 reads too, and holds an edition off with a "
            "dash, ` - {edition-…}`, which Jellyfin needs; names written either "
            "way are read back whatever it says, so a library can be "
            "switched, and episodes already named for the other keep their "
            "names", ("ingest-movies", "ingest-series"),
            "`mediaServer`"),
    Setting("movieJunkExtensions", "The file suffixes ingest-movies deletes "
            "from a release as junk, space-separated; empty deletes none - the "
            "sample clips, the tiny .mkv files and the .unwanted folders go "
            "whatever it says", ("ingest-movies", "ingest-series"), "txt nfo exe doc sfv"),
    Setting("multiCut", "What a full ingest does about a film kept in several "
            "cuts: `off`, nothing; `report`, which compares them frame by frame "
            "and writes how they differ, as `-O multicut` does by hand; or "
            "`insert`, which also writes one more file that plays every cut, as "
            "`-wO multicut` does, where the shorter ones are the longest with "
            "scenes left out; or `all`, which writes that file too where they have "
            "scenes of their own. It reads the files whole, several minutes a film",
            ("ingest-movies",), "off"),
    Setting("multiCutLlm", "Whether, under `-A`, the cuts of a film that were "
            "compared are also looked up: named by dvdcompare.net's lengths, and by a "
            "language model that can search (the `ambiguous-editions` task, see "
            "docs/models.md), which also gives the published length of their "
            "differences. It is told the film's title, year, TMDb/IMDb id, file names "
            "and runtimes: `on` or `off`",
            ("ingest-movies",), "on"),
    Setting("joinFilmParts", "Whether ingest-movies joins a split film's "
            "stacked parts (`Part1`, `Part2`, … or `cd1`, `cd2`, …) into one "
            "Matroska file with mkvmerge's append, keeping each part as "
            "`<part> - old.mkv`; parts whose tracks or picture differ stay "
            "stacked: `on` or `off`", ("ingest-movies",), "on"),
    Setting("infoLogLevel", "How much of what a run says is kept in "
            "`logs/info/`, one file per run: `off`, `quiet` (errors and results), "
            "`normal` or `verbose` - apart from the console's `-q` and `-v`",
            _ALL_COMMANDS, "normal"),
    Setting("errorTriageLlm", "Whether unexplained errors left in a run's error "
            "log (those no built-in cause matched) are handed to a language model "
            "at the end of the run for an advisory likely cause and next step "
            "(the `error-triage` task, see docs/models.md): error records hold "
            "library paths, so a local model is preferred. Advisory only - never "
            "retries commands, deletes files or changes exit codes: `on` or `off`",
            _ALL_COMMANDS, "on"),
    # --- where work is done
    Setting("ramScratchBase", "Where each run's scratch directories go",
            _SCRATCH, "`/dev/shm`, else the system temp directory"),
    Setting("ramScratchMaxPercent", "The largest share of the RAM filesystem, in "
            "percent, one intermediate file may take", _SCRATCH),
    Setting("ramScratchMinFreeBytes", "With this little free in RAM, new scratch "
            "goes to disk instead", _SCRATCH),
    Setting("ramScratchDiskBase", "Where scratch goes on disk once RAM is nearly full",
            _SCRATCH, "the cache directory's `ramScratchOverflow`"),
    Setting("censusRamBase", "The census's scratch, ahead of `ramScratchBase`",
            ("content-census", "content-census-bi"), "`ramScratchBase`"),
    Setting("comicsRamBase", "convert-comics' scratch, ahead of `ramScratchBase`",
            ("convert-comics",), "`ramScratchBase`"),
    Setting("comicsReadAheadBytes", "How far, in bytes, convert-comics reads "
            "its archives into RAM ahead of the unpacking - one archive is "
            "always read, however large; less on a machine with little RAM",
            ("convert-comics",)),
    Setting("audioChunkDiskBytesPerSecond", "How fast, in bytes a second, "
            "convert-audio takes the disk its input is on to read, in "
            "weighing whether cutting its long files into chunks pays",
            _CONVERT_AUDIO, tuning=True),
    Setting("audioChunkMinSeconds", "The shortest chunk, in seconds of audio, "
            "convert-audio cuts a long file into - fewer chunks than cores "
            "once they would be shorter, none for a file too short for two; "
            "0 sets no floor", _CONVERT_AUDIO, tuning=True),
    Setting("audioChunkMinSavingSeconds", "How many seconds cutting long "
            "files into chunks has to be expected to save convert-audio's "
            "run before it cuts any", _CONVERT_AUDIO, tuning=True),
    Setting("musicRamBase", "ingest-music's scratch, ahead of `ramScratchBase`",
            ("ingest-music",), "`ramScratchBase`"),
    Setting("readLibraryRamBase", "read-library's scratch, ahead of `ramScratchBase`",
            _NARRATION, "`ramScratchBase`"),
    # --- tools and sites
    Setting("ffmpegOverride", "The ffmpeg every run uses, by its path; a run refuses "
            "to start when it is not executable", _FFMPEG),
    Setting("ffmpegLadder", "The directories searched for ffmpeg after `PATH`, "
            "separated as `PATH` is", _FFMPEG,
            "`~/.local/bin`, `/opt/homebrew/bin`, `/usr/local/bin`, `/opt/ffmpeg/bin`, "
            "`/opt/ffmpeg-essential/bin`, `/usr/bin`",
            tuning=True),
    Setting("helperLadder", "The directories searched for an installed "
            "whisper-ctranslate2, whisperx and subliminal, separated as `PATH` is; "
            "where none holds one that will do, `pipx run` builds it", _WHISPER,
            "`PATH`, `~/.local/bin`, `/opt/homebrew/bin`, `/usr/local/bin`",
            tuning=True),
    Setting("beetsConfig", "The beets config ingest-music's tagging phase runs "
            "with", ("ingest-music",),
            "the shipped `medialib/config/beets.yaml`"),
    Setting("musicLayout", "Who names ingest-music's library: `keep` "
            "keeps the download's folders and cleans their names; `plex` "
            "(`Artist/Album/01 - Title`, a multi-disc album's discs in one "
            "folder as `101 - Title`), `jellyfin` (the same, with a "
            "`Disc N` folder for each disc) and `beets` (beets' own "
            "`Artist/Album/01 Title`) have beets move each matched album and "
            "keep its names. Each runs with its own shipped beets config, "
            "unless `beetsConfig` or `-c` names another",
            ("ingest-music",), "keep"),
    Setting("discogsToken", "A Discogs user token (discogs.com, Settings, "
            "Developers). With it, ingest-music's beets also matches albums "
            "against Discogs, as a second source next to MusicBrainz. Needs "
            "beets' discogs plugin installed (`python3-discogs-client`), and "
            "applies to the shipped beets configs only",
            ("ingest-music",), "unset - MusicBrainz alone", secret=True),
    Setting("imageGpuEncoder", "The GPU AVIF encoder (av1gpu) tried before "
            "ImageMagick, by name or path; empty to encode every image on the CPU",
            ("convert-comics", "convert-images"), "`av1gpu`"),
    Setting("imageGpuTiles", "The tiling that GPU encoder is given, as its "
            "`--tiles MIN_MP,COLS_LOG2,ROWS_LOG2`: the default fills a "
            "170-SM card; a smaller card may encode faster with fewer tiles",
            ("convert-comics", "convert-images")),
    Setting("whisperBatchSlots", "The most thirty-second windows one whisper "
            "run decodes at once on the GPU; past the default a large card "
            "answers no faster while its memory goes on rising. A card with "
            "less free memory is given fewer", _WHISPER),
    Setting("whisperCpuBatchSlots", "The thirty-second windows one whisper "
            "run decodes at once on the CPU", _WHISPER),
    Setting("whisperEngine", "What a transcript without speakers is made "
            "with: `whisper-ctranslate2`, or `whisperx` - the same models, "
            "each word then aligned against the audio, for cues that start "
            "and end where the words do, at the cost of a larger install "
            "(PyTorch) and an alignment model per language. A transcript "
            "that tells its speakers apart is always WhisperX's",
            ("ingest-movies", "ingest-series", "transcribe-audio")),
    Setting("huggingFaceToken", "A Hugging Face access token whose account "
            "accepted the conditions of the `pyannote/speaker-diarization-"
            "community-1` model: the model that tells a transcript's speakers "
            "apart is fetched with it (docs/requirements.md). Without it "
            "`transcribe-audio -d` is refused and commentaries are "
            "transcribed without speakers",
            ("ingest-movies", "ingest-series", "transcribe-audio"),
            "unset - no speakers told apart", secret=True),
    Setting("commentaryDiarize", "Whether a commentary track's transcript "
            "tells its speakers apart, each line put down to the voice that "
            "says it - named where the `speaker-names` task can tell who it "
            "is, `Speaker N` otherwise - written as an `.ass` with each "
            "name above the line, beside a plain `.srt` without them. Needs "
            "`huggingFaceToken` and a GPU; "
            "a transcript that cannot be made this way, or is made on the "
            "CPU, is made without speakers: `on` or `off`",
            ("ingest-movies", "ingest-series"), "on"),
    Setting("speakerNamesLlm", "Whether the voices of a transcript that "
            "tells its speakers apart are named by a language model (the "
            "`speaker-names` task, see docs/models.md): it is told the "
            "recording's file and folder names and sent the transcript's "
            "first ~10 minutes and a sample of each voice's later lines, and "
            "may look the recording up on the web. Only a name it is sure of "
            "is used: `on` or `off`",
            ("ingest-movies", "ingest-series", "transcribe-audio"), "on"),
    Setting("upscaleHome", "The VapourSynth environment `convert-video -u` upscales "
            "with", ("convert-video",), "`~/vapoursynth`"),
    Setting("upscaleModel", "The upscaling model: a path, or a file name under "
            "`<upscaleHome>/models`", ("convert-video",), "`2xLiveActionV1_SPAN_490000.onnx`"),
    Setting("coverSearch", "Whether a cover nothing local supplied is looked for "
            "online - for a book always, for a converted track only when it is a "
            "long or dated one among tracks that carry covers, by find-covers "
            "for every file it looks at, and by read-library for an audiobook "
            "whose cover is missing or unfit: `on` or `off`",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "find-covers", "read-library"), "on"),
    Setting("coverSearchTable", "The table of where that search looks, in what "
            "order, by its path", ("concat-audio", "convert-and-concat", "convert-audio",
             "find-covers", "read-library"),
            "the shipped `medialib/config/coverproviders.tsv`"),
    Setting("sitePacesTable", "The table of how far apart each website is "
            "asked - the film, series and paper catalogues, the chapter and "
            "disc databases, the cover search, the feeds, the subtitle "
            "sources - by its path",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "find-covers", "ingest-movies", "ingest-papers", "ingest-series",
             "read-library", "videoserver-sync", "ytdlp"),
            "the shipped `medialib/config/sitepaces.tsv`"),
    Setting("contentKindLlm", "Whether a language model classifies a recording "
            "as podcast, audio drama, audiobook, music or classical music "
            "before that online cover "
            "search runs (the `audio-content` task, see docs/models.md), instead "
            "of guessing from length and channel count alone: it is told the "
            "folder's path and file names, the tracks' tags, the duration and "
            "the channel layout, and falls back to the length heuristic when "
            "uncertain or unavailable: `on` or `off`",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "find-covers"), "on"),
    Setting("coverSearchLlm", "Whether a book or converted track that search "
            "found no cover for is handed to a language model to search the web "
            "for one (the `cover-search` task, see docs/models.md): it is told "
            "the file names, tags and what the recording probably is. Only a "
            "model that can search is asked - Claude, or one behind "
            "`llmHarness` - and for a converted track a vision model "
            "(`cover-look`) must also accept the image: `on` or `off`",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "find-covers", "read-library"), "on"),
    Setting("findCoversEpisodeMinutes", "How long, in minutes, a file named "
            "like an album's track runs at most to be one: when the first and "
            "the last file of a folder both run longer, each is an episode, "
            "looked for by itself. `0` asks no length",
            ("find-covers",)),
    Setting("findCoversSeriesHours", "How long, in hours, a folder's files "
            "named like an album's tracks run together at most to be one "
            "album: longer, at 10 minutes or more each on average, and each "
            "is an episode, looked for by itself. `0` asks no total",
            ("find-covers",)),
    Setting("coverLookLlm", "Whether a book folder holding two or more image "
            "files that none of the cover-name words (`front`, `cover`, "
            "`inlay`, `folder`, `back`) matched is handed to a vision model "
            "to pick the front cover (the `cover-look` task, see "
            "docs/models.md): those image files and their names are sent to "
            "the model, and when none looks like a cover or no vision model "
            "is set up, the first image is taken: `on` or `off`",
            ("concat-audio", "convert-and-concat"), "on"),
    Setting("chapterTitlesLlm", "Whether the chapter titles of a joined book, a "
            "long comic or a recording are shown to a language model to put "
            "right misread ones and cut off what all of them announce, such as "
            "`Chapter Three:` (the `chapter-titles` task, see "
            "docs/models.md): `on` or `off`",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "convert-comics", "convert-video", "generate-chapters",
             "ingest-movies", "ingest-series", "ytdlp"), "on"),
    Setting("audibleChapters", "Whether the numbered chapters of an audiobook that "
            "carries its Audible number (ASIN) are named from Audible's chapter "
            "list for it, which api.audnex.us gives out: `on` or `off`",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "generate-chapters"), "on"),
    Setting("contentsSearchLlm", "Whether a book whose chapters its file names "
            "only number is handed to a language model to search the web for "
            "its table of contents (the `contents-search` task, see "
            "docs/models.md); its titles are taken only when there is one for "
            "every chapter, or when they agree with the names that were heard "
            "in the recording. Only a model that can search is asked - Claude, "
            "or one behind `llmHarness`: `on` or `off`",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "generate-chapters"), "on"),
    Setting("bookTagsLlm", "Whether a joined book's empty metadata tags "
            "(title, author, narrator, series, series index, year, language, "
            "abridged) are looked up by a language model on the web (the "
            "`book-tags` task, see docs/models.md): it is told the folder's "
            "file names, the tracks' tags and what the book probably is. A "
            "music album is asked for an album's tags instead (title, album, "
            "artist, album artist, year, genre, label), and a classical one "
            "for its composer, work, performer, conductor and ensemble as "
            "tags of their own. Only "
            "empty tags are filled and the output file is never renamed. Only "
            "a model that can search is asked - Claude, or one behind "
            "`llmHarness`: `on` or `off`",
            ("concat-audio", "convert-and-concat"), "on"),
    Setting("undatedYearLlm", "Whether a film folder with no year in its folder "
            "or file names is handed to a language model to search the web for "
            "its release year (the `film-year` task, see docs/models.md) before "
            "TMDb identification: it is told the undated folder's name, its "
            "file names, and its measured runtime and container write year. "
            "The returned year only feeds TMDb verification and never renames "
            "files on its own. Only a model that can search is asked - Claude, "
            "or one behind `llmHarness`: `on` or `off`",
            ("ingest-movies",), "on"),
    Setting("filmIdentifyLlm", "Whether a film TMDb and the local IMDb lists "
            "could not settle is handed to a language model to pick among the "
            "offered candidates (the `film-identify` task, see docs/models.md): "
            "it is told the folder's name, its file names, runtime, mux year "
            "and the near-miss notes. `on` accepts a high-confidence pick only "
            "when its runtime also fits and writes every other pick as a "
            "suggestion in the unmatched list; `suggest` writes suggestions "
            "only; `off` never asks the model. Where no candidate was offered, "
            "the model is asked what the film is called, and TMDb is asked "
            "again under that name; a named cut, whose runtime says nothing, "
            "is then accepted on its exact title and year",
            ("ingest-movies",), "on"),
    Setting("ambiguousEditionsLlm", "Whether ambiguous film folders and cuts "
            "differing by more than a minute are handed to a language model "
            "for suggestions (the `ambiguous-editions` task, see "
            "docs/models.md): it is told the folder and file names, the film's "
            "title, year, TMDb/IMDb id and runtimes. Judgements on ambiguous "
            "folders and differing cuts are written as suggestions only; the "
            "edition names it gives for a named film's stray words are "
            "written into those files' names "
            "(docs/commands/ingest-movies.md). Only a "
            "model that can search is asked - Claude, or one behind "
            "`llmHarness`: `on` or `off`",
            ("ingest-movies",), "on"),
    Setting("commentaryNamesLlm", "Whether generically named commentary tracks "
            "(such as `Commentary` or `Commentary N`) that cannot be settled by "
            "disc listings alone - or ambiguous disc database pages where two "
            "or more fit - are handed to a language model (the "
            "`commentary-names` task, see docs/models.md): it is sent the "
            "film's title, year, TMDb id, alternative titles, candidate "
            "listings from dvdcompare.net, or the first 5 minutes of a "
            "commentary's subtitle or transcribed audio to look for speaker "
            "introductions and apply the name across equivalent audio, "
            "embedded subtitle and sidecar subtitle tracks: `on` or `off`",
            ("ingest-movies",), "on"),
    Setting("bonusCategoryLlm", "Whether an extra whose file name matched no "
            "bonus-folder keyword is handed to a light language model to sort "
            "into a Plex bonus folder (the `bonus-category` task, see "
            "docs/models.md): it is told the extra's file name, the film's "
            "title and year, and any disc extras listing already cached from "
            "dvdcompare.net: `on` or `off`",
            ("ingest-movies",), "on"),
    Setting("cleanNamesLlm", "Whether drastically shortened or borderline "
            "file and folder renames are reviewed by a light language model "
            "(the `clean-names` task, see docs/models.md): `on` or `off`",
            ("clean-folder-structure",), "on"),
    Setting("cueTitlesLlm", "Whether messy .cue sheet track titles are "
            "cleaned up by a light language model (the `cue-titles` task, "
            "see docs/models.md): `on` or `off`",
            ("cue-to-chapters",), "on"),
    Setting("paperDedupLlm", "Whether borderline paper duplicate pairs are "
            "judged by a language model (the `paper-dedup` task, see "
            "docs/models.md): `on` or `off`",
            ("ingest-papers",), "on"),
    Setting("censusClassifyLlm", "Whether unknown file extensions in a "
            "folder census are bucketed by a light language model (the "
            "`census-classify` task, see docs/models.md): `on` or `off`",
            ("content-census",), "on"),
    Setting("discExtrasLlm", "Whether extras whose file names say nothing "
            "- a disc's rips the disc and dvdcompare.net's listing left "
            "unnamed, and files named only by a ripper - are handed to a "
            "web-searching language model to name under -A (the `disc-extras` "
            "task, see docs/models.md): it is told the film, or the show and "
            "season, the names of the discs kept beside them, each extra's "
            "length, chapters, size, file name and languages, and for a film "
            "the listing: `on` or `off`",
            ("ingest-movies", "ingest-series"), "on"),
    Setting("episodeNamesLlm", "Whether episodes whose show, season or episode "
            "cannot be read off their names, and show folders no catalogue "
            "knows by name, are handed to a language model under -A (the "
            "`episode-names` task, see docs/models.md): it is told the "
            "folder's name and the file names in it, and its answer counts "
            "only where TMDb or TheTVDB confirms it: `on` or `off`",
            ("ingest-series",), "on"),
    Setting("trackRoleLlm", "Whether a subtitle or audio track whose role the "
            "flags, names and line or speech counts leave borderline or "
            "unmeasurable is handed to a light language model (the "
            "`track-role` task, see docs/models.md): sampled subtitle cues or "
            "a short audio transcript, with the track's title, language and "
            "flags, are sent to the model: `on` or `off`",
            ("convert-video", "ingest-movies", "ingest-series"), "on"),
    Setting("commentaryJudgeLlm", "Whether an audio track that commentary "
            "detection was unsure of is handed to a language model to judge "
            "(the `commentary-judge` task, see docs/models.md): it is sent the "
            "sampled whisper transcripts of the main and suspect tracks, along "
            "with their track names and languages. Only a confident commentary "
            "or audio description is flagged automatically: `on` or `off`",
            ("ingest-movies", "ingest-series"), "on"),
    Setting("musicSearchLlm", "Whether an album beets skipped is handed to a "
            "language model to look up its MusicBrainz release ID on the web "
            "(the `music-search` task, see docs/models.md): it is told the "
            "folder and file names, track durations, existing tags and any "
            "rip logs or cue sheets in the folder. Only a model that can "
            "search is asked - Claude, or one behind `llmHarness`: `on` or "
            "`off`",
            ("ingest-music",), "on"),
    Setting("fragmentCandidatesLlm", "Whether the candidates "
            "find-fragment-candidates finds are handed to a language model to "
            "sort into release groups, quality or source tags, publishers and "
            "real title words and write proposed additions as a unified diff "
            "under `logs/` (the `fragment-classify` task, see docs/models.md): "
            "candidate tokens and sample folder/file names from the library "
            "are sent to the model; `data/fragments.txt` is never edited "
            "directly: `on` or `off`",
            ("find-fragment-candidates",), "on"),
    Setting("findGapsLlm", "Whether find-gaps asks a language model with web "
            "search to check numbered, episodic and dated runs against real "
            "episode lists and release schedules (the `gaps-check` task, see "
            "docs/models.md): it is told folder, series and episode names, "
            "number and date ranges, and the deterministic gaps already found, "
            "and only appends notes and suspected missing items to the report. "
            "Only a model that can search is asked - Claude, or one behind "
            "`llmHarness`: `on` or `off`",
            ("find-gaps",), "on"),
    Setting("letterboxdMatchLlm", "Whether unmatched or ambiguous Letterboxd "
            "entries are handed to a language model to suggest a Plex film or "
            "TMDb id in the sync report only (the `letterboxd-match` task, see "
            "docs/models.md): Letterboxd entry titles and years and candidate "
            "Plex film titles, years and ids are sent to the model, and nothing "
            "in Plex is changed from its answer: `on` or `off`",
            ("videoserver-sync",), "on"),
    Setting("bookJunkImagesLlm", "Whether ingest-books -d asks a vision model "
            "to tell book illustrations from advertising and publisher promos "
            "(the `book-image-check` task, see docs/models.md): candidate "
            "images inside the e-book and their file names are sent to the "
            "model, and only a high-confidence ad verdict is removed - anything "
            "else is kept. Without a vision model, or set to `off`, falls back "
            "to the fixed junk-name substrings: `on` or `off`",
            ("ingest-books",), "on"),
    Setting("subtitleAdsLlm", "Whether a subtitle in a language subcleaner has "
            "no word list for (or when subcleaner is not installed) is handed "
            "to a language model to spot advert cues (the `subtitle-ads` task, "
            "see docs/models.md): its first and last 20 cues are sent to the "
            "model, and only advert cues from those shown cues are removed: "
            "`on` or `off`",
            ("ingest-movies", "ingest-series"), "on"),
    Setting("chapterDbLlm", "Whether fitting ChapterDB chapter sets that "
            "compete across languages or do not match the library's primary "
            "language (`spokenLanguages`) are handed to a language model to "
            "pick or translate (the `chapterdb-choose` task, see "
            "docs/models.md): the film title, candidate chapter sets and "
            "chapter names are sent to the model: `on` or `off`",
            ("ingest-movies",), "on"),
    Setting("listProposalsLlm", "Whether reasons logged during `ingest-movies` "
            "(unmatched, ambiguous or near-miss folders, commentary-naming "
            "refusals, and skipped files) are handed to a language model to "
            "propose additions to the hand-kept word and extension lists (the "
            "`curated-lists` task, see docs/models.md, preferring a local "
            "reasoning model): logged file names, commentary transcript "
            "snippets, and refusal reasons are sent to the model. Proposals "
            "are written to a report under `logs/` for review and never edit "
            "any source file automatically: `on` or `off`",
            ("ingest-movies",), "on"),
    Setting("chapterDbSite", "The chapter database's address", ("ingest-movies",),
            "`https://chapterdb.plex.tv`", tuning=True),
    Setting("audibleChaptersSite", "The address Audible's chapter lists are asked at",
            ("concat-audio", "convert-and-concat", "convert-audio",
             "generate-chapters"), "`https://api.audnex.us`", tuning=True),
    Setting("dvdCompareSite", "The disc database's address", ("ingest-movies",),
            "`http://www.dvdcompare.net/comparisons/`", tuning=True),
    Setting("imdbListsMaxAgeDays", "How old, in days, ingest-movies' copy "
            "of IMDb's title lists may get before it is fetched again, and "
            "then only where IMDb's is newer", ("ingest-movies",)),
    Setting("subtitleTriesPerLanguage", "How many downloaded subtitles are "
            "tried for one language of a film, over every provider, before "
            "it is given up on - each costs a sync against the whole film",
            ("ingest-movies", "ingest-series")),
    Setting("viewerCdnBase", "Where the census page loads its pivot-table engine "
            "from; a local copy makes the page fetch nothing", ("content-census-bi",),
            "`https://cdn.jsdelivr.net/npm`"),
    Setting("viewerPerspectiveVersion", "Which release of that engine the page loads",
            ("content-census-bi",), "5.3.0"),
    Setting("ytdlp", "The yt-dlp a download runs with, instead of the one found: "
            "a command name on PATH or a path. `YTDLP` is accepted too",
            ("ytdlp",), "unset - the one found, printed at the start of the run"),
    Setting("podcastRamDownloads", "Whether yt-dlp writes a feed's fragments, "
            "separate streams and thumbnails in RAM and moves only the finished "
            "episode to the output root: `on` or `off`. A feed is left on disk "
            "anyway when there is no RAM filesystem, or when it has less room "
            "than the download may need (1 GiB for audio, 8 GiB for video)",
            ("ytdlp",), "on"),
    Setting("skipYtdlpUpgrade", "Set to 1 and a nightly yt-dlp is not brought up "
            "to date before the fetch. `SKIP_YTDLP_UPGRADE` is accepted too",
            ("ytdlp",),
            "unset - a nightly is upgraded; a preview (-p) never is"),
    Setting("podcastAdsLlm", "Whether a language model looks for host-read ads, "
            "sponsor reads and self-promotion in the transcripts of RSS and site "
            "podcast episodes (the `podcast-ads` task, see docs/models.md), "
            "which have no SponsorBlock: `on` or `off`. Detected stretches are "
            "marked as skippable chapters by default; `podcastAdsCut` opts in "
            "to cutting them out", ("ytdlp",), "on"),
    Setting("podcastAdsCut", "Whether the ad, sponsor and self-promotion "
            "stretches `podcastAdsLlm` finds in an RSS or site podcast episode "
            "are cut out of the file instead of only marked as chapters a "
            "player can skip: `off` or `on`", ("ytdlp",), "off"),
    # --- language models
    Setting("llmModels", "The roster file: every language model you have, "
            "and which tasks use which - see docs/models.md. The single-model "
            "settings below add one more, called `llm`", _AI_CHAPTERS,
            "`models.toml` beside the settings file, where there is one"),
    Setting("llmLean", "Which way every task leans in choosing among the "
            "models that can do it: `light` (small, cheap and fast first), "
            "`balanced` (the roster's order) or `precise` (large and "
            "reasoning first); the roster file can say it per task",
            _AI_CHAPTERS, "unset - each task's own"),
    Setting("llmApi", "The protocol the model is asked over: `openai` "
            "for any server speaking OpenAI's chat protocol - Ollama, llama.cpp, vLLM, "
            "LM Studio and most hosted APIs - or `anthropic` for Claude",
            _AI_CHAPTERS, "`openai`"),
    Setting("llmUrl", "That server's address, up to and including the `/v1`, "
            "e.g. `http://localhost:11434/v1`; for `openai`, a comma list of servers, "
            "the preferred first, e.g. `http://localhost:8081/v1,"
            "http://localhost:8080/v1` - each request goes to the first "
            "that answers, or can be started; for `anthropic`, only to reach another "
            "endpoint than Anthropic's own", _AI_CHAPTERS,
            "unset - required for `openai`"),
    Setting("llmServe", "The command that starts the first of those servers "
            "when it is not running and the GPU has room for it; the run stops it "
            "again once it has been idle five minutes, and at its end. concat-audio "
            "and convert-and-concat start it once for the whole run instead and "
            "keep it up until the end. A server found running is left running", _AI_CHAPTERS),
    Setting("llmServeMib", "The free GPU memory, in MiB, that server is "
            "started with; with less, the next server down the list is asked",
            _AI_CHAPTERS, "26000"),
    Setting("llmModel", "The model's name as that server knows it; a server "
            "that does not list it is asked for the first model it lists",
            _AI_CHAPTERS, "unset - the first model the server lists, required for "
            "a hosted `openai` API; `claude-opus-5-5` for `anthropic`"),
    Setting("llmKey", "The API key, where the server asks for one; for "
            "`anthropic`, `ANTHROPIC_API_KEY` or an `ant auth login` profile does too",
            _AI_CHAPTERS, secret=True),
    Setting("llmContext", "How many tokens one request to the model may hold, "
            "as the server runs it - for a server that splits its window among "
            "the requests it serves at once, one request's share. It sets how "
            "many items each of the requests sent at once holds "
            "(docs/models.md, Parallel requests), and a transcript longer than "
            "fits is summarised in parts before it is chaptered. A server that "
            "lists its window (`max_model_len`) is held to the smaller of the "
            "two", _AI_CHAPTERS,
            "the window the server lists, else 32000"),
    Setting("llmOptions", "More fields for every request over the `openai` "
            "protocol, as a JSON object - whatever that server takes, e.g. "
            "`{\"temperature\": 0.2}`; an output limit given here replaces the "
            "one the run works out. Every task sends its own `reasoning_effort`, "
            "the nearest of the model's `efforts` (docs/models.md), so one given "
            "here is not used", _AI_CHAPTERS),
    Setting("llmHarness", "The agent harnesses you have installed, a comma "
            "list, the preferred first - only `opencode` is supported. With "
            "one, the chapter instructions (`generate-chapters -P` and the "
            "like) are asked of the same model through the harness instead of "
            "straight to its server, so a local model can search the web as "
            "Claude does, e.g. to spell the speakers' names - and concat-audio "
            "or convert-audio can ask it to search the web for a cover. Each "
            "request is "
            "one throwaway session that is deleted when its answer is read, "
            "so your own sessions stay easy to find. The harness runs with "
            "its permissions auto-approved, and its prompt is the transcript "
            "(for a cover, the book's file names and tags), so use it only "
            "with a model you trust with both",
            _AI_CHAPTERS, "unset - instructions are asked of the server alone"),
    Setting("llmHarnessModel", "The model the harness asks, as it names "
            "models - for opencode `provider/model`, as `opencode models` "
            "lists them, e.g. `ninfer/qwen3.8-27b`. Required with "
            "`llmHarness`: the harness's own default can be a hosted "
            "model, and the transcript would be sent to it. A task's "
            "reasoning effort is asked for as the model's variant, "
            "`provider/model#high`: opencode has `low`, `medium` and `high` "
            "for a model that reasons, and any other effort the model "
            "declares (`none`, say) needs a variant of that name under the "
            "model in your `opencode.json` - `\"variants\": {\"none\": "
            "{\"reasoningEffort\": \"none\"}}`; until then it is asked at "
            "its default, and the run warns. A variant named here is always "
            "the one asked", _AI_CHAPTERS),
    Setting("llmTraits", "What the model is, where finding out gets it wrong: "
            "a comma list of `tools`, `vision`, `reasoning`, `images_out`, `moe`, "
            "`cheap`, each with `-` in front for one it lacks, and `params=`, "
            "`active=` (billions), `tok_s=`, `cost_in=`, `cost_out=` (dollars a "
            "million tokens), `size=` (`small`, `medium`, `large`) and `speed=` "
            "(`fast`, `slow`), `efforts=` the reasoning efforts it takes, split "
            "by `/` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) "
            "- e.g. `vision,-reasoning,params=30,active=3,efforts=none/low`. "
            "What is not said is asked of a local server (llama.cpp's `/props`, "
            "Ollama's `/api/show`) or read off the model's name",
            _AI_CHAPTERS, "unset - all found out"),
    Setting("llmVramGB", "The GPU memory, in GB, the model needs, where the "
            "card has room for it and the other GPU work together - whisper, "
            "the av1gpu image encoder, NVENC, the upscaler, paddle OCR, book "
            "narration: that work is then fitted into what that leaves and "
            "runs beside the model. Only a model served from this machine is "
            "on its card",
            ("convert-comics", "convert-images", "convert-video",
             "ingest-movies", "ingest-series", "read-library",
             "transcribe-audio"),
            "unset - the model takes the whole card: the other GPU work and it "
            "take turns, and it is unloaded for theirs where they do not fit "
            "in what it leaves free"),
    Setting("llmItemSeconds", "How long, in seconds, one item's language-model "
            "steps may take together - a book's chapter names, cover and tag "
            "searches, a track's cover search, a book's or comic's image checks, a "
            "PDF's comic check, a paper's identification (twice this) - "
            "waiting for the model included, before the item is written out with "
            "what they found by then; `0` is no limit",
            ("concat-audio", "content-census", "convert-and-concat",
             "convert-audio", "convert-comics", "ingest-books",
             "ingest-papers")),
    Setting("coverSearchBatch", "The most episodes of one series find-covers "
            "asks a web-searching model about in one request (the "
            "`cover-search` task). A model with a smaller context window, or "
            "one asked to reason harder, is asked about fewer, so the request "
            "and its answers fit (docs/models.md, Batching); `1` asks one "
            "episode a request", ("find-covers",)),
    Setting("findGapsBatch", "The most numbered or dated runs find-gaps asks "
            "a web-searching model about in one request (the `gaps-check` "
            "task); fewer for a model with a smaller context window or a "
            "higher reasoning effort (docs/models.md, Batching)",
            ("find-gaps",)),
    Setting("subtitleOcrBatch", "The most subtitle line pictures one vision "
            "request reads (the `subtitle-ocr` task) - fewer for a model with "
            "a smaller context window: the default fills a 4,096-token one "
            "(docs/models.md, Batching)", ("ingest-movies", "ingest-series")),
    Setting("pdfOcrBatch", "The most printed lines of a scanned PDF one "
            "vision request reads (the `pdf-ocr` task) - fewer for a model "
            "with a smaller context window (docs/models.md, Batching)",
            ("ingest-papers", "ocr-documents")),
    Setting("pdfStructureBatch", "The most lines of a scanned PDF one request "
            "tells the headings among (the `pdf-structure` task)",
            ("ingest-papers", "ocr-documents")),
    Setting("letterboxdMatchBatch", "The most unmatched or ambiguous "
            "Letterboxd entries one language-model request suggests matches "
            "for (the `letterboxd-match` task); fewer for a model with a "
            "smaller context window or a higher reasoning effort "
            "(docs/models.md, Batching)", ("videoserver-sync",)),
    Setting("bookJunkImagesBatch", "The most e-book images one vision request "
            "judges (the `book-image-check` task); fewer for a model with a "
            "smaller context window (docs/models.md, Batching)",
            ("ingest-books",)),
    Setting("comicEmptyPageBatch", "The most small comic pages one vision "
            "request checks (the `comic-page-check` task); fewer for a model "
            "with a smaller context window (docs/models.md, Batching)",
            ("convert-comics",)),
    Setting("comicAdsBatch", "The most comic pages one vision request checks "
            "for advertisements (the `comic-ads` task); fewer for a model "
            "with a smaller context window (docs/models.md, Batching)",
            ("convert-comics",)),
    Setting("documentAdsBatch", "The most scanned document pages one vision "
            "request checks for advertisements (the `document-ads` task); "
            "fewer for a model with a smaller context window (docs/models.md, "
            "Batching)", ("ocr-documents",)),
    Setting("comicChapterBatch", "The most comic pages one vision request "
            "looks through for chapter starts (the `comic-chapters` task); "
            "fewer for a model with a smaller context window (docs/models.md, "
            "Batching)", ("convert-comics",)),
    Setting("commentaryNamesBatch", "The most commentary tracks one "
            "language-model request names from their opening introductions "
            "(the `commentary-names` task); fewer for a model with a smaller "
            "context window or a higher reasoning effort, since each carries "
            "its transcript (docs/models.md, Batching)",
            ("ingest-movies", "ingest-series")),
    Setting("bonusCategoryBatch", "The most unmatched extras of one film one "
            "language-model request sorts into Plex bonus folders (the "
            "`bonus-category` task); fewer for a model with a smaller context "
            "window (docs/models.md, Batching)", ("ingest-movies",)),
    Setting("subtitleAdsBatch", "The most subtitles one language-model request "
            "spots advert cues in (the `subtitle-ads` task); fewer for a model "
            "with a smaller context window (docs/models.md, Batching)",
            ("ingest-movies", "ingest-series")),
    Setting("paperCollectionBatch", "The most papers one language-model "
            "request files into Zotero collections at once (the "
            "`paper-collection` task); fewer for a model with a smaller "
            "context window (docs/models.md, Batching)", ("ingest-papers",)),
    Setting("llmJobs", "How many requests are sent to the model at once, "
            "over the whole run, a subagent (`llmSubagents`) counting as one. "
            "Whether the model is local is read off "
            "`llmUrl`: localhost, a private or Tailscale address, or a "
            "name on the LAN", _AI_CHAPTERS,
            "2 for a local model; no limit for a hosted one"),
    Setting("llmSubagents", "How many subagents the harness (`llmHarness`) "
            "runs at once for one request at no cost worth counting - a local "
            "model's spare lanes. A task whose request lists items that can be "
            "looked up apart (a series' episodes) tells the model it may share "
            "them out among that many (docs/models.md, Subagents). Each subagent "
            "holds one of `llmJobs` while the request runs, so with fewer free "
            "the model is told of fewer", _AI_CHAPTERS,
            "none: the model is not told of subagents"),
    Setting("llmRequestSeconds", "How long, in seconds, one request to a "
            "language model may take - a local model reading a long transcript "
            "spends minutes before its first word; `llmItemSeconds` can cut it "
            "shorter", _AI_CHAPTERS),
    Setting("llmRetries", "How many times a request that got no usable answer "
            "is sent again, waiting longer before each; not one through an "
            "agent harness that ran out of `llmRequestSeconds`",
            _AI_CHAPTERS),
    Setting("llmMaxSearches", "How many web searches one request to Claude "
            "may make, where its task may search; each is paid for",
            _AI_CHAPTERS),
    Setting("llmServerStartSeconds", "How long, in seconds, a model server a "
            "run starts itself (the roster's `serve`, docs/models.md) has to "
            "answer before the run goes on without it", _AI_CHAPTERS),
    # --- covers and images
    Setting("coverRecompressBytes", "A cover embedded in a track larger than "
            "this, in bytes, is recompressed to `coverJpegQuality`",
            _CONVERT_AUDIO + ("find-covers",)),
    Setting("coverJpegQuality", "The JPEG quality such a cover is "
            "recompressed to", _CONVERT_AUDIO + ("find-covers",)),
    Setting("bookImageRecompressBytes", "An e-book's image larger than this, "
            "in bytes, is scaled down and recompressed to `bookImageQuality`; "
            "a smaller one is left alone", ("ingest-books",)),
    Setting("bookImageQuality", "The quality such an e-book image is "
            "recompressed to", ("ingest-books",)),
    Setting("musicCoverAvifBytes", "A cover image of an album at least this "
            "large, in bytes, is converted to AVIF at `musicCoverAvifQuality`; "
            "a smaller one is copied as it is", ("ingest-music",)),
    Setting("musicCoverAvifQuality", "The AVIF quality such an album cover is "
            "converted at", ("ingest-music",)),
    # --- the largest an image is kept
    Setting("comicMaxResolution", "The largest a comic's pages are kept, unless "
            "`-m` says otherwise; larger ones are scaled down: a height "
            "(`2960h`), a width (`2000w`), a resolution (`300dpi`) or `none`",
            ("convert-comics",)),
    Setting("documentMaxResolution", "The same for the scans in a document",
            ("ocr-documents",)),
    Setting("imageMaxResolution", "The same for images", ("convert-images",),
            "unset, which is no limit"),
    # --- comic PDFs
    Setting("comicPdfExtensions", "The file suffixes that may be comic PDFs, "
            "space-separated", ("content-census",), "pdf"),
    Setting("comicPdfMinCoverage", "How much of a page, in percent, its one image has "
            "to cover for it to be a comic page", _COMICS),
    Setting("comicPdfMinPixels", "How wide and high a page image has to be, in pixels",
            _COMICS),
    Setting("comicPdfMinPageShare", "How many of a PDF's pages, in percent, have to be "
            "comic pages for it to be a comic", _COMICS),
    Setting("comicPdfMinDpi", "The lowest resolution a comic PDF is rendered at",
            _COMICS),
    Setting("comicPdfMaxDpi", "The highest resolution a comic PDF is rendered at",
            _COMICS),
    Setting("comicPdfFallbackDpi", "The resolution used where the PDF's own cannot be "
            "read", _COMICS),
    Setting("comicPdfJpegQuality", "The JPEG quality comic PDF pages are rendered at",
            _COMICS),
    Setting("comicEmptyPageLlm", "Whether small comic pages (under 40 KiB "
            "instead of the size-only 10 KiB cutoff) are shown to a vision "
            "model to judge whether they hold real comic-book content worth "
            "keeping rather than being blank, an intentionally-blank notice, "
            "just a page number, or a uniform colour (the `comic-page-check` "
            "task, see docs/models.md): a small rendered copy is sent to the "
            "model. When `off` or with no vision model, the existing 10 KiB "
            "size-only rule applies unchanged: `on` or `off`",
            ("convert-comics",), "on"),
    Setting("comicAdsLlm", "Whether, under -A, a comic's pages are shown in "
            "batches to a vision model to detect and drop advertisement and "
            "promotional pages — including series-overview grids of cover "
            "thumbnails and unofficial online distributor/scanlator pages "
            "(the `comic-ads` task, see docs/models.md): small rendered "
            "copies of the pages, their page range out of the total, and any "
            "chapter overlap are sent to the model. When `off` or with no "
            "vision model, no pages are dropped as ads: `on` or `off`",
            ("convert-comics",), "on"),
    Setting("documentAdsLlm", "Whether, under -A, a document's pages "
            "are shown in batches to a vision model to detect and drop "
            "advertisement and promotional pages — including series-overview "
            "grids of cover thumbnails and unofficial online "
            "distributor/scanner pages (the `document-ads` task, see "
            "docs/models.md): small rendered copies of the pages and their "
            "page range out of the total are sent to the model, and only a "
            "high-confidence ad verdict is dropped. Digitally signed PDFs "
            "are never modified. When `off` or with no vision model, no "
            "pages are dropped as ads: `on` or `off`",
            ("ocr-documents",), "on"),
    Setting("comicChapterLlm", "Whether, under -A, every page of a comic "
            "longer than `comicChapterMinPages` is shown to a vision model to "
            "find where the books it holds (an omnibus or anthology) or its "
            "chapters start, and their titles (the `comic-chapters` task, see "
            "docs/models.md): a small rendered copy of each page is sent to "
            "the model. What it finds is written into the .cbz as "
            "`comicChapterStyle` says: `on` or `off`", ("convert-comics",), "on"),
    Setting("comicContentsLlm", "Whether the chapter starts and titles the "
            "`comicChapterLlm` vision step read off a long comic's pages are "
            "handed to a model that looks at them as a whole (the "
            "`comic-contents` task, see docs/models.md), to settle the book's "
            "chapters and their titles, with what the web says it collects "
            "where the model can search it: the book's file "
            "name, the names of the folders it is in and of the comics beside "
            "it, the metadata in its ComicInfo.xml, and the titles read are "
            "sent to the model. When `off` or without an answer, the vision "
            "step's confident starts are written as they are: `on` or `off`",
            ("convert-comics",), "on"),
    Setting("comicChapterMinPages", "The page count a comic has to be over "
            "for convert-comics -A to look for its chapters "
            "(`comicChapterLlm`): a single issue has none worth finding",
            ("convert-comics",)),
    Setting("comicChapterStyle", "How the chapters convert-comics -A finds "
            "are written into a .cbz, comma-separated: `comicinfo` - a "
            "ComicInfo.xml whose page bookmarks are the chapters, read by "
            "ComicRack-style readers; `folders` - the pages in one folder per "
            "chapter inside the archive, which readers that list folders show "
            "as chapters. The pages keep their book-wide numbers either way, "
            "so a reader that reads neither keeps the order. A book that "
            "arrives with chapters of either kind keeps them, with or without "
            "-A. `off` writes none", ("convert-comics",)),
    Setting("comicPdfLlm", "Whether a PDF that the one-image-per-page rule did not "
            "call a comic - either near the threshold or with no single-image pages "
            "at all - is judged by a vision model (the `comic-pdf-judge` task, see "
            "docs/models.md): 2-3 rendered PDF pages and the file name are sent to "
            "it, and the verdict is cached so convert-comics and content-census "
            "agree: `on` or `off`", _COMICS, "on"),
    Setting("comicPdfCache", "Where those vision verdicts for PDFs are cached, keyed "
            "by each file's path, size and modification time", _COMICS,
            "`comic-pdf-verdicts.json` in the cache directory", tuning=True),
    # --- reading books aloud
    Setting("bookLanguageLlm", "Whether read-library asks a small language model "
            "when a book's metadata language and its text disagree or neither "
            "gives a confident answer (the `book-language` task, see "
            "docs/models.md): a ~2 KB excerpt and the book's title/metadata are "
            "sent to the model: `on` or `off`", _NARRATION, "on"),
    Setting("narrationHome", "The ebook2audiobook checkout read-library drives; `-c` "
            "overrides it", _NARRATION, "`~/ebook2audiobook`"),
    Setting("narrationLanguage", "The language a book is read in when its own cannot "
            "be found", _NARRATION),
    Setting("narrationFormat", "The format the engine writes an audiobook in",
            _NARRATION),
    Setting("narrationChannel", "The engine's channel layout", _NARRATION, tuning=True),
    Setting("narrationVramPerBookGB", "The GPU memory, in GB, each book read at once "
            "needs - which sets the default `-j`", _NARRATION),
    Setting("narrationEngineLanguages", "Which languages each engine speaks, as "
            "`engine:codes`", _NARRATION),
    Setting("narrationPythonMinMinor", "The oldest Python 3 minor version the "
            "engine's environment is built with", _NARRATION, tuning=True),
    Setting("narrationPythonMaxMinor", "The newest Python 3 minor version the "
            "engine's environment is built with", _NARRATION, tuning=True),
    Setting("narrationTorchcodecPairs", "Which torchcodec goes with which torch, for "
            "repairing a mismatch", _NARRATION, tuning=True),
    Setting("narrationSoundfileFallbackMark", "The text that marks the engine shim "
            "this package wrote", _NARRATION, "`_load_with_soundfile_fallback`", tuning=True),
    Setting("narrationProgressTail", "How much of the end of the engine's log, in "
            "bytes, is read for its progress", _NARRATION, tuning=True),
    Setting("narrationLosslessTolerance", "How far the engine's lossless copy may be "
            "from the book's length and still be found", _NARRATION, tuning=True),
    Setting("narrationVoiceFallbackNames", "The voice-sample names that mean \"any "
            "language\"", _NARRATION, tuning=True),
    Setting("audiobookLosslessFilters", "The ffmpeg filters the lossless copy of an "
            "audiobook is made with; empty for none", _NARRATION,
            "`dynaudnorm=f=150:g=15,afftdn=nf=-70`"),
    Setting("audiobookLosslessCompression", "The FLAC compression level of that copy",
            _NARRATION, "5"),
    Setting("voiceSampleMaxSeconds", "A voice sample longer than this, in seconds, is "
            "cut down to a stretch of speech", _NARRATION, tuning=True),
    Setting("voiceSampleSearchSeconds", "How much of a long sample's middle, in "
            "seconds, is searched for speech", _NARRATION, tuning=True),
    Setting("voiceSampleSeconds", "How long the stretch of speech taken is, in seconds",
            _NARRATION, tuning=True),
    Setting("voiceSampleMinSeconds", "The shortest stretch still taken, in seconds",
            _NARRATION, tuning=True),
    Setting("voiceSampleMaxGap", "The longest pause, in seconds, inside that stretch",
            _NARRATION, tuning=True),
    Setting("voiceSilenceNoise", "What counts as silence when looking for it",
            _NARRATION, tuning=True),
    Setting("voiceSilenceMinDur", "The shortest silence, in seconds, that counts",
            _NARRATION, tuning=True),
    Setting("voiceSampleRate", "The sample rate a prepared voice sample is written at",
            _NARRATION, tuning=True),
    Setting("voiceSampleCodec", "The codec a prepared voice sample is written in",
            _NARRATION, tuning=True),
    # --- naming
    Setting("coverName", "The name clean-folder-structure gives a folder's cover "
            "art: `folder` (the default) or `cover`, or empty for no rename at "
            "all - the art then keeps the name it came in under",
            ("clean-folder-structure",), "folder"),
    Setting("dateForm", "The form clean-folder-structure's -d writes a leading "
            "date in: `compact` (the default, `YYYYMMDD`) or `iso` "
            "(`YYYY-MM-DD`); -y sorts files that lead with a date in either "
            "form into their year", ("clean-folder-structure",), "compact"),
)

# Spelled like settings and not settings: what a command works out and hands
# to the commands, workers or engine it starts, overwriting whatever was
# there. Setting one changes nothing, so no page offers them.
INTERNAL = frozenset((
    "narrationPython", "narrationDevice", "narrationEnvReady", "narrationVerbose",
    "narrationVoiceMap", "narrationEngine", "censusVideoExtensions",
    "censusPageExtensions", "censusAllExtensions", "imageStatsFile",
    "imageGpuLane", "imageCropBoxes", "imageGpuLaneGray", "imageGrayPages",
    "imageGrayReasons",
    # The usage text a refusal prints after itself, which only a shell caller
    # ever set.
    "usage",
))

BY_NAME = {setting.name: setting for setting in SETTINGS}


def config_home() -> str:
    """The medialib configuration home: ``$XDG_CONFIG_HOME/medialib`` where
    that is set, ``~/.config/medialib`` where it is not - where the settings
    file and the user's profile files live."""
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".config")
    return os.path.join(base, "medialib")


def cache_home() -> str:
    """The medialib cache home: ``$XDG_CACHE_HOME/medialib`` where that is
    set, otherwise the platform's per-user cache directory (``~/.cache``,
    ``~/Library/Caches`` on macOS, ``%LOCALAPPDATA%`` on Windows)."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return os.path.join(xdg, "medialib")
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "").strip()
        base = local or os.path.join(os.path.expanduser("~"), ".cache")
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    else:
        base = os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "medialib")


def settings_file() -> str:
    """Where the settings file is, whether or not there is one."""
    named = os.environ.get(FILE_VARIABLE, "")
    if named:
        return named
    return os.path.join(config_home(), "settings")


def shipped_file() -> str:
    """The defaults file that ships with the package: the value each setting
    has beneath the environment and the user's own file."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "config", "settings.defaults")


@functools.cache
def shipped() -> dict[str, str]:
    """The shipped defaults, name to value."""
    return read_file(shipped_file())


# The words that turn an on/off setting off; anything else, or nothing, is on.
OFF_VALUES = frozenset(("off", "0", "no", "false"))


def switched_on(name: str) -> bool:
    """Whether the on/off setting ``name`` is on: unless it says off."""
    return shell_lower(os.environ.get(name, "on").strip()) not in OFF_VALUES


def value(name: str) -> str:
    """The value of a setting: the environment's - where the user's file was
    loaded into it - or else the shipped default, "" for one with neither.
    A blank value is no value, so the shipped default stands in for it."""
    return os.environ.get(name, "").strip() or shipped().get(name, "")


# The settings already warned about for holding no number, each warned about
# once a run rather than at every read.
_NOT_NUMBERS: set[str] = set()


def number(name: str, least: float = 0.0) -> float:
    """A setting that is a number: its value, or the shipped default where
    the one given is no finite number of at least ``least`` - which is said
    once, so a typo is not run with in silence."""
    text = value(name)
    try:
        found = float(text)
    except ValueError:
        found = math.nan
    if math.isfinite(found) and found >= least:
        return found
    default = shipped()[name]
    if name not in _NOT_NUMBERS:
        _NOT_NUMBERS.add(name)
        sys.stderr.write("==> WARNING: the %s setting is no number of %g or "
                         "more: %r - %s is used instead\n"
                         % (name, least, text, default))
    return float(default)


def read_file(path: str) -> dict[str, str]:
    """The assignments in a settings file, in its order.

    SettingsError for a line that is not one, naming the line.
    """
    found: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            if text.startswith("export "):
                text = text[len("export "):].lstrip()
            name, sep, value = text.partition("=")
            if not sep or not name.isidentifier():
                raise SettingsError("%s, line %d: not a name=value line"
                                    % (path, number))
            try:
                found[name] = shell_value(value, {**os.environ, **found})
            except ValueError as error:
                raise SettingsError("%s, line %d: %s" % (path, number, error)) from error
    return found


def shell_value(text: str, environ) -> str:
    """The value a shell gives ``name=<text>``.

    Read the way bash reads it, because the lines are copied out of a shell
    profile: what is single-quoted is taken as it is; what is double-quoted or
    not quoted at all has ``$NAME`` and ``${NAME}`` replaced from ``environ``
    and a backslash escaping the character after it; a ``~`` it starts with is
    the home directory; and the value ends at the first space not inside
    quotes, after which only a ``#`` comment may follow. ValueError for a
    quote left open, or for more than one word.
    """
    out: list[str] = []
    at, quote = 0, ""
    if text.startswith("~") and (len(text) == 1 or text[1] == "/"):
        out.append(os.path.expanduser("~"))
        at = 1
    while at < len(text):
        char = text[at]
        if quote == "'":
            if char == "'":
                quote = ""
            else:
                out.append(char)
        elif char == "\\" and at + 1 < len(text) and (
                not quote or text[at + 1] in '$`"\\'):
            out.append(text[at + 1])
            at += 1
        elif char == "$" and _variable(text, at + 1)[0]:
            name, length = _variable(text, at + 1)
            out.append(environ.get(name, ""))
            at += length
        elif quote == '"':
            if char == '"':
                quote = ""
            else:
                out.append(char)
        elif char in "'\"":
            quote = char
        elif char.isspace():
            rest = text[at:].strip()
            if rest and not rest.startswith("#"):
                raise ValueError("a value with spaces has to be quoted")
            break
        else:
            out.append(char)
        at += 1
    if quote:
        raise ValueError("a %s quote is never closed" % quote)
    return "".join(out)


def _variable(text: str, at: int) -> tuple[str, int]:
    """The name a ``$`` just before ``at`` refers to, and how many characters
    after the ``$`` it takes - ("", 0) where it refers to none."""
    if text[at:at + 1] == "{":
        end = text.find("}", at)
        name = text[at + 1:end] if end > 0 else ""
        return (name, end - at + 1) if name.isidentifier() else ("", 0)
    end = at
    while end < len(text) and (text[end].isalnum() or text[end] == "_"):
        end += 1
    name = text[at:end]
    return (name, end - at) if name.isidentifier() else ("", 0)


def readable_by_others(path: str) -> bool:
    """Whether another account can read the file. Windows keeps no such
    bits in a file's mode, and is not asked."""
    if os.name == "nt":
        return False
    return bool(os.stat(path).st_mode & (stat.S_IRWXG | stat.S_IRWXO))


def load(stream=None) -> None:
    """Read the settings file into this process's environment, under what
    the environment already says. Nothing to do where there is no file.

    The first thing every command does. A file that cannot be used ends the
    run: SystemExit, after saying why.
    """
    stream = sys.stderr if stream is None else stream
    path = settings_file()
    if not os.path.isfile(path):
        _apply_shipped()
        return
    try:
        values = read_file(path)
        secrets = [name for name in values
                   if name in BY_NAME and BY_NAME[name].secret]
        if secrets and readable_by_others(path):
            raise SettingsError(
                "%s holds %s and other accounts on this machine can read it - "
                "make it private first: chmod 600 %s"
                % (path, ", ".join(secrets), shlex.quote(path)))
    except (OSError, SettingsError) as error:
        stream.write("==> ERROR: %s\n" % error)
        from medialib.lib import errorlog

        errorlog.record("config", str(error), files=[path], stack=False)
        raise SystemExit(1) from error
    for name, value in values.items():
        if name not in BY_NAME:
            near = difflib.get_close_matches(name, BY_NAME, n=1)
            stream.write("==> WARNING: %s sets %s, which no command reads%s\n"
                         % (path, name, " - did you mean %s?" % near[0] if near else ""))
        os.environ.setdefault(name, value)
    _apply_shipped()


def _apply_shipped() -> None:
    """The shipped defaults, beneath everything else, so a tool a command
    starts sees them as the command does."""
    for name, default in shipped().items():
        os.environ.setdefault(name, default)


def page() -> str:
    """docs/settings.md, as the registry says it."""
    from medialib import commands

    lines = [
        "# Settings",
        "",
        "Every setting is an environment variable. A command finds it in the",
        "environment it was started in, or in the settings file",
        "`~/.config/medialib/settings` (`$XDG_CONFIG_HOME/medialib/settings` where",
        "that is set) - one `name=value` per line, the way a shell profile writes",
        "it, `export` and quotes allowed. The environment wins, so one run can",
        "override the file without editing it. Beneath both is the file that ships",
        "with the package, `medialib/config/settings.defaults`, whose values the",
        "Default column prints.",
        "",
        "Every command that takes options can override a setting for one run",
        "with `-x name=value`, repeatable: the value lands in the run's",
        "environment and wins over the file. A secret is not taken there - the",
        "file is where it goes.",
        "",
        "A setting named `…Llm` turns off one step that asks a language model.",
        "Such a step runs only when the command was given `-A`",
        "([models](models.md#asking-for-it--a)), so `on` means \"under `-A`\".",
        "",
        "A file that holds a secret (marked below) must be readable by you alone -",
        "`chmod 600` - or every command refuses to start. A name in the file that",
        "no command reads is warned about.",
    ]
    header = ["", "| Setting | What it does | Default | Read by |", "| --- | --- | --- | --- |"]

    def row(setting: Setting) -> str:
        if set(setting.commands) == set(commands.COMMANDS):
            read_by = "every command"
        else:
            read_by = ", ".join("`%s`" % command for command in setting.commands)
        return "| `%s`%s | %s | %s | %s |" % (
            setting.name, " (secret)" if setting.secret else "",
            setting.about.replace("|", "\\|"),
            shipped().get(setting.name, setting.default).replace("|", "\\|"),
            read_by)

    ordered = sorted(SETTINGS, key=lambda one: one.name.lower())
    lines += header + [row(setting) for setting in ordered if not setting.tuning]
    lines += ["", "## Tuning and testing", "",
              "These are read too, but the defaults are what the commands are",
              "built and tested with."]
    lines += header + [row(setting) for setting in ordered if setting.tuning]
    return "\n".join(lines) + "\n"
