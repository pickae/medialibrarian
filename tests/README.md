# Test tiers (what needs real media, and what does not)

The suite keeps to **four tiers** along one axis: how much of the world is real.
They are pytest markers, not directories, so a test that is mostly pure with one
disk assertion does not have to pick a side, and the tree mirrors the code under
test instead.

| Marker | Disk | File contents | External tools |
| --- | --- | --- | --- |
| `pure` | no | — | none |
| `fs` | real directories | empty (`touch`ed) | none |
| `stubbed` | real directories | real, small | a recording stub on `PATH` |
| `media` | real directories | real media | the real heavy tools |

**Operationally there is one gate: real media or not.** `pure` / `fs` /
`stubbed` are authoring distinctions — nobody runs "only the tests that avoid
disk" — and all three are in the default run. `media` encodes video and needs a
machine's worth of tools, so it is opt-in and never runs by accident.

The `media` fixture is *generated, not committed*: ffmpeg synthesises a real
HDR10 clip (10-bit, PQ, BT.2020, mastering-display + MaxCLL) in a fraction of a
second, and 24 hand-written container bytes make a clip *claim* Dolby Vision it
does not have. The one committed fixture is the subtitle pairing in
`tests/data/subtitleSync/`, where the cue timings are real but every line of text is replaced by `line N` — timings are all ffsubsync looks at, and
synthetic ones alias.

## Running the suite

```bash
pip install -e ".[test]"  # pytest and pytest-xdist
pytest                    # everything but media, across worker processes
pytest -m media           # the real-tool tier: ffmpeg, mkvmerge, dovi_tool, ...
pytest -m 'fs or pure'    # one tier, when narrowing something down
pytest -n 0 tests/lib/test_cubes.py   # serially: for --pdb, or one small file
```

`-m 'not media' -n auto` is the default, set in `pyproject.toml`, so a plain
`pytest` can never start encoding video and always runs in parallel.

Two rules keep the suite safe to run concurrently, and neither is left to
review: `tests/conftest.py` points every environment knob that names a place to
work at the test's own directory, and `tests/test_self_containment.py` walks the
syntax tree of every test file and fails one that creates something under a
shared root. The same fixture points `ffmpegLadder` at an empty directory, so
the builds the host keeps in `/opt/ffmpeg/bin`, `/usr/local/bin`, `/usr/bin` or
`~/.local/bin` are never the answer to which ffmpeg a case runs: only the one on
the case's own `PATH` is.

`-n` is worth it: most of the wall clock is starting child processes — the
~1460 cases under `tests/cli` each start a command — which is the shape that
parallelises best. The macOS job in CI is where it counts most, that being the
host where starting a process is dearest.

`auto` is not xdist's one worker per core. `tests/conftest.py` starts half the
logical cores on a desktop, because each command under test sizes its own pool
from the same core count, and a worker per core pegs every core and freezes the
desktop without finishing any sooner. Under CI (`CI` set) it is every core.
`PYTEST_XDIST_AUTO_NUM_WORKERS=N` overrides both, and an explicit `-n N` wins
over all of it.

Cases run in the order they are collected, and `tests/cli` sorts first, so a
run starts with the process-heavy cases and ends on the pure ones. Nothing
reorders them deliberately: xdist hands cases out as workers free up, which
already keeps the cores busy. That order is also close to the best one for the
wall clock - the longest cases start first and the short ones fill the end - and
shuffling it was measured to lose: with `pytest-randomly` on a 20-thread laptop
the default run took 4:38-5:06 over three seeds against 3:54 in order, with an
identical set of failing cases every time. The search for a case that passes
only because of what ran before it is left to CI instead: once a week the Linux
job runs shuffled, with the seed in its header, and
`pytest --randomly-seed=<seed>` (with `pytest-randomly` installed) replays it.

## A green run is a whole run

A runner counts what it discovers, so "all passed" does not by itself say the
suite ran. Two questions are asked of a whole-suite run: every `test_*.py` under
`tests/` has to hand over at least one case, and the total has a floor under it
for the files that are gone from disk entirely.

`tests/conftest.py` asks them at collection time and *refuses* — the run stops
with an `ERROR:` naming what is missing, before anything executes. Under `-n` it
cannot: that hook runs in the workers and never on the controller, and a worker
that raises there disagrees with its siblings about what was collected, which
xdist reports as an `INTERNALERROR` naming an unrelated case. The controller
cannot stand in, because the ids xdist offers it have already been through `-m`,
so the media-only files would read as missing ones.

So `tests/test_suite_is_whole.py` asks the same two questions as a *case*,
sharing conftest's wording. That holds however the run was started; what it
gives up is stopping first, which is why the refusal stays where it can be had.
Serially both are live and the refusal simply gets there first.

All of it is skipped when you ask for part of the suite by path
(`pytest tests/lib`), and none of it is affected by `-k` or `-m`, which narrow
what runs rather than what is collected.

## Where things are

```
tests/
  conftest.py      the isolation every test gets
  blackbox.py      starting a command as a child, and stubbing the heavy tools
  test_*.py        what is about the package as a whole
  cli/  lib/       one module per module under test
  treefiles.py     the `.tree` fixture format: a folder's whole shape as one
                   comparable value, shared by the two commands recorded in it
  data/            what the tests READ: the 261 recorded pages under
                   cliContract/, the cue, name-cleaning, movie-matching,
                   series-layout, gap, server-name, chapter-title,
                   PDF-outline, disc, caption and subtitle fixtures,
                   the shared tool stub,
                   and the Dolby Vision claim injector
```

## What is recorded rather than written

Three sets of fixtures are recordings of something real, and each has an
environment variable that rewrites it. **Regenerating is a decision, never the
way to make a red case green**: a fixture that "needs" rewriting is a bug until
the diff proves otherwise.

| Fixture | Rewritten by | A recording of |
| --- | --- | --- |
| `data/cliContract/` | `REGEN=1` | every command's help, no-args, unknown-flag and missing-path pages |
| `data/nameCleaning/` | `clean-folder-structure -s` | real folders that were wrong, and the layout the cleaner leaves |
| `data/movieMatching/` | `REGEN=1` **and network** | what TheMovieDB really answers, and the library `ingest-movies` leaves |

The third of them is the odd one out, because what it records is not this
repository. The matching rule is unit-tested against a catalogue written for the
case, which can say whether the rule is right and cannot say whether the
*service*, asked the way `tmdblookup` asks it, hands back something the rule
settles - TMDb's alternative titles, which countries it recorded a release in,
and what its search puts first for a common word are facts about TMDb that no
fixture written here can discover.

So `tests/lib/test_tmdblookup_recorded.py` runs its cases against the live
service once and commits the requests, the responses and the two layouts:

```bash
REGEN=1 tmdbApiKey=<key> pytest tests/lib/test_tmdblookup_recorded.py
```

A plain run replays that recording and never reaches the network - a question
the recording has no answer to fails the case rather than going online, so the
suite stays offline, fast and the same on every host. Re-recording is how a
change on TMDb's side becomes a diff to read rather than a library quietly
renamed wrong.

**Replaying needs no key**, which is why these are an ordinary part of the
default run rather than an opt-in tier like `media`: CI has no TMDb key and does
not need one. Only `REGEN=1` talks to the service, and it refuses to run without
a key rather than recording a file of nulls and committing it as though it were
answers.

Three states, deliberately different:

| On disk | What a run does |
| --- | --- |
| the whole recording | replays it, offline |
| no recording at all | **skips**, naming the command that makes one |
| a recording with holes in it | **fails** - that is a committed fixture gone missing |

The skip is the one concession to the rule below that a missing prerequisite
should fail rather than skip. A branch where nobody has run `REGEN=1` yet is not
a defect, and reddening a run that has no key to fix it with helps nobody. It is
paid for: the layouts that went *in* are committed, need no recording, and are
asserted in every run on every host, so the file never goes entirely quiet and
the per-file floor keeps meaning something.

**Those cases are the one place in the suite that names real films**, because
the point of them is the catalogue and an invented title is not in it. They are
silent-era work long in the public domain, which is also where the matching is
hardest. Everything else in the suite uses invented names and should stay that
way.

The package ships without any of it: `medialib/` is the wheel, `tests/` is the
repository.

The rest are shaped like real material and have invented names or placeholder
words, so there is nothing to rewrite them from: a change to one is made by hand,
with its answer.

| Fixture | What is real in it |
| --- | --- |
| `data/seriesLayout/` | how libraries and downloads name seasons, episodes and extras |
| `data/gaps/` | the kinds of runs a library has, and their gaps |
| `data/serverNames/` | how the versions of one film are named, as downloaded and for Plex |
| `data/chapterTitles/` | how the chapters of a collection of novels are titled, and the times in a published chapter list |
| `data/pdfOutline/` | where the words of a book's contents and headings stand |
| `data/discInfo/` | MakeMKV's lines for a disc with a film in two cuts |
| `data/captions/` | the timing and markup of speech-recognition captions |
| `data/assSubtitles/` | the timing and markup of a styled subtitle |

## Host prerequisites

The suite assumes the Linux environment the commands themselves target — GNU
coreutils/findutils, a tmpfs at `/dev/shm`, and a UTF-8 locale (pinned to
`C.UTF-8` where available). On top of that:

- the default run needs only small tools: `tree`, `jq`, `zip`/`unzip`, `iconv`,
  `md5sum`, `realpath`, `xargs`, plus the `flock` the commands under test use for
  their own progress counters. No real media and no heavy external tool.
- `-m media` needs the real ones: `ffmpeg`/`ffprobe` built with `libx265`,
  `mkvmerge`, `mediainfo`, `dovi_tool`, `ffsubsync`, `mutagen`. **`mkvmerge`
  cannot be substituted:** a raw HEVC elementary stream carries no timestamps,
  so ffmpeg's Matroska muxer refuses it and writes a corrupt file, with or
  without `-r` / `-fflags +genpts`.

A missing prerequisite fails the test that needs it rather than being skipped
quietly, so a green run always means the suite really ran.

### Off Linux

**macOS** is a POSIX host, so the whole default run is expected to work there —
bash stubs, symlinks, signals and all — and CI runs it (`macos` in
`.github/workflows/ci.yml`, gating like the Linux jobs). What it does *not* have is glibc, and three cases turn on that: the
`C.UTF-8` locale, which `conftest.py` assembles from `LC_COLLATE=C` and a UTF-8
`LC_CTYPE` instead; `iconv`, which is GNU libiconv there and spells accents out
rather than dropping them, so `normalize_title` folds in Python (one case holds
the two paths to the same answers); and the codepoints that make `iconv` *give
up*, which two cases ask this host about before asserting on.

What a Mac cannot do *skips* there rather than fails: a case that links a host
tool macOS does not ship (`flock`, `timeout`), and the handful that need a
case-sensitive filesystem (`conftest.needs_case_sensitive_fs`). On Linux a
missing tool still fails, because that job installs every one.

It has no `/proc` either. `pausecontrol` reads it where there is one and falls
back to `kill -0` and `pgrep -P`, and the cases that ask whether an encoder was
stopped or released take the same two rungs (`ps -o stat=` for the state
letter, which is `T` for stopped on both; signal 0 for liveness, where a
refusal counts as alive) — reading `/proc/<pid>` off Linux answers "no such
process" for a live one, so a case asserting the encoders were *gone* would
pass without testing anything. The cases that want a pid with nothing behind
it reap a child of their own rather than reading `/proc/sys/kernel/pid_max`.

**Windows** runs the `pure` tier and `test_ramscratch.py`, which is what CI
runs there. The rest fails for reasons that belong to the platform and not to
the code: the stubbed tier's tools are `#!/usr/bin/env bash` scripts, several
fixtures need a symlink (which needs Developer Mode or an elevated shell), and
a great many recorded values are paths spelled with `/`. Those are known and
not worth chasing — WSL2 is the answer there.

## Still needs real media (not synthesisable)

What a generated or anonymised fixture cannot drive, listed so the gap is
explicit rather than assumed:

- a genuine **dual-layer Dolby Vision profile 7 RPU**. No encoder produces one,
  so that it really converts to profile 8.1 and plays as DV still rests on
  manual verification. The *other* Dolby Vision outcome — a container claiming
  DV over a video with no RPU — needs no RPU to reproduce and is asserted in the
  media tier;
- the **AVIF encode** quality of the comic and image conversions;
- **whisper** transcript quality, and how well **ffsubsync** aligns against real
  *audio* (its VAD path). That is model output, which no fixture can stand in
  for. ffsubsync's *interface* — which flags it has, that it reports a refused
  alignment as `low-quality alignment` while still exiting 0, and that
  `--log-dir-path` writes that record unwrapped — is asserted against the real
  binary in the media tier, on subtitle fixtures that need no video at all.
