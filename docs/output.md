# What a run prints

Every command says the same kinds of things in the same places, and takes the
same two options for how much of it to say.

| | `-q`, `--quiet` | default | `-v`, `--verbose` |
| --- | --- | --- | --- |
| **Progress** — one line per step or item, the live status row, the closing figures | — | ✓ | ✓ |
| **Warnings** | — | ✓ | ✓ |
| **Why** — the reason behind each choice: skipped, picked this profile, retried | — | — | ✓ |
| **Errors**, and the files a run left alone to keep them safe | ✓ | ✓ | ✓ |
| **Results** — a report, a query's table, a preview of what would change | ✓ | ✓ | ✓ |

`-v` and `-q` together are refused. A command that starts another one hands its
level down, so a child says as much as its parent. The exception is a child that is only
a step, such as `transcribe-audio` hearing how chapters begin: the parent announces the
step, and the child's own progress is shown under `-v`. Its warnings and errors always are.

What a language model was asked is added up in the closing figures; `-v` says it after
each request too, in the commands that name chapters and look for covers.

**Under `-v`, the run's lines carry a clock** - the time each was said - so
which step is the slow one reads off the output instead of a stopwatch.
`ingest-movies` and `ingest-music` carry it at the default verbosity too: they
are the runs a missing minute hides in.

## Phases

The commands that work in phases - `ingest-movies`, `ingest-series` and
`clean-folder-structure` - open each one with a `Phase:` line, and that line
says which of four situations the phase is in:

| The phase is | default | `-v` |
| --- | --- | --- |
| **left out** — omitted with `-o`, turned off by a setting, or never asked for by its option (`-r`, `-A`) | — | `Phase: … - OMITTED (-o junk)`, `Phase: … - not opted in (-r)` |
| **missing what it needs** — a tool or a key it was chosen for is not there | `Phase: … - SKIPPED (curl is not installed)` | ✓ |
| **chosen, with nothing to do** | `Phase: … - nothing to do` | ✓ |
| **chosen, with work to do** | `Phase: …` | ✓, and `Phase: … - done in 1m02s` at its end |

So a default run names only the phases that did something, or that should
have and could not. A phase that finds its work as it goes says its line
when it first has something to say, or first changes a file - not before -
and one that ends having done neither says `nothing to do`.

`convert-video` works file by file rather than in phases, but its startup
summary holds to the same discipline: a default run is told what is in
effect - each option chosen, and why, briefly - and what a knob never asked
for would do is silent until `-v`, which names those on one row along with
the ladders and the full reason behind a policy. What a file rules out is
said when that file is prepared.

## The tools a command runs

ffmpeg, whisper, yt-dlp and the rest never print while they work: several run at
once, and their lines would land in each other's. What each one says is kept,
and a tool that succeeds is never heard from.

A tool that fails is replayed under the error, as one block:

- **default** — its last lines
- **`-v`** — the command that was run, its first lines and many more of its last;
  the tool itself is also asked to say more (ffmpeg at `-loglevel verbose`,
  yt-dlp with `--verbose`)
- **`-q`** — the error line alone

Either way the whole of it is kept in the run's error log (below), and the
block ends with that file's path. When the tool's own lines name a likely
cause — a full disk, memory running out, a site refusing the request — or it
was killed outright, the way the out-of-memory killer does, the block says so
in a `likely cause:` line. Keys, tokens and passwords are starred out first, in
the block and in the file.

A tool whose exit status cannot be trusted — whisper exits 0 after running out
of GPU memory — is judged by what it made instead, and replayed the same way
when that falls short.

A tool that succeeds is not heard from, with one exception: one that says it
met a damaged input and carried on anyway. ffmpeg exits 0 after decoding
broken frames (`Error while decoding stream`, `Header missing` in an mp3,
`moov atom not found`), or after writing an empty output, and the result may
have gaps or glitches that nothing else would catch. That earns one
`WARNING:`, the first such line and how many more there were, and the lines are
kept in the error log. The rest of what ffmpeg warns about is left out: most of
it is harmless, and repeating it would bury what is not.

## The exit status

| Status | Meaning |
| --- | --- |
| `0` | everything asked for was done |
| `1` | the run was refused, or at least one item failed |
| `130` | the run was stopped (see [file-safety.md](file-safety.md)) |

One item that fails does not stop the others: the run works through the rest,
names what failed at the end and exits `1`. That holds for every command
(`convert-and-concat` leaves a book out rather than join it from part of its
tracks). An item passed over on purpose — already done, holding nothing to
convert, a cover that nothing was found for — is not a failure.

## The error log

Every error a run reports is also kept, in `logs/error/` in the
[medialib data directory](../README.md), one file per run,
named for when it started, the command and its process id:
`logs/error/20261105-140211-convert-audio-4242.log`. The file is only made when
the first error arrives, so a clean run leaves nothing there. The workers a run
fans out to and the commands it starts write into the same file.

The console stays short — one line, or a tool's last lines — and the file holds
the long form, one record per error:

- when it happened, to the millisecond and with the UTC offset;
- what kind of error it is, and what that kind means;
- the command line the run was started with, its start time and folder, and
  which process the error came from;
- the item being worked on and the input file it stands for, on the hard drive;
- every file involved, each marked as there or not, and those in the RAM
  scratch with the hard-drive file they were made from — an archive unpacked
  into RAM, a track copied there — so the culprit can still be found after the
  scratch is gone;
- for a third-party tool: its command line, how it ended, the likely cause, the
  place in the commands it was run from, and everything it printed that was
  kept;
- for a crash: the Python traceback. The console prints one line for a crash
  and where the traceback was kept; `-v` prints the traceback too, and so does
  any run whose error log could not be written.

Every tool that does work is covered, not only the long ones whose output the
console replays: an image conversion, a page rendered from a PDF, an archive
unpacked, a remux, a subtitle sync, a copy. A tool a command only asks a
question of — a probe of a file's length or codec, a version check — is left
out, since its failing is usually the answer. A command started by another, the
way convert-comics runs convert-images over each book, writes into the same
file, and its records name what the first command was working on: a page that
fails is traced back to its comic.

Nothing is ever deleted from `logs/error/` by the commands.

These are the kinds of error a run keeps, and each is also said on the console:

| Kind | Severity | When |
| --- | --- | --- |
| `usage` | error | the command line was refused: an unknown option, a bad value, a missing argument |
| `input-missing` | error | the input folder or file does not exist |
| `input-unusable` | error | the input folder is empty or holds nothing the command works on |
| `output-inside-input` | error | the output folder sits inside the input folder |
| `config` | error | the settings file cannot be read, or holds a secret and is not private |
| `tool-missing` | error | a tool the command needs is not installed or not on PATH |
| `tool-failed` | error | a third-party tool exited non-zero or was killed |
| `tool-not-started` | error | a third-party tool could not be started at all |
| `tool-bad-output` | error | a third-party tool exited 0 but what it made falls short |
| `tool-skipped` | warning | a tool failed and the command skipped that step, not the item |
| `tool-warning` | warning | a tool succeeded but reported a damaged input or an empty output |
| `output-check` | error | an output was made but failed the command's own check, such as its length |
| `worker-died` | error | a worker process ended abnormally and its item was not finished |
| `disk-full` | error | a write failed because the disk or the RAM scratch is full |
| `out-of-memory` | error | the machine or the GPU ran out of memory |
| `permission` | error | a file could not be read or written: permission denied, read-only filesystem |
| `crash` | error | an unexpected Python exception stopped the command |
| `error` | error | any other error a command reports |

Help pages, a run with no arguments, and an interrupt are not errors, and
leave nothing in the log.

When a run ends with error records that no built-in cause matched, it can ask
a language model (the `error-triage` task — see [Language models](models.md))
for a concise likely cause and next step for each unique unmatched error,
printed on standard error and appended to the error log. Because error logs
hold library paths, `error-triage` prefers a local model. The triage is
strictly advisory — it never retries a command, deletes a file or changes the
run's exit code — and is turned off with `errorTriageLlm=off`.

## The info log

What a run says on the console is also kept, in `logs/info/`, one file per
run under the same name as its error log:
`logs/info/20261105-140211-convert-audio-4242.log`. Each line is stamped to
the millisecond with the process that said it, and the file opens with the
command line, when and where it started, and the level it keeps. Like the
error log, it is made only when the first line arrives, and the workers and
the commands a run starts write into the same file.

How much it keeps is the `infoLogLevel` setting, chosen apart from `-q` and
`-v`, so a run can be quiet on the console and still keep everything:

| `infoLogLevel` | Keeps |
| --- | --- |
| `off` | nothing; no file is made |
| `quiet` | errors and results — what `-q` prints |
| `normal` (the default) | progress, warnings, errors and results — what a run prints by default |
| `verbose` | that, and the reason behind each decision — what `-v` prints |

A tool's replayed output and a crash's traceback are not repeated here: they
are in the error log. Nothing is ever deleted from `logs/info/` by the
commands.

## Model sessions

A request sent to a language model through an agent harness
(`llmHarness`) is a session in that harness, deleted as soon as its
answer is read so the harness's own list stays yours. Just before, it is
exported into `logs/llm/`, in a folder with the run's name -
`logs/llm/20261105-140211-generate-chapters-4242/` - one JSON file per
request, as the harness writes it: the prompt, every tool the model called,
the pages it fetched and its answer. That is where to look to see whether a
model really searched, and what for. Keys are starred out as in the other
logs, but the transcript is in there. Nothing is ever deleted from
`logs/llm/` by the commands.

## Where it goes

Results go to standard output: a report's name, a query's table, the calls a
preview would make. Everything else — progress, warnings, errors, a failed
tool's replay — goes to standard error, beside the status row it shares the
screen with. So `command > results.txt` keeps the results and still shows the
run.

## Overwriting a report

A report named after the folder given would be replaced by a second run over
it. When the report is already there, the run asks before it does anything;
only `y` overwrites. The answer is read from standard input: a run with
nothing on it keeps the old report and stops, and `echo y |` in front of the
command says yes.
