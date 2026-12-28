"""generate-chapters: an input tree of spoken-word audio and video, given
chapter files - start times and titles - worked out by a language model from a
transcript of what is said.

Two phases, run one after the other over the whole tree. The first is
transcribe-audio's, run as that command for every input that has no transcript
yet: the transcripts land in the output folder beside the chapter files, so a
rerun pays for neither again. A transcript some other recogniser wrote is used
as it is, from the output folder or from beside the input. The second asks the
model the roster gives (medialib/lib/llmroster.py) for the chapters, in the
two passes medialib/lib/aichapters.py describes. With a hosted model the two
overlap: each file is chaptered as soon as its transcript is there.

Each file's chapters are followed by the model's account of them, a pass at a
time: requests, wall-clock seconds, and the tokens written with tokens a
second, where the model reports them (a Chat Completions server's usage, the
Claude API, the steps of an opencode session). A run of several files ends
with the same added up.

Nothing in the input is touched unless -w asks for the chapters in it as well:
then each input takes its chapter file in place, without being re-encoded, or
beside it when its format has no place for chapters. A
chapter file is the OGM list mkvmerge, ffmpeg's ingest and convert-audio all
read; convert-audio's -C writes the same chapters straight into what it encodes.
"""

import os
import shutil
import sys
from collections.abc import Collection

from medialib import commands
from medialib.launch import launch
from medialib.lib import (
    aichapters,
    aicontents,
    chapterimprove,
    chapteropenings,
    chapterphases,
    chapters,
    clioptions,
    enums,
    instructions,
    llmclient,
    llmroster,
    ramscratch,
    redo,
    runlog,
    safety,
    tooldeps,
)

CREDITS = "chapter spoken-word audio with a language model"

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>

Each input gets a chapter file and a transcript in <outputDir>, in the same
sub-folder structure:
    <inputDir>/a/show.mp3    ->   <outputDir>/a/show.chapters.txt
                                  <outputDir>/a/show.srt
A transcript already in <outputDir>, or beside the input, as .srt, .vtt, .tsv,
.json or .lrc, is used instead of transcribing again. With -w each input
takes its chapters in as well, without being re-encoded.

The language model is the roster's choice for the chapters task (see
docs/models.md): any server speaking the OpenAI chat protocol (local or
hosted) or Claude.

Options:"""

# What -R does again.
REDO_PARTS = (redo.CHAPTERS,)

OPT_SPEC = """
h |  | Print this help page.
{redo}
O | <phases> | With -A: only these, comma-separated. add-chapters gives
                    chapters to the inputs that have none; improve-chapters
                    takes the chapters of those that have some and makes their
                    titles better: chapters that are only numbered get the
                    names read out where they start. Without -O every
                    input gets new chapters.
m | <minutes> | The shortest chapter, in minutes; a fraction is allowed,
                    0.5 being thirty seconds. Without it the opening of one
                    of several episodes may be shorter.
                    Default {minimum}
l | <minutes> | The length of chapter the model is steered towards.
                    Default {typical}
w |  | Write the chapters into the input files too, replacing the
                    chapters they hold and keeping everything else; the
                    audio is not re-encoded. A format with no place for
                    chapters (raw AAC, WAV) gets the chapter file beside it
                    instead. Chapter files already made are written in
                    without asking the model again.
P | <text> | Your own instructions for the chapters: where they start and
                    how they are titled, e.g. "a chapter per speaker, titled
                    with their name and topic". The model then reasons at
                    medium effort and may search the web where it can.
""".format(redo=redo.option(REDO_PARTS), minimum=aichapters.DEFAULT_MIN_MINUTES,
           typical=aichapters.DEFAULT_TYPICAL_MINUTES)

OPT_CHECKS = """
m | posNum | shortest chapter
l | posInt | chapter length
"""

OPT_VARS = "R:redo O:onlyPhases m:minMinutes l:typicalMinutes w:embed P:instructions"
OPT_COLUMN = 20
OPT_LONG = "h:help R:redo O:only m:min-length l:length w:write-into P:prompt"

# What a chapter file is called beside the transcript.
CHAPTER_SUFFIX = chapters.SIDECAR_SUFFIX


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
        credits=CREDITS,
        tail="\n",
    ))


def _inputs(input_dir: str) -> list[str]:
    """Every audio and video file under the input, as relative paths, in
    path order."""
    wanted = {e.lower() for e in (list(enums.AUDIO_EXTENSIONS)
                                  + list(enums.LOSSLESS_AUDIO_EXTENSIONS)
                                  + list(enums.VIDEO_EXTENSIONS))}
    found = []
    for parent, _dirs, names in os.walk(input_dir):
        for name in names:
            if os.path.splitext(name)[1].lstrip(".").lower() in wanted \
                    and os.path.isfile(os.path.join(parent, name)):
                found.append(os.path.relpath(os.path.join(parent, name), input_dir))
    return sorted(found)


def main(argv: list, program: str = "generate-chapters",
         script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status

    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1
    input_dir, output_dir = paths
    if not os.path.isdir(input_dir):
        clioptions.refuse_missing_dir(declaration, result.positionals[0])
        return 1

    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None:
        return 1
    phases = chapterphases.typed(declaration, result, result.values["onlyPhases"])
    if phases is None:
        return 1
    given = result.values["minMinutes"]
    min_minutes = float(given) if given else None
    typical = int(result.values["typicalMinutes"] or aichapters.DEFAULT_TYPICAL_MINUTES)
    embed = "w" in result.given

    try:
        return _run(program, script_dir or commands.script_dir(), input_dir,
                    output_dir, parts, min_minutes, typical, embed, phases)
    finally:
        ramscratch.run_exit_cleanup()


def _run(program: str, script_dir: str, input_dir: str, output_dir: str,
         parts, min_minutes: float | None, typical: int,
         embed: bool = False, phases: Collection[str] = ()) -> int:
    inputs = _inputs(input_dir)
    if not inputs:
        return safety.fail_no_relevant_input(
            input_dir, "audio files (%s) or video files (%s)"
            % (enums.extension_list(list(enums.AUDIO_EXTENSIONS)
                                    + list(enums.LOSSLESS_AUDIO_EXTENSIONS)),
               enums.extension_list(list(enums.VIDEO_EXTENSIONS))))
    if embed and any(relative.lower().endswith(chapters.MATROSKA_SUFFIXES)
                     for relative in inputs) \
            and tooldeps.require_tools("writing chapters into Matroska (-w)",
                                       ["mkvpropedit"]):
        return 1
    if tooldeps.require_tools(program, ["ffprobe"]):
        return 1

    better: list[str] = []
    if phases:
        having = {relative for relative in inputs if chapterphases.has_chapters(
            os.path.join(input_dir, relative))}
        for relative in inputs:
            if (chapterphases.IMPROVE if relative in having
                    else chapterphases.ADD) not in phases:
                runlog.say("left alone, %s chapters: %s\n"
                           % ("has" if relative in having else "has no", relative))
        inputs = [relative for relative in inputs
                  if (chapterphases.IMPROVE if relative in having
                      else chapterphases.ADD) in phases]
        better = [relative for relative in inputs if relative in having]

    def chapter_file(relative: str) -> str:
        return os.path.join(output_dir, os.path.splitext(relative)[0] + CHAPTER_SUFFIX)

    def has_chapter_file(relative: str) -> bool:
        return os.path.isfile(chapter_file(relative)) \
            and os.path.getsize(chapter_file(relative)) > 0

    again = redo.Redo(program, script_dir, parts, (input_dir, output_dir))
    there = [relative for relative in inputs if has_chapter_file(relative)]
    todo = [relative for relative in inputs if relative not in there
            or again.again(redo.CHAPTERS, os.path.join(input_dir, relative))]
    # Only -w over chapter files already made needs no model at all.
    llm = titler = None
    better = [relative for relative in better if relative in todo]
    missing = [relative for relative in todo if relative not in better]
    if missing:
        llm = aichapters.model(program)
        if llm is None:
            return 1
    if better:
        titler = llmroster.require(program, llmroster.CHAPTER_TITLES)
        if titler is None:
            return 1
        instructions.announce([llmroster.CHAPTER_TITLES])
    os.makedirs(output_dir, exist_ok=True)
    safety.init_abort_flag()
    safety.trap_run_abort()
    ramscratch.init_ram_base()
    for relative in inputs:
        if relative not in todo:
            runlog.say("already present: %s\n" % relative)
    again.announce(redo.CHAPTERS, [os.path.join(input_dir, relative)
                                   for relative in there])
    failed = _improve(script_dir, input_dir, output_dir, better, titler,
                      chapter_file, again) \
        if better else 0
    if missing:
        failed |= _chapter(program, script_dir, input_dir, output_dir, missing, llm,
                           min_minutes, typical, chapter_file, again)
    again.finish()
    if embed:
        failed |= _write_into(input_dir, [relative for relative in inputs
                                          if has_chapter_file(relative)],
                              chapter_file)
    return failed


def _transcript(input_dir: str, output_dir: str, relative: str) -> str:
    """The transcript an input has already, in the output or beside it, else ""."""
    stem = os.path.splitext(relative)[0]
    return (aichapters.find_transcript(os.path.join(output_dir, stem))
            or aichapters.find_transcript(os.path.join(input_dir, stem)))


def _improve(script_dir: str, input_dir: str, output_dir: str,
             relatives: list[str], llm, chapter_file, again: redo.Redo) -> int:
    """A chapter file for each of ``relatives`` with the chapters it holds,
    their titles made better. 1 when any could not be written."""
    failed = 0
    changed = 0
    audio = {e.lower() for e in (*enums.AUDIO_EXTENSIONS,
                                 *enums.LOSSLESS_AUDIO_EXTENSIONS)}
    openings: dict[str, dict[int, str]] = {}
    for relative in relatives:
        safety.exit_if_aborted()
        if os.path.splitext(relative)[1].lstrip(".").lower() in audio:
            source = os.path.join(input_dir, relative)
            runlog.detail("%s\n" % relative)
            openings[relative] = chapteropenings.listen(
                chapters.rows_of(source), source,
                _transcript(input_dir, output_dir, relative), script_dir)
    with llm.serving(runlog.log) as served:
        for number, relative in enumerate(relatives, 1):
            safety.exit_if_aborted()
            source = os.path.join(input_dir, relative)
            runlog.say("[%d/%d] %s\n" % (number, len(relatives), relative))
            stem, extension = os.path.splitext(relative)
            name = os.path.basename(stem)
            rows = chapters.rows_of(source)
            made = rows
            with llmclient.time_limit(llmroster.item_seconds()), \
                    llmclient.guarded("the look over the chapter titles of %s"
                                      % name, runlog.log):
                if extension.lstrip(".").lower() in audio:
                    made = chapteropenings.named_rows(
                        made, openings.get(relative, {}), name, ask=served.ask)
                    heard = [at for at, (old, new) in enumerate(zip(
                        rows[1::2], made[1::2], strict=True)) if old != new]
                    made = aicontents.book_titles(
                        os.path.dirname(source), name, made, [source], source,
                        heard=heard)
                made = chapterimprove.improved_rows(made, name, models=[served])
            target = chapter_file(relative)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if not again.keep(relative, _lines(target)):
                failed = 1
                continue
            safety.write_text(target, "\n".join(made) + "\n")
            again.done(redo.CHAPTERS, source)
            changed += made != rows
    runlog.say("Done: the chapter titles of %d of %d file(s) made better.\n"
               % (changed, len(relatives)))
    return failed


# Why an input was left as it was and gets its chapter file beside it, by what
# write_chapters answered.
_WHY_BESIDE = {
    chapters.CANNOT_HOLD: "its format has no place for them",
    chapters.SEVERAL_EDITIONS:
        "it holds several cuts, each with chapters of its own",
}


def _write_into(input_dir: str, relatives: list[str], chapter_file) -> int:
    """Each input's chapter file written into the input itself, in place; an
    input already holding those chapters is left alone. One whose container
    has no place for chapters, or that holds several cuts with chapters of
    their own, gets the chapter file beside it instead. 1 when any could take
    neither."""
    failed = 0
    written = 0
    beside = 0
    for relative in relatives:
        safety.exit_if_aborted()
        target = os.path.join(input_dir, relative)
        made = chapter_file(relative)
        sidecar = os.path.splitext(target)[0] + CHAPTER_SUFFIX
        with open(made, encoding="utf-8") as handle:
            text = handle.read()
        rows = [line for line in text.splitlines() if line.strip()]
        if chapters.carries_chapters(target, rows):
            runlog.say("chapters already in: %s\n" % relative)
            continue
        # Not when the output folder is the input folder: the chapter file is
        # then beside every input, whether or not it could hold them.
        if os.path.abspath(sidecar) != os.path.abspath(made) \
                and _same_text(sidecar, text):
            runlog.say("chapters already beside: %s\n" % relative)
            continue
        scratch, _on_disk, status = ramscratch.ram_scratch_dir_for(
            str(os.path.getsize(target)), "generateChapters.write",
            os.path.dirname(target))
        if status != 0 or not scratch:
            runlog.error("%s: no scratch directory to write its chapters in"
                         % relative)
            failed = 1
            continue
        ramscratch.add_exit_cleanup([scratch])
        try:
            status = chapters.write_chapters(target, rows, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        if status == 0:
            written += 1
            runlog.say("chapters written into: %s\n" % relative)
        elif status in _WHY_BESIDE and _put_beside(made, sidecar):
            beside += 1
            runlog.say("chapters written beside: %s (%s) -> %s\n"
                       % (relative, _WHY_BESIDE[status],
                          os.path.basename(sidecar)))
        else:
            runlog.error("%s: the chapters could not be written into it, so it "
                         "is left as it was" % relative)
            failed = 1
    runlog.say("Done: chapters written into %d file(s)%s.\n"
               % (written, ", beside %d" % beside if beside else ""))
    return failed


def _lines(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="surrogateescape") as handle:
            return handle.read().splitlines()
    except OSError:
        return []


def _same_text(path: str, text: str) -> bool:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read() == text
    except OSError:
        return False


def _put_beside(made: str, sidecar: str) -> bool:
    """The chapter file copied beside its input - nothing to do when the
    output folder is the input folder and it is there already."""
    if os.path.abspath(made) == os.path.abspath(sidecar):
        return True
    try:
        shutil.copyfile(made, sidecar)
        return True
    except OSError:
        return False


def _chapter(program: str, script_dir: str, input_dir: str, output_dir: str,
             todo: list[str], llm, min_minutes: float | None,
             typical: int, chapter_file, again: redo.Redo) -> int:
    """The two phases over ``todo``: transcripts first where there are none,
    then a chapter file for each. 1 when any of them failed."""

    def transcript(relative: str) -> str:
        return _transcript(input_dir, output_dir, relative)

    # Too short for two chapters of the shortest length: not transcribed only
    # to be turned down, and so not again on every rerun either.
    short = [relative for relative in todo if aichapters.too_short(
        chapters.duration_ms(os.path.join(input_dir, relative)), min_minutes)]
    for relative in short:
        runlog.say("too short for chapters: %s\n" % relative)
    todo = [relative for relative in todo if relative not in short]
    untranscribed = [(relative, os.path.join(input_dir, relative))
                     for relative in todo if not transcript(relative)]

    if untranscribed and tooldeps.require_tools(
            program, tooldeps.command_tools("transcribe-audio")):
        return 1
    failed = 0
    transcribe = None
    if untranscribed:
        stage, status = ramscratch.ram_scratch_dir("generateChapters.stage")
        if status != 0 or not stage:
            return safety.no_scratch()
        ramscratch.add_exit_cleanup([stage])

        def transcribe() -> None:
            nonlocal failed
            runlog.say("Transcribing %d file(s)...\n" % len(untranscribed))
            if aichapters.transcribe(untranscribed, stage, output_dir, script_dir):
                failed = 1

    numbers = {relative: number for number, relative in enumerate(todo, 1)}
    run_meter = aichapters.Meter()
    down: list[str] = []

    def chapter(relative: str, source: str) -> bool:
        label = "[%d/%d] %s" % (numbers[relative], len(todo), relative)

        # Side by side, every line says which file it is about.
        def log(line: str) -> None:
            runlog.log(line if llm.local else "%s: %s" % (label, line.strip()))
        if not source:
            runlog.error("%s: no transcript to chapter from" % label)
            return False
        if down:
            return False
        cues = aichapters.read_transcript(source)
        runlog.say("%s: %d transcript line(s)\n" % (label, len(cues)))
        meter = aichapters.Meter()
        try:
            marks = aichapters.generate(cues, llm, min_minutes=min_minutes,
                                        typical_minutes=typical, log=log,
                                        meter=meter, raise_if_down=True)
        except llmclient.NoServerError as error:
            # Every file after this one would meet the same closed port.
            down.append(str(error))
            runlog.error("%s: %s. Stopping here; the transcripts are kept, so "
                         "a rerun picks up where this left off." % (label, error))
            return False
        run_meter.add(meter)
        for line in meter.lines():
            log("    model %s" % line)
        if not marks:
            runlog.error("%s: no chapters (too short, or the model gave no usable "
                         "outline)" % label)
            return False
        target = chapter_file(relative)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not again.keep(relative, _lines(target)):
            return False
        safety.write_text(target, "\n".join(aichapters.chapter_rows(marks)) + "\n")
        again.done(redo.CHAPTERS, os.path.join(input_dir, relative))
        for start, title in marks:
            log("    %s  %s" % (aichapters.time_label(start), title))
        return True

    results = aichapters.as_ready(
        todo, transcript, transcribe, llm, chapter,
        begin=lambda: runlog.say("Chaptering %d file(s) with %s...\n"
                                 % (len(todo), llm.describe())))
    made = sum(results)
    if not all(results):
        failed = 1
    if len(todo) > 1:
        lines = run_meter.lines()
        if lines:
            runlog.say("Model time over the run:\n"
                       + "".join("    %s\n" % line for line in lines))
    runlog.say("Done: %d chapter file(s) written.\n" % made)
    return failed


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
