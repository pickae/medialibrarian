"""What makes this suite safe to run in parallel, kept as fixtures rather than
as a comment nobody reads.

Two rules:

  * allocate every fixture through a fresh directory, never a fixed name;
  * do not assert on GLOBAL STATE - give the code under test somewhere private
    to work and assert on that.

The second is the one that actually broke, and it broke exactly once it had to:
two files running the full comics conversion both checked that it left no RAM
work directory behind, which meant diffing ``/dev/shm`` - true of the MACHINE,
not of the run - so it failed as soon as there were two of them.

pytest gives the first rule for free: ``tmp_path`` is per-test by construction.
The second it does not, because this package reads where to work from the
ENVIRONMENT, and an inherited ``ramScratchBase`` or a leftover ``PAUSE_DIR``
reaches straight past any fixture. So it is enforced here: every knob that names
a place to work is pointed at this test's own directory before it runs, and the
module-level scratch state is reset with it.

The rule about fixed paths is enforced by a test rather than by a convention -
see ``tests/test_self_containment.py``.

The last section here is about neither: it is the check that the suite pytest
ran is the suite the repository holds.
"""


import atexit
import locale
import os
import pathlib
import shutil
import signal
import socket
import sys
import tempfile

import pytest

# --- the GPU's turns ----------------------------------------------------------
# What a run let onto the GPU is let go of as its process exits, and so as this
# one does, after the last case's own directory (private_workspace) is unset:
# by then it must not be the machine's, where a run may be at work.
os.environ["MEDIALIB_GPU_DIRECTORY"] = tempfile.mkdtemp(prefix="gpuTurns-")
atexit.register(shutil.rmtree, os.environ["MEDIALIB_GPU_DIRECTORY"],
                ignore_errors=True)

# --- the locale --------------------------------------------------------------
# PINNED rather than inherited, because two different parts of it change results
# and neither belongs to the code under test:
#
#   * LC_CTYPE must be UTF-8. The name cleaners walk accented and multibyte names
#     character-wise, and a single-byte locale mangles them one byte at a time -
#     so the suite pins a UTF-8 locale rather than recording the mangling as if
#     it were the rule. `normalize_title` asks the host's iconv, whose
#     transliteration table and give-up rule are glibc's and the locale's; under
#     LC_ALL=C it folds nothing and seven of its cases fail.
#   * LC_COLLATE decides the ORDER siblings come out in, which the recorded tree
#     fixtures depend on: in byte order "a16z" sorts after "Die ..."/"Lage ...",
#     in a UTF-8 locale's dictionary order it sorts right after "36".
#
# C.UTF-8 is exactly that combination - UTF-8 character handling, byte collation
# - and is on every glibc system, so the suite answers the same on any host
# whatever LANG it happens to have.
#
# macOS is not a glibc system and has no C.UTF-8 at all, so there the pin is
# assembled from its two halves instead: LC_COLLATE=C for the byte order, and a
# UTF-8 LC_CTYPE beside it. That is the same COMBINATION under a different name
# rather than a second policy - which is what the cases in tests/test_locale.py
# assert, so neither rung can drift into meaning something else. LC_ALL is
# dropped when that rung is taken, because it would override both of them in a
# child. A host with neither keeps its own locale, and results there depend on
# it.
#
# Both the variable and the process's own locale: a child gets the first
# (`iconv` is a subprocess), and `locale.strxfrm` and the ctypes `iswalnum` in
# find_fragment_candidates read the second.

# What LC_CTYPE is set to when the one-name pin is unavailable, best first.
# "UTF-8" with no territory is macOS's own spelling and works where the
# territory-qualified one has not been generated.
_CTYPE_LADDER = ("en_US.UTF-8", "UTF-8")


def _pin_locale() -> str | None:
    """Pin the suite's locale, and say which spelling was used ("" for the
    assembled one, None when the host offers neither)."""
    try:
        locale.setlocale(locale.LC_ALL, "C.UTF-8")
    except locale.Error:                          # pragma: no cover - host data
        pass
    else:
        os.environ["LC_ALL"] = "C.UTF-8"
        return "C.UTF-8"
    if os.name == "nt":                           # pragma: no cover - host data
        # The assembled rung cannot hold here. find_fragment_candidates asks
        # its libc what counts as alphanumeric, and to do that it re-reads the
        # locale from the environment with setlocale(LC_ALL, "") - which on
        # Windows resolves to the SYSTEM locale and ignores LC_CTYPE and
        # LC_COLLATE entirely. The pin would be undone by the first test that
        # imports that module, which is worse than not pinning: the suite would
        # then answer differently depending on what ran before. Windows keeps
        # its own locale, as it did before this ladder existed.
        return None
    for ctype in _CTYPE_LADDER:                   # pragma: no cover - host data
        try:
            locale.setlocale(locale.LC_COLLATE, "C")
            locale.setlocale(locale.LC_CTYPE, ctype)
        except locale.Error:
            continue
        os.environ.pop("LC_ALL", None)
        os.environ["LC_COLLATE"] = "C"
        os.environ["LC_CTYPE"] = ctype
        return ""
    return None                                   # pragma: no cover - host data


PINNED_LOCALE = _pin_locale()

# --- coverage ----------------------------------------------------------------
# Under `pytest --cov`, every command a case starts measures itself too, and a
# relative data file lands in the child's working directory - the case's own
# tree, which several black-box cases assert is left exactly as it was. An
# absolute path keeps every process's data at the checkout root instead.
os.environ.setdefault(
    "COVERAGE_FILE", str(pathlib.Path(__file__).resolve().parent.parent / ".coverage"))

# --- macOS -------------------------------------------------------------------
# macOS support is aspirational: nobody has a Mac to run it on, so the CI job
# there reports rather than gates. What a Mac host cannot do - a tool the case
# links that it does not ship, a filesystem that folds case - is skipped there
# rather than failed, so the job's red is left for what is actually wrong.
ON_MACOS = sys.platform == "darwin"

needs_case_sensitive_fs = pytest.mark.skipif(
    ON_MACOS or sys.platform == "win32",
    reason="needs a case-sensitive filesystem; macOS and Windows fold case")


def missing_host_tool(message: str) -> None:
    """Fail on a missing host tool - the Linux job installs every one - but
    skip on a Mac, which does not ship them all."""
    if ON_MACOS:
        pytest.skip(message)
    pytest.fail(message)

# Every environment variable that names somewhere to WORK or somewhere to record
# state. A test that leaves one of these inherited is asserting about the host.
# Not ramScratchDiskBase or TMPDIR: those are RESOLUTION INPUTS the scratch
# picker walks, and which of them wins is itself what test_ramscratch exercises.
# ramScratchBase is one too, but it is forced all the same (see
# private_workspace): several commands read no knob of their own, and without
# it their runs land in the machine's /dev/shm. test_ramscratch takes it back
# off for the cases about the picking.
_SCRATCH_KNOBS = (
    "ramBase",
    "censusRamBase",
    "comicsRamBase",
    "musicRamBase",
    "readLibraryRamBase",
    # Not scratch but the upscaler's home, where it also builds its engines: an
    # empty one, so no test finds - or builds into - the host's real install.
    "upscaleHome",
)

# State a run records outside its own scratch, which two tests sharing a machine
# would otherwise read from each other.
_STATE_KNOBS = (
    "PAUSE_DIR",
    "PAUSE_JOBS",
    "PAUSE_FLAG",
    "PAUSE_ACCUM",
    "PAUSE_KEY_PID",
    "SAFETY_LOG",
    "LENGTH_LOG",
    "ABORT_FLAG",
    "UNCOUNTED_PROGRESS_WARNED",
    # Which network the upscaler uses, which a host may have pointed elsewhere.
    "upscaleModel",
    # ingest-music exports this so its children stamp their lines the same way,
    # and exporting it means SETTING it in this process - after which every
    # later test in the same worker reads a timestamp where it expects "==>".
    "LOG_TIMESTAMPS",
    # Settled by a command's -v or -q for its children, the same way.
    "LOG_VERBOSITY",
    # How much the run's info log keeps, which a host may have set.
    "infoLogLevel",
    # The run's error log, settled by the first error and handed to children.
    "ERROR_LOG_NAME",
    "ERROR_LOG_OWNER",
    "ERROR_LOG_RUN",
    "ERROR_LOG_STARTED",
    "ERROR_LOG_ITEM",
    "ERROR_LOG_INPUT",
    # Where workers record vision-model usage when judging borderline PDFs.
    "COMIC_PDF_METER",
    # The instructions a -P settles for the run and its children.
    "AI_INSTRUCTIONS",
)


@pytest.fixture(autouse=True)
def environment_put_back():
    """The test process's environment as it was before the case, after it.

    ``runcontext.settle`` writes what a run settles into ``os.environ`` too,
    so the run's children are handed it - and a case that settles a value, or
    runs a command in-process that does, leaves it there. ``runcontext.reset``
    starts a fresh run but cannot take those back, so every later case in the
    same worker would inherit them, and so would every command it starts with
    a copy of ``os.environ``: a ``--dateafter`` nobody asked for, in whichever
    case a shuffled order puts after the one that settled it.
    """
    before = dict(os.environ)
    yield
    for name in [name for name in os.environ if name not in before]:
        del os.environ[name]
    for name, value in before.items():
        if os.environ.get(name) != value:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def length_checks_need_real_media(request, monkeypatch):
    """Outside the media tier, a command does not measure what it produced.

    The length check asks whether an output is as long as its input, and answers
    with ffprobe. Below `media` there is nothing for it to measure: the heavy
    tools are stand-ins that touch an empty file, so every output is shorter than
    every input and every conversion would be reported as truncated. The switch
    is the one the tool preflight already uses for the same reason - a run whose
    tools are not real cannot be asked what they made.

    The media tier keeps it ON, which is where the check is exercised: those runs
    encode with the real tools, and an output that came out short there is the
    thing this is all for.
    """
    from medialib.lib import durationcheck
    if request.node.get_closest_marker("media"):
        monkeypatch.delenv(durationcheck.SKIP_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(durationcheck.SKIP_VARIABLE, "1")


@pytest.fixture(autouse=True)
def no_imdb_lists(request, monkeypatch):
    """Nothing in the suite fetches IMDb's lists: they are most of a gigabyte,
    and a tagging pass run by a CLI case would fetch them into its script
    directory. The pass then runs as it does on a host without DuckDB - on
    TMDb alone - and the cases about the lists themselves ask for them with
    the ``imdb_lists`` marker.
    """
    if request.node.get_closest_marker("imdb_lists"):
        return
    from medialib.lib import imdbdata
    monkeypatch.setattr(imdbdata, "prepare", lambda _where, _log: "")


@pytest.fixture(autouse=True)
def no_picture_subtitle_ocr(request, monkeypatch):
    """Nothing in the suite reads a picture subtitle with the host's seconv:
    a remux case over a film with one would otherwise read it, or not, by
    whether the machine running the suite has seconv installed. The cases
    about the reading put a stub seconv on their PATH and ask for it with the
    ``seconv`` marker.
    """
    if request.node.get_closest_marker("seconv"):
        return
    from medialib.lib import subtitleocr
    monkeypatch.setattr(subtitleocr, "available", lambda: False)


@pytest.fixture(autouse=True)
def language_models_allowed(monkeypatch):
    """Every case runs as if under -A: the cases about a step that asks a
    model are about what it does with one, not about the flag. The cases
    about -A itself take the variable away."""
    from medialib.lib import runcontext
    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")


@pytest.fixture(autouse=True)
def interrupt_handlers_put_back():
    """A command run in-process installs the run's interrupt handler, and
    nothing in the command takes it off again: a run's process ends with it.
    The test process does not, so without this every later case in the same
    worker inherits it - and so does every child it FORKS, where a terminate()
    then runs the run's handler instead of ending the child. A child signalled
    before its bootstrap leaves that handler as a copy of the test process
    itself, and a join on it waits forever.
    """
    from medialib.lib import safety
    numbers = safety.interrupt_signals()
    handlers = [signal.getsignal(number) for number in numbers]
    yield
    for number, handler in zip(numbers, handlers, strict=True):
        # None: a handler installed outside Python, which it cannot put back.
        if handler is not None:
            signal.signal(number, handler)


# Where a model server listens by default. A case that names one of these
# addresses means no server at all, and on a host that runs one it would have it
# load its model.
_MODEL_SERVER_PORTS = (1234, 4000, 8000, 8080, 8081, 8082, 11434)


@pytest.fixture(autouse=True)
def no_model_servers(monkeypatch):
    """No case reaches a model server of the host's."""
    connect = socket.socket.connect

    def refused(self, address):
        if isinstance(address, tuple) and address[1] in _MODEL_SERVER_PORTS \
                and address[0] in ("localhost", "127.0.0.1", "::1"):
            raise ConnectionRefusedError("a case's own servers only")
        return connect(self, address)
    monkeypatch.setattr(socket.socket, "connect", refused)


@pytest.fixture
def cleared_card(private_workspace, monkeypatch):
    """A card whisper finds empty, whatever the host has."""
    from medialib.lib import gpu, modelserver
    monkeypatch.setattr(modelserver, "clear_card", lambda *a, **k: None)
    monkeypatch.setattr(gpu, "free_mib", lambda: 30000)


@pytest.fixture
def whispers_turn(private_workspace):
    """The case holds whisper's turn on the GPU, which whatever starts whisper
    there has to."""
    from medialib.lib import gpu
    with gpu.claim(gpu.WHISPER):
        yield


@pytest.fixture(autouse=True)
def private_workspace(tmp_path_factory, monkeypatch):
    """Point everything that names a place to work at this test's own directory.

    Autouse and not opt-in: a test that forgets is exactly the one that reaches
    /dev/shm, and it would pass on its own and fail in a pool - the shape that
    is hardest to attribute and easiest to blame on the code under test.
    """
    # Beside the test's own tmp_path and never inside it: a great many tests
    # assert on what tmp_path HOLDS - that a failed extraction left nothing,
    # that exactly one file moved - and an isolation directory sitting in there
    # would be counted as the code under test's own leavings.
    # A fresh run (medialib/lib/runcontext.py) for every case: what one case's
    # command settled about its run is not the next case's.
    from medialib.lib import filmrecord, gpu, modelserver, runcontext
    runcontext.reset()
    # The GPU's turns are the machine's, and a run on it may be taking them:
    # every case has a set of its own. And no card, whatever the host has: a
    # case about one says how large it is.
    monkeypatch.setenv(gpu.DIRECTORY_VARIABLE,
                       str(tmp_path_factory.mktemp("gpuTurns")))
    monkeypatch.setattr(gpu, "_card", [None])
    monkeypatch.setattr(modelserver, "_kinds", {})
    # It would watch over the whole suite.
    monkeypatch.setattr(modelserver, "_watch_over", lambda: None)
    # And what the probes said about the films of the case before, which
    # stubs that answer differently would otherwise be answered from.
    filmrecord.reset()
    scratch = tmp_path_factory.mktemp("workspace")
    for name in _SCRATCH_KNOBS:
        monkeypatch.setenv(name, str(scratch))
    # Where a run directory lands when its command reads no knob of its own -
    # in this process or in a command a case starts. A directory of its own,
    # so what is left in it afterwards is this case's and nobody else's.
    run_bases = tmp_path_factory.mktemp("runbases")
    monkeypatch.setenv("ramScratchBase", str(run_bases))
    for name in _STATE_KNOBS:
        monkeypatch.delenv(name, raising=False)
    # The script directory too, which is where a run keeps its logs - a tool
    # failure's among them. A case that needs one of its own still sets it.
    # Apart from the scratch: every run that says anything keeps an info log
    # there, and the cases that check the scratch was handed back count it.
    monkeypatch.setenv("CLI_SCRIPT_DIR", str(tmp_path_factory.mktemp("scriptDir")))
    # And a settings file that is not there, so no case - nor a command a case
    # starts - reads the settings of the machine the suite runs on.
    monkeypatch.setenv("CLI_SETTINGS_FILE", str(scratch / "no-settings-file"))
    # The cache likewise. The lock WhisperX is installed under is in it: a case whose
    # stub takes its time under that lock would keep every other case waiting.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("cache")))

    # The ffmpeg ladder's rungs past PATH are absolute paths into the MACHINE -
    # /opt/ffmpeg/bin, /usr/local/bin, /usr/bin, $HOME/.local/bin - and a caller
    # with a preference walks all of them, so a case that stubs a mainline
    # ffmpeg on its sandbox PATH would be answered by an SVT-AV1-HDR build the
    # host happens to keep in /opt/ffmpeg. An empty directory
    # of the test's own stands in for the lot: PATH, which the case does set,
    # is then the only place an ffmpeg can come from. The ladder's own white
    # box takes the knob back off to look at the real rungs.
    monkeypatch.setenv("ffmpegLadder", str(tmp_path_factory.mktemp("ffmpegladder")))

    # The whisper programs and subliminal the same: a host that has them
    # installed would run the real ones where a case stood a stub pipx.
    monkeypatch.setenv("helperLadder", str(tmp_path_factory.mktemp("helperladder")))

    # The GPU image encoder likewise: a host that has one would otherwise
    # encode a case's AVIF on its card instead of through the stub ImageMagick
    # the case stood on PATH. A case about the GPU road names its own.
    monkeypatch.setenv("imageGpuEncoder", "")

    # The chapter archive and the disc database the same way, at a port nothing
    # listens on: a CLI case that runs a whole ingest over tagged folders would
    # otherwise ask the real ones about every film in its fixture.
    monkeypatch.setenv("chapterDbSite", "http://127.0.0.1:9")
    monkeypatch.setenv("audibleChaptersSite", "http://127.0.0.1:9")
    monkeypatch.setenv("dvdCompareSite", "http://127.0.0.1:9/")
    # And no cover is looked for online: a fixture book or track without one
    # would otherwise ask the real catalogues. The search's own cases turn it
    # back on and stand in for the network.
    monkeypatch.setenv("coverSearch", "off")
    # Nor is a language model asked for one: a case that turns the search
    # back on would otherwise reach the model the machine's settings name.
    monkeypatch.setenv("coverSearchLlm", "off")
    monkeypatch.setenv("contentKindLlm", "off")
    monkeypatch.setenv("coverLookLlm", "off")
    # Nor is a language model asked for audiobook metadata tags.
    monkeypatch.setenv("bookTagsLlm", "off")
    # Nor is a language model asked for an undated film folder's release year:
    # a CLI case over undated folders would otherwise reach a configured model.
    monkeypatch.setenv("undatedYearLlm", "off")
    # Nor is a paper looked up in the catalogues or put to a model, and the
    # machine's own Zotero is neither asked nor opened.
    monkeypatch.setenv("paperLookup", "off")
    monkeypatch.setenv("paperReadLlm", "off")
    monkeypatch.setenv("paperIdentifyLlm", "off")
    monkeypatch.setenv("paperCollectionLlm", "off")
    monkeypatch.setenv("paperDateLlm", "off")
    monkeypatch.setenv("zoteroUrl", "http://127.0.0.1:9")
    monkeypatch.setenv("zoteroDataDir", str(scratch / "no-zotero"))
    # Nor is a language model asked to settle an unmatched film folder.
    monkeypatch.setenv("filmIdentifyLlm", "off")
    # Nor to read the episode names no rule can.
    monkeypatch.setenv("episodeNamesLlm", "off")
    # Nor is a language model asked about ambiguous film folders or cuts.
    monkeypatch.setenv("ambiguousEditionsLlm", "off")
    monkeypatch.setenv("multiCutLlm", "off")
    # Nor for commentary naming or disc-page disambiguation.
    monkeypatch.setenv("commentaryNamesLlm", "off")
    # Nor is a language model asked to sort unmatched movie extras.
    monkeypatch.setenv("bonusCategoryLlm", "off")
    # Nor is a language model asked about borderline subtitle or audio tracks.
    monkeypatch.setenv("trackRoleLlm", "off")
    # Nor to judge ambiguous audio tracks that may be commentaries.
    monkeypatch.setenv("commentaryJudgeLlm", "off")
    # Nor is a language model asked to find ad reads in RSS podcasts.
    monkeypatch.setenv("podcastAdsLlm", "off")
    monkeypatch.setenv("podcastAdsCut", "off")
    # Nor to classify fragment candidates: existing CLI cases stay deterministic.
    monkeypatch.setenv("fragmentCandidatesLlm", "off")
    # Nor for find-gaps's web-checked gap notes.
    monkeypatch.setenv("findGapsLlm", "off")
    # Nor are unmatched or ambiguous Letterboxd entries handed to a model.
    monkeypatch.setenv("letterboxdMatchLlm", "off")
    # Nor for a book's language when metadata and text disagree or say nothing.
    monkeypatch.setenv("bookLanguageLlm", "off")
    # Nor are book images sent to a vision model during ingest-books -d: a case
    # about book-image classification turns it back on and stands in for the
    # model.
    monkeypatch.setenv("bookJunkImagesLlm", "off")
    # Nor for advisory triage of error logs: a CLI case that provokes an error
    # would otherwise reach a model at exit. Triage's own cases turn it back on.
    monkeypatch.setenv("errorTriageLlm", "off")
    # Nor is a vision model asked about tiny comic pages in unrelated cases.
    monkeypatch.setenv("comicEmptyPageLlm", "off")
    # Nor about the crop of comic pages that stand out from their book.
    monkeypatch.setenv("comicCropReviewLlm", "off")
    # Nor is a vision model asked about borderline PDFs, and any case that
    # turns it back on keeps its verdict cache inside its own scratch folder.
    monkeypatch.setenv("comicPdfLlm", "off")
    monkeypatch.setenv("comicPdfCache", str(scratch / "comic-pdf-verdicts.json"))
    # Nor is a language model asked to spot subtitle adverts.
    monkeypatch.setenv("subtitleAdsLlm", "off")
    # Nor is a language model asked to pick or translate ChapterDB sets.
    monkeypatch.setenv("chapterDbLlm", "off")
    # Nor for hand-kept list proposals from ingest-movies' logged reasons.
    monkeypatch.setenv("listProposalsLlm", "off")
    # Nor the machine's own roster of models: a case that asks the roster
    # gets the models it set up itself, or none.
    monkeypatch.setenv("llmModels", str(scratch / "no-models-file"))

    # And a request queue of the case's own, empty: a case neither waits out
    # the gap the one before it left behind, nor the machine's real requests,
    # nor adds to them - in this process, and in the commands it starts.
    from medialib.lib import webqueue
    webqueue.use_memory()
    monkeypatch.setenv(webqueue.FILE_VARIABLE, str(scratch / "webqueue.sqlite"))

    # The module keeps the base it settled on in module state, so clearing the
    # environment alone would leave a previous test's directory in force.
    from medialib.lib import ramscratch
    monkeypatch.setattr(ramscratch._STATE, "ram_base", "", raising=False)

    # The other piece of per-process state a test can set and the next test
    # would inherit: what the host's iconv was found to do, and the titles
    # folded by it. A case that stands a fake iconv in front of the fold pins
    # the answer for the whole session otherwise, and the case that suffers is
    # whichever one runs next.
    from medialib.lib import titlematch
    titlematch.reset_iconv_flavour()
    yield scratch
    # The run's console, which a command or a case makes active in this process
    # and which would otherwise print the next case's lines.
    from medialib.lib import console
    console.hide_active()
    titlematch.reset_iconv_flavour()
    # The end of this process's "run": a helper called on its own settles a
    # base and registers it, and only a command's own exit hands it back.
    ramscratch.run_exit_cleanup()
    ramscratch.reset_state()
    left = sorted(entry.name for entry in run_bases.iterdir()
                  if ".run." in entry.name)
    assert not left, (
        "run directories left behind: %s - on a real run they would stay in "
        "/dev/shm, holding RAM until reboot" % ", ".join(left))


@pytest.fixture
def fake_command(monkeypatch, tmp_path_factory):
    """Point one command name at a throwaway module.

    A command starts another one as a child process, so a test that
    wants to watch what the child was asked to do has two choices: mock the
    starting, or give it something harmless to start. This is the second, and it
    keeps what the first would lose - a real process, the real argv, and the real
    environment the caller decided to hand over, which is what several of these
    tests are actually about.

    The body is a module rather than a script because that is what a command is
    now: ``sys.executable -m <module>``.
    """
    import os

    from medialib import commands

    def install(name, body, module=None):
        module = module or ("fake_" + name.replace("-", "_"))
        directory = tmp_path_factory.mktemp("fakecommand")
        (directory / (module + ".py")).write_text(body)
        existing = os.environ.get("PYTHONPATH", "")
        monkeypatch.setenv("PYTHONPATH", str(directory)
                           + (os.pathsep + existing if existing else ""))
        monkeypatch.setitem(commands.COMMANDS, name, module)
        return directory

    return install


@pytest.fixture
def sandbox(tmp_path):
    """A private working directory, a bin directory ahead of PATH, and a way to
    start a command in both.

    ``bin`` comes FIRST and the host's PATH follows, so a case's stubs stand in
    for the heavy tools while the ordinary ones a run reaches for - `mktemp`,
    `rmdir`, `find` - are still there. ``narrow()`` drops the rest of PATH, which
    is how the "without mkvtoolnix" and "without fdupes" cases make a tool
    genuinely absent.
    """
    import shutil

    from tests import blackbox

    work_dir = tmp_path / "work"
    bin_dir = tmp_path / "bin"
    work_dir.mkdir()
    bin_dir.mkdir()
    blackbox.link_real_python(bin_dir)

    class Sandbox:
        path = os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")])
        bin = bin_dir
        work = work_dir

        def linking(self, *names):
            """Symlink these host tools into the sandbox bin. With `narrow()`
            that makes a PATH holding exactly what a case names - the only way
            to say "this tool is absent" on a host that has it installed."""
            for name in names:
                found = shutil.which(name)
                if found is None:
                    missing_host_tool("the host has no %s, so this PATH "
                                      "cannot be built" % name)
                (bin_dir / name).symlink_to(found)
            return self

        def narrow(self):
            """Only this sandbox's own bin: every tool it does not hold is
            absent, which is a claim several cases are entirely about."""
            self.path = str(bin_dir)
            return self

        def with_media_stubs(self, exclude=()):
            blackbox.install_media_stubs(bin_dir, exclude=exclude)
            return self

        def with_tools(self, *names, body=":"):
            """Tools that exist and do nothing, for a preflight to find."""
            for name in names:
                self.with_tool(name, body)
            return self

        def with_tool(self, name, body):
            """One tool, scripted. A case that needs a probe to answer something
            in particular writes the answer here rather than mocking a function -
            the point of this tier is that the command really calls out."""
            tool = bin_dir / name
            tool.write_text("#!/usr/bin/env bash\n%s\n" % body,
                            encoding="ascii")
            tool.chmod(0o755)
            return self

        def run(self, command, *args, cwd=None, **kwargs):
            # setdefault, and never `path=path or self.path` at a call site: an
            # explicit None reaching blackbox.run means the HOST's PATH, which is
            # a sandbox that is not one.
            if kwargs.get("path") is None:
                kwargs["path"] = self.path
            if kwargs.get("env") is None:
                kwargs.pop("env", None)
            return blackbox.run(command, *args, cwd=cwd or self.work, **kwargs)

    return Sandbox()


# --- how many workers `-n auto` starts ---------------------------------------
# pyproject.toml's addopts ask for `-n auto`, and xdist's own answer is one
# worker per core. That is too many on a machine somebody is sitting at: a case
# under tests/cli starts a command, and the command sizes its own pool from the
# same core count, so twenty workers each fanning out pegs every core and the
# desktop stops responding. Measured on a 20-thread laptop, the default run took
# 3:50 at 20, 14 and 10 workers alike - the wall clock is held up by the slowest
# cases, not the worker count - but only at 10 did the CPU stay off 100%. At 6
# it took 4:18.
#
# So half the cores, except under CI: a runner is a machine nobody is using, and
# with GitHub's four cores halving would double the run.
# PYTEST_XDIST_AUTO_NUM_WORKERS still overrides both, as it does in xdist.
def pytest_xdist_auto_num_workers(config):
    forced = os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS")
    if forced:
        return int(forced)
    cores = os.cpu_count() or 1
    if os.environ.get("CI"):
        return cores
    return max(1, cores // 2)


# --- the suite is the whole suite --------------------------------------------
# A runner counts what it DISCOVERS, so "all passed" is not by itself a claim
# that the suite ran: a renamed directory, a `testpaths` that stops matching,
# a module that stops being importable - and the run comes back smaller and
# still green.
#
# The floor is per FILE rather than a total, because a total is a number
# somebody has to keep in step and this is not: every `test_*.py` under `tests/`
# has to hand over at least one case. It needs no allow-list, it cannot go
# stale, and it names the file that went quiet instead of reporting a shortfall
# somebody then has to hunt for.
#
# Counted as pytest collects rather than at the end, because by the end `-m` has
# deselected the media tier and a media-only file would read as a quiet one.
#
# The count underneath is the coarse backstop for the direction a per-file check
# cannot see - files deleted wholesale, where nothing is left on disk to be
# missing. It sits far below the real total on purpose: a smoke alarm, not a
# scale. Lowering it is a decision about what the suite is, and never the way to
# make a red run green.
#
# The question is asked in two places, and the messages below are why: under
# `-n` the refusal here cannot be the mechanism, so `tests/test_suite_is_whole.py`
# asks the same two questions as a CASE. What is shared is the wording, so a
# report does not depend on which of them got there first.
_MINIMUM_CASES = 4500

_collected_from: set[str] = set()
_collected_cases = 0


def pytest_itemcollected(item):
    global _collected_cases
    _collected_cases += 1
    _collected_from.add(str(item.path))


def whole_suite_run(config) -> bool:
    """Whether this run can say anything about what is missing from the suite.

    `pytest tests/lib/test_cubes.py` cannot. `config.args` is the configured
    `testpaths` verbatim until a path argument replaces it, which is exactly the
    distinction - `-k` and `-m` narrow what RUNS and leave collection alone.
    """
    return list(config.args) == list(config.getini("testpaths"))


def suite_shortfall() -> str:
    """What is missing from the run pytest collected, worded for a report, or ""
    when the run is the whole repository.

    Reads the tallies :func:`pytest_itemcollected` kept, which is the only place
    the count is right: by the end `-m` has deselected the media tier, and a
    media-only file would read as a quiet one.
    """
    root = pathlib.Path(__file__).parent
    quiet = sorted(str(path.relative_to(root))
                   for path in root.rglob("test_*.py")
                   if str(path) not in _collected_from)
    if quiet:
        return ("%d test file(s) on disk handed over no cases, so this run is "
                "not the suite: %s" % (len(quiet), ", ".join(quiet)))
    if _collected_cases < _MINIMUM_CASES:
        return ("collected %d cases, under the floor of %d - test files have "
                "gone missing from disk, not just cases."
                % (_collected_cases, _MINIMUM_CASES))
    return ""


def pytest_collection_finish(session):
    """Refuse a run that is quietly smaller than the repository, before it runs.

    Not under `-n`, where this hook is called in the WORKERS and never on the
    controller, and where raising is not a refusal at all: the worker that raises
    sends no collection, its siblings send theirs, and xdist reports the
    disagreement as an INTERNALERROR naming whichever case a surviving worker
    happened to list. Which workers got through is a race, so the diagnosis was
    different each run and never the file that went quiet.

    The controller cannot ask instead. xdist offers it every id a worker
    collected, but only AFTER `-m` has been applied, so under the default
    `-m 'not media'` the eight media-only files would read as quiet ones - the
    exact mistake the tallies above exist to avoid.

    So under `-n` the same two questions are a case rather than a refusal, in
    `tests/test_suite_is_whole.py`: a case is reported by the machinery that
    reports every other case, and it still cannot come back green and smaller
    than the repository. What it gives up is stopping the run FIRST, which is
    why this stays where it can be had.
    """
    config = session.config
    if hasattr(config, "workerinput") or not whole_suite_run(config):
        return
    shortfall = suite_shortfall()
    if shortfall:
        raise pytest.UsageError(shortfall)
