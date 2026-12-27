"""The device, compute type, models and batch plan this host can transcribe with.

The settlement is functional rather than a guess from a driver version: a
broken or absent CUDA install only announces itself when a model is really
placed on the device, so ``init_whisper_model`` probes its way down the model
table and trusts only what answers. The probe - half a second of silence made
with ``ffmpeg`` and transcribed with :data:`WHISPER_COMMAND` - is the
one part that touches a tool, and a test drives it through the shared tool stub,
where the case names which probes fail.

How WIDE the GPU work runs is settled here too, and the answer is not the
worker count it looks like. A run is a process of its own, so a second worker
reloads the whole model: gigabytes of weights for a card that one run already
keeps busy. A BATCH SLOT - a thirty-second window decoded alongside the others
in the same pass - costs a fraction of that and is what actually fills a GPU.
The plan therefore fills one run's slots before it considers a second run.
"""

import contextlib
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping

from medialib import helpers
from medialib.lib import gpu, helperenv, modelserver, runlog, settings

__all__ = [
    "WHISPER_COMMAND",
    "WHISPER_JOBS",
    "BATCH_SLOTS_VARIABLE",
    "CPU_BATCH_SLOTS_VARIABLE",
    "batch_slots",
    "cpu_batch_slots",
    "CPU_MODEL",
    "CPU_MODEL_MULTI",
    "on_the_cpu",
    "WHISPER_BATCH_MIN_SLOTS",
    "WHISPER_VRAM_SHARE",
    "WHISPER_GROUP_FILES",
    "WHISPER_GROUP_BYTES",
    "WHISPER_LINE_WIDTH",
    "WHISPER_LINE_COUNT",
    "WHISPER_GPU_MODELS",
    "whisper_is_multilingual",
    "whisper_works",
    "launcher",
    "on_card",
    "LazyPlan",
    "FELL_BACK",
    "note_fallback",
    "report_fallbacks",
    "settle_gpu_plan",
    "init_whisper_model",
    "detected_languages",
    "WHISPERX_PYTHON",
    "WHISPERX_GPU_THREADS",
    "WHISPERX_COMMAND",
    "ready_whisperx",
    "ENGINE_VARIABLE",
    "ENGINES",
    "TOKEN_VARIABLE",
    "DIARIZE_VRAM_MIB",
    "engine",
    "diarize_token",
    "command",
]

# How whisper-ctranslate2 is started: through a helper that pins the PyAV its
# faster-whisper can still open audio with - see the helper for why.
WHISPER_COMMAND = ("pipx", "run", helpers.path_of("whisper_transcribe.py"))

# How WhisperX is started: through a helper that hands it the diarization
# token from the settings - see the helper. It runs the same faster-whisper
# models, aligns each word against the audio, and is what tells speakers
# apart. It is pinned to a Python WhisperX still installs on (see
# WHISPERX_PYTHON); pipx fetches a standalone build of it where the host has
# none.
WHISPERX_PYTHON = "3.13"
WHISPERX_COMMAND = ("pipx", "run", "--python", WHISPERX_PYTHON,
                    "--fetch-missing-python",
                    helpers.path_of("whisperx_transcribe.py"))

# The setting that picks the engine a transcript WITHOUT speakers is made
# with; a transcript with speakers is always WhisperX's.
ENGINE_VARIABLE = "whisperEngine"
ENGINES = ("whisper-ctranslate2", "whisperx")

# The Hugging Face token pyannote's gated diarization model is fetched with.
TOKEN_VARIABLE = "huggingFaceToken"

# The least a diarizing run holds on the card, in MiB, whatever its whisper
# model: WhisperX frees the whisper model before it loads the alignment model,
# and that before it loads the diarization model, so a run's peak is the
# largest of the three phases, never their sum. Measured on an RTX 5090 as the
# run's own process: alignment 1.8 GiB for English (wav2vec2 base) and 3.0 GiB
# for a language with a large alignment model (Dutch), diarization 3.0 GiB -
# rounded up for room. It outweighs only the smaller whisper models' runs.
DIARIZE_VRAM_MIB = 3500

# The most runs at once on a GPU. Two: on a card with room for a third it
# measured 2% and left no headroom for the desktop, which is a poor trade for
# work that answers an out-of-memory with status 0.
WHISPER_JOBS = 2

# The threads one CPU run is given, at most. int8 transcription is
# memory-bandwidth bound, so a run does not get faster with more intra-threads:
# on a 32-thread host one process measured 15x realtime at 4 threads, 24x at 8,
# and 16x and 4x at 16 and 32, the threads spinning instead of working. A CPU
# is kept busy with more PROCESSES of this width, not with wider ones.
WHISPER_CPU_THREADS = 4

# The threads of a WhisperX run on the GPU at most. Its decoding is the card's,
# but its word alignment and the clustering of its speakers run on the CPU,
# and those do get faster with more threads: one diarized 3-hour track on a
# 32-thread host took 304 s at 4 threads and 252 s at 16. A GPU plan has few
# runs, so each is given its share of the cores up to this.
WHISPERX_GPU_THREADS = 16

# The models a CPU run uses: the English one and the multilingual one.
CPU_MODEL = "base.en"
CPU_MODEL_MULTI = "base"

# The setting for the batch slots of a CPU run. Batching the thirty-second
# windows through one pass beats the unbatched path on the CPU too (about 1.8x
# with a full set of processes, 3x for one), and a few slots get all of it: 4
# measured at least as fast as 8 or 16.
CPU_BATCH_SLOTS_VARIABLE = "whisperCpuBatchSlots"

# The setting for the most batch slots one GPU run is given. Sixteen by
# default: past it the card measured stops answering faster while the memory
# goes on rising, so the slots above it are spent and not earned.
BATCH_SLOTS_VARIABLE = "whisperBatchSlots"

# The fewest slots worth batching for. A run this narrow still transcribes
# several times faster than an unbatched one, so the floor is low; below it the
# card is too small for the batched path at all and the run goes unbatched.
WHISPER_BATCH_MIN_SLOTS = 2

# The percentage of the free VRAM a plan may claim. The rest is the desktop's
# room to grow while the run lasts: a card filled exactly runs out of memory
# the moment a browser opens a tab, and whisper-ctranslate2 answers that with
# a traceback and an exit status of 0 - a transcript silently not made.
WHISPER_VRAM_SHARE = 85

# The most inputs one whisper process is handed. Each process copies the
# model's weights into memory again - into VRAM on the GPU - and starts pipx and
# a CUDA context besides, seconds that a run of short episodes pays per file.
# whisper-ctranslate2 loads the model once for every input it is given, writes
# each transcript as that input is done and passes over one it cannot do, so a
# failure costs a retry of the files it missed and nothing it finished. The cap
# is for the progress and the tail: a group's transcripts reach the output
# folder when its process ends, and the last group is what the run waits on.
WHISPER_GROUP_FILES = 8

# The source size at which a group is handed on without waiting for more: a
# file this large - a film - transcribes for long enough that one reload of the
# model is nothing beside it.
WHISPER_GROUP_BYTES = 1024 * 1024 * 1024

# The subtitle shape the batched path is asked for. Batching decides its own
# segments from the voice detection, and left alone it writes one cue per
# speech run - half a minute of talk in a single unreadable block. Asked for
# word timestamps it can be cut where the words are, and these are the width
# and line count it is cut to.
WHISPER_LINE_WIDTH = 42
WHISPER_LINE_COUNT = 2

# The GPU model candidates, best transcript first, as
# (model, multilingual counterpart, fixed MiB per run, MiB per batch slot).
#
# The second field is the model the non-English work runs on when the first is
# English-only: the same size class, so it fits the same budget. For a row that
# is multilingual already it repeats the first field and nothing extra is ever
# downloaded or probed.
#
# The last two fields are what one run of the model costs, measured on an
# RTX 5090 by running the same audio at two batch sizes and reading the peak
# off nvidia-smi: a fixed part - the weights and the CUDA context, paid once
# per PROCESS - and a per-slot part. The per-slot figure tracks the DECODER
# rather than the encoder, which is why large-v3-turbo and distil-large-v3.5
# cost a third of large-v3 a slot while sharing its encoder: they carry four
# decoder layers where large-v3 carries thirty-two.
#
# Each pair is budgeted on the DEARER of its two models, because a row buys
# room for whichever of them a given track ends up on: distil-large-v3.5 costs
# 131 MiB a slot but hands its non-English work to medium, which costs 203, and
# a plan sized on the first would run the second out of memory.
WHISPER_GPU_MODELS = (
    ("large-v3", "large-v3", 4122, 349),
    ("large-v3-turbo", "large-v3-turbo", 2522, 133),
    ("distil-large-v3.5", "medium", 2468, 203),
    ("medium.en", "medium", 2370, 203),
    ("small.en", "small", 1125, 82),
    ("base.en", "base", 907, 56),
)


def whisper_is_multilingual(model: str) -> bool:
    """True for a model that can handle more than English.

    whisper-ctranslate2 silently rewrites ``--language`` to "en" for every
    model whose name ends in ``.en``, and the ``distil-`` family is
    English-only as well without saying so in its name.
    """
    return not (model.endswith(".en") or model.startswith("distil-"))


def launcher(device: str, tool: tuple | None = None) -> list:
    """How ``tool``, a whisper program - :data:`WHISPER_COMMAND` unless given -
    is started, in the installed tool's own Python where there is one
    (:mod:`helperenv`): on the GPU only in
    whisper's turn on it (:func:`on_card`), or RuntimeError."""
    if device == "cuda":
        gpu.require(gpu.WHISPER)
    return helperenv.command(tool or WHISPER_COMMAND)


# Set once this process has seen WhisperX's environment whole.
_WHISPERX_READY = False
# How long pipx may take to answer before it is said to be installing.
_INSTALLING_SECONDS = 10


def ready_whisperx(log) -> bool:
    """WhisperX's environment built, and whole, before a run is started in it.
    An installed WhisperX is; the rest is for a host without one.

    ``pipx run`` builds the environment the first time, and again once it is
    two weeks old, and takes one whose folder is there for finished: a second
    run started during the build fails for want of WhisperX, and so does every
    run after a build that was interrupted. So one process at a time builds
    it, under a lock every medialib command shares, and one found half built
    is built anew. False when it could not be: the run itself then says why."""
    global _WHISPERX_READY
    if _WHISPERX_READY or helperenv.installed(WHISPERX_COMMAND[-1]):
        return True
    lock = os.path.join(settings.cache_home(), "whisperx.lock")
    try:
        os.makedirs(os.path.dirname(lock), exist_ok=True)
        with (open(lock, "a", encoding="utf-8") as handle,
              runlog.take_lock(handle)):
            _WHISPERX_READY = (_whisperx_installed([], log)
                               or _whisperx_installed(["--no-cache"], log))
    except OSError:
        return False
    return _WHISPERX_READY


def _whisperx_installed(options: list, log) -> bool:
    """Whether WhisperX's environment is whole, built by pipx if it is not
    there, or, with ``--no-cache`` in ``options``, whatever is there."""
    argv = [*WHISPERX_COMMAND[:2], *options, *WHISPERX_COMMAND[2:],
            "--installed"]
    try:
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as asked:
            try:
                return asked.wait(timeout=_INSTALLING_SECONDS) == 0
            except subprocess.TimeoutExpired:
                log("pipx is installing WhisperX, a few GB, into its cache ...")
                return asked.wait() == 0
    except OSError:
        return False


def whisper_works(device: str, compute_type: str, model: str,
                  ram_root: str, threads: str) -> int:
    """The functional probe of one device/compute/model combo.

    Makes half a second of silence in ``ram_root`` with ffmpeg, then asks
    whisper-ctranslate2 to transcribe it. Returns the probe's own exit status:
    0 when it transcribed, 1 when the probe audio could not be made (whisper
    is never asked), the transcription tool's own status otherwise.
    """
    probe = os.path.join(ram_root, "whisperProbe.wav")
    try:
        made = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-f", "lavfi",
             "-i", "anullsrc=r=16000:cl=mono", "-t", "0.5", probe],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
    except OSError:
        # An ffmpeg the host does not have is a failed probe.
        return 1
    if made.returncode != 0:
        return 1
    try:
        ran = subprocess.run(
            [*launcher(device), probe, "--output_dir",
             ram_root, "--model", model, "--language", "en",
             "--output_format", "srt", "--device", device,
             "--compute_type", compute_type, "--threads", threads],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        # An absent pipx answers 127, which the function passes straight
        # back.
        return 127
    return ran.returncode


def job_vram_mib(settled: dict) -> int:
    """The GPU memory in MiB one transcription run of the settled plan needs:
    the model's weights and context, and its batch slots, on the dearer of the
    two models the plan may use - or the plan's ``floorMib``, where that is
    more. 0 for a plan that is not on the GPU."""
    if settled.get("device") != "cuda":
        return 0
    wanted = {settled.get("model"), settled.get("modelMulti")}
    slots = int(settled.get("batchSlots") or 0)
    floor = int(settled.get("floorMib") or 0)
    costs = [max(fixed + slots * per_slot, floor)
             for candidate, multi, fixed, per_slot in WHISPER_GPU_MODELS
             if candidate in wanted or multi in wanted]
    return max(costs, default=0)


def batch_slots() -> int:
    """The most batch slots one GPU run is given
    (:data:`BATCH_SLOTS_VARIABLE`), never under the narrowest batched run."""
    return max(WHISPER_BATCH_MIN_SLOTS,
               int(settings.number(BATCH_SLOTS_VARIABLE, least=1.0)))


def cpu_batch_slots() -> int:
    """The batch slots of a CPU run (:data:`CPU_BATCH_SLOTS_VARIABLE`)."""
    return int(settings.number(CPU_BATCH_SLOTS_VARIABLE, least=1.0))


def on_the_cpu(settled: dict) -> dict:
    """The settled plan moved to the CPU, for a GPU run that failed: the CPU's
    compute type, models and batch slots, the thread count unchanged (it is
    already capped for the CPU)."""
    return {**settled, "device": "cpu", "computeType": "int8",
            "model": CPU_MODEL, "modelMulti": CPU_MODEL_MULTI,
            "batchSlots": cpu_batch_slots()}


def settle_gpu_plan(free_vram: str, fixed: int, per_slot: int,
                    floor: int = 0) -> tuple:
    """How many runs at once, and how many batch slots each, this card affords.

    ``free_vram`` is nvidia-smi's free figure in MiB, ``fixed`` and
    ``per_slot`` the model's two costs from :data:`WHISPER_GPU_MODELS`, and
    ``floor`` the least each run holds whatever its slots
    (:data:`DIARIZE_VRAM_MIB` for a diarizing run). Comes
    back as ``(jobs, slots)``, and as ``(0, 0)`` for a card that cannot hold
    even the narrowest batched run - the caller's signal to try a smaller
    model.

    The slots are filled before a second run is considered, because they are
    the cheaper parallelism by a wide margin: a slot costs a few hundred MiB
    where a run costs the whole model again. A second run is still worth its
    weight once each has a substantial batch of its own - it overlaps one
    run's voice detection and word alignment, which are the CPU's, with the
    other's decoding - so the pair is taken when both can be filled at least
    half way, and passed over when it would leave them narrower than that.

    A figure the arithmetic cannot read - a query that printed a word instead
    of a number - is no room at all.
    """
    try:
        free = int(free_vram)
    except (TypeError, ValueError):
        return (0, 0)
    if per_slot <= 0:
        return (0, 0)
    usable = free * WHISPER_VRAM_SHARE // 100
    most = batch_slots()
    worthwhile = max(most // 2, WHISPER_BATCH_MIN_SLOTS)
    for jobs in range(WHISPER_JOBS, 1, -1):
        if usable // jobs < floor:
            continue
        slots = (usable // jobs - fixed) // per_slot
        if slots >= most:
            return (jobs, most)
        if slots >= worthwhile:
            return (jobs, slots)
    if usable < floor:
        return (0, 0)
    slots = (usable - fixed) // per_slot
    if slots >= most:
        return (1, most)
    if slots >= WHISPER_BATCH_MIN_SLOTS:
        return (1, slots)
    return (0, 0)


def _narrowest_mib(row: tuple) -> int:
    """The free VRAM in MiB the narrowest run of a :data:`WHISPER_GPU_MODELS`
    row needs, as :func:`settle_gpu_plan` counts its share of the card."""
    _, _, fixed, per_slot = row
    need = fixed + WHISPER_BATCH_MIN_SLOTS * per_slot
    return -(-need * 100 // WHISPER_VRAM_SHARE)


@contextlib.contextmanager
def on_card(plan: Mapping, log) -> Iterator[dict]:
    """The plan one whisper process runs on, and the GPU's turn for it
    (:mod:`medialib.lib.gpu`) while the block runs. Every whisper process is
    started inside one of these.

    The card is cleared of any language model first, and one another command is
    using is waited for (:func:`modelserver.card_turn`). Where something else
    still holds so much of it that ``plan`` does not fit, the plan handed back
    is a smaller one, or the CPU's - so read the model and the device off that
    one. A plan for the CPU waits for nothing."""
    if plan.get("device") != "cuda":
        yield dict(plan)
        return
    need = job_vram_mib(dict(plan))
    with modelserver.card_turn(gpu.WHISPER, need, log):
        yield _fitted(dict(plan), need, log)


def _fitted(plan: dict, need: int, log) -> dict:
    """``plan``, or the best one for what the card has free where it has less
    than the ``need`` MiB ``plan`` takes."""
    free = gpu.budget_mib()
    if free is None or free >= need:
        return plan
    names = [row[0] for row in WHISPER_GPU_MODELS]
    at = names.index(plan["model"]) if plan["model"] in names else 0
    for model, multi, fixed, per_slot in WHISPER_GPU_MODELS[at:]:
        jobs, slots = settle_gpu_plan(str(free), fixed, per_slot,
                                      int(plan.get("floorMib") or 0))
        if jobs:
            log("WARNING: only %d MiB of the GPU is free, this whisper run "
                "uses %s with %d batch slots" % (free, model, slots))
            return {**plan, "model": model, "modelMulti": multi,
                    "batchSlots": slots}
    log("WARNING: only %d MiB of the GPU is free, too little for whisper: "
        "this run is the CPU's, with a small model" % free)
    return {**on_the_cpu(plan), FELL_BACK: True}


# Set in a plan that is the CPU's though the machine has a GPU whisper could
# run on: what it makes is worth saying at the end of the run.
FELL_BACK = "fellBack"


class LazyPlan(Mapping):
    """The plan :func:`init_whisper_model` settles, settled the first time
    anything reads it: a run that has nothing to transcribe never takes the
    GPU for it. ``settle`` makes it, and can be pickled; a worker started
    after it was settled is handed the plan itself."""

    def __init__(self, settle: Callable[[], dict]) -> None:
        self._settle = settle
        self._plan: dict | None = None
        self._lock = threading.Lock()

    def _settled(self) -> dict:
        with self._lock:
            if self._plan is None:
                self._plan = self._settle()
            return self._plan

    def __getitem__(self, name):
        return self._settled()[name]

    def __iter__(self):
        return iter(self._settled())

    def __len__(self) -> int:
        return len(self._settled())

    def __bool__(self) -> bool:
        return True

    def __reduce__(self):
        if self._plan is not None:
            return dict, (self._plan,)
        return LazyPlan, (self._settle,)


# The transcripts a run made on the CPU for want of the GPU, one name a line,
# in the scratch its workers share.
_FALLBACKS = "whisperFellBack"


def note_fallback(ram_root: str, name: str) -> None:
    """``name`` was transcribed on the CPU though there is a GPU."""
    with contextlib.suppress(OSError), \
            open(os.path.join(ram_root, _FALLBACKS), "a",
                 encoding="utf-8") as handle:
        handle.write(name.replace("\n", " ") + "\n")


def report_fallbacks(ram_root: str) -> None:
    """At the end of a run: what it transcribed on the CPU for want of the
    GPU, as those transcripts are a small model's."""
    try:
        with open(os.path.join(ram_root, _FALLBACKS),
                  encoding="utf-8") as handle:
            names = list(dict.fromkeys(handle.read().splitlines()))
    except OSError:
        return
    runlog.warn("%d transcript(s) were made on the CPU with a small model, as "
                "whisper could not have the GPU - delete them and run again "
                "for better ones:\n%s"
                % (len(names), "\n".join("  " + name for name in names)))


def _settle_on_card(ram_root: str, threads: str, floor_mib: int,
                    log) -> tuple | None:
    """The best model this card runs now, in whisper's turn on it: the model,
    its multilingual counterpart, the runs at once and the batch slots of
    each. None where it runs none."""
    free = gpu.budget_mib() or 0
    log("GPU found with {} MiB free, looking for the best whisper model "
        "it can run ...".format(free))
    fits = False
    for candidate, multi, fixed, per_slot in WHISPER_GPU_MODELS:
        jobs, slots = settle_gpu_plan(str(free), fixed, per_slot, floor_mib)
        if not jobs:
            continue
        fits = True
        if whisper_works("cuda", "float16", candidate, ram_root, threads) != 0:
            log("WARNING: the GPU cannot run whisper on {}, trying a smaller "
                "model".format(candidate))
            continue
        # The multilingual counterpart is probed too, unless the winner is
        # multilingual itself (then there is nothing to pick).
        if whisper_is_multilingual(candidate):
            multi = candidate
        elif whisper_works("cuda", "float16", multi, ram_root, threads) != 0:
            # base is tiny and runs wherever the probe above just succeeded.
            log("WARNING: the GPU cannot run whisper on {}, falling back to "
                "base for the non-English work".format(multi))
            multi = "base"
        return candidate, multi, jobs, slots
    if fits:
        log("WARNING: the GPU cannot run whisper at all (missing CUDA "
            "libraries?), falling back to the CPU")
    else:
        log("WARNING: only {} MiB of the GPU is free, too little for whisper "
            "(the smallest model needs {} MiB), falling back to the CPU"
            .format(free, _narrowest_mib(WHISPER_GPU_MODELS[-1])))
    return None


def init_whisper_model(cores: str, ram_root: str, log,
                       floor_mib: int = 0) -> dict:
    """Settle the transcription device, compute type, models and plan.

    ``cores`` is the CPU core count whisper's thread count is capped against,
    ``ram_root`` the scratch the probe writes its silence into, ``log`` the
    caller's log - a one-argument callable. ``floor_mib`` is the least each
    run holds on the card whatever its whisper model - :data:`DIARIZE_VRAM_MIB`
    for a run that tells speakers apart. The settled values come back as a
    dict: ``device``, ``computeType``, ``model`` (the best overall),
    ``modelMulti`` (the best MULTILINGUAL one - English-only models cannot do
    detection or translation), ``threads``, ``jobs`` (how many runs the queue
    may have going), ``batchSlots`` (how wide each run decodes) and, on the
    GPU, ``whisperxThreads`` (a WhisperX run's threads: its share of the cores,
    at most :data:`WHISPERX_GPU_THREADS`) and, with ``floor_mib`` given,
    ``floorMib``.
    """
    # whisper's thread count: the core count capped at WHISPER_CPU_THREADS. A
    # core count that cannot be parsed reads as 0.
    try:
        count = int(cores)
    except (TypeError, ValueError):
        count = 0
    threads = str(min(count, WHISPER_CPU_THREADS))
    device = "cpu"
    compute_type = "int8"
    model = CPU_MODEL
    model_multi = CPU_MODEL_MULTI
    # The CPU is filled with whole runs of that width: as many as the logical
    # cores hold, so a 32-thread host runs 8 and a 4-thread one runs 1.
    jobs = max(count // WHISPER_CPU_THREADS, 1)
    slots = cpu_batch_slots()

    listing = gpu.nvidia_smi(["-L"])
    gpu_present = any(line.startswith("GPU") for line in listing.splitlines())
    fell_back = False
    if gpu_present:
        found = None
        try:
            with modelserver.card_turn(gpu.WHISPER, None, log):
                found = _settle_on_card(ram_root, threads, floor_mib, log)
        except gpu.TurnAborted:
            # The run is over: no plan it gets is used.
            pass
        if found:
            device, compute_type = "cuda", "float16"
            model, model_multi, jobs, slots = found
        else:
            fell_back = (gpu.card_mib() or 0) \
                >= _narrowest_mib(WHISPER_GPU_MODELS[-1])

    if device == "cuda":
        log("Transcribing on the GPU (cuda, float16) with {}, {} at a time, "
            "{} batch slots each".format(model, jobs, slots))
    else:
        if not gpu_present:
            # The figure the model was settled on is the absence of one: there
            # is no GPU to settle against, so the line says the CPU settles
            # the model rather than the CPU line below appearing without a
            # reason.
            log("No GPU found: the model settles on the CPU")
        log("Transcribing on the CPU (int8, {} threads) with {}, {} at a time, "
            "{} batch slots each".format(threads, model, jobs, slots))
    if model_multi != model:
        log("Non-English work (detection, foreign transcripts, translations) "
            "runs on {}".format(model_multi))

    settled = {
        "device": device,
        "computeType": compute_type,
        "model": model,
        "modelMulti": model_multi,
        "threads": threads,
        "jobs": jobs,
        "batchSlots": slots,
    }
    if fell_back:
        settled[FELL_BACK] = True
    # Said only where it is owed: the CPU has no card to bill, and its runs
    # already fill the cores at their own width.
    if device == "cuda":
        settled["whisperxThreads"] = str(
            max(min(count // jobs, WHISPERX_GPU_THREADS), 1))
        if floor_mib:
            settled["floorMib"] = floor_mib
    return settled


# whisper-ctranslate2's own word for a detection, printed to its standard
# output before the transcript, one line per input it transcribes.
_DETECTED_LANGUAGE = re.compile(
    r"^Detected language '(.*)' with probability (\d+(?:\.\d+)?)\s*$")


def detected_languages(lines) -> list:
    """The languages whisper's output says it detected, in the order it
    transcribed the inputs, as (language, probability) pairs.

    A line it does not say is no detection, not a guess: the caller says the
    languages it read and is silent where whisper's words were not kept."""
    found = []
    for line in lines:
        match = _DETECTED_LANGUAGE.match(line.strip())
        if match:
            found.append((match.group(1), float(match.group(2))))
    return found


# The engine settings already warned about, each once a run.
_UNKNOWN_ENGINES: set = set()


def engine() -> str:
    """The engine a transcript without speakers is made with
    (:data:`ENGINE_VARIABLE`): one of :data:`ENGINES`, the first where the
    setting names none of them - which is said once."""
    chosen = settings.value(ENGINE_VARIABLE).strip().lower()
    if chosen in ENGINES:
        return chosen
    if not chosen:
        return ENGINES[0]
    if chosen not in _UNKNOWN_ENGINES:
        _UNKNOWN_ENGINES.add(chosen)
        sys.stderr.write("==> WARNING: the %s setting names no engine "
                         "(%s): %r - %s is used instead\n"
                         % (ENGINE_VARIABLE, ", ".join(ENGINES), chosen,
                            ENGINES[0]))
    return ENGINES[0]


def diarize_token() -> str:
    """The Hugging Face token speakers are told apart with, or "" - without
    one there is no diarization model to fetch."""
    return settings.value(TOKEN_VARIABLE).strip()


def _whisperx_threads(plan: Mapping) -> str:
    """A WhisperX run's threads: the plan's GPU share where the run is on the
    GPU, the plan's CPU width otherwise."""
    if plan.get("device") == "cuda" and plan.get("whisperxThreads"):
        return str(plan["whisperxThreads"])
    return str(plan["threads"])


def command(inputs, output_dir: str, *, model: str, plan: Mapping,
            output_format: str, task: str = "", language: str = "",
            cued: bool = False, diarize: bool = False,
            initial_prompt: str = "", quiet: bool = False) -> list:
    """The argv of one transcription of ``inputs`` into ``output_dir``: one
    process, so one load of the model for them all.

    ``plan`` is the settled plan (:func:`init_whisper_model`, or
    :func:`on_the_cpu`), ``model`` the one of its two models this run uses.
    ``cued`` asks for subtitle-shaped cues, cut at the words where the run is
    batched. ``diarize`` tells the speakers apart, which only WhisperX does;
    otherwise the engine is the :data:`ENGINE_VARIABLE` setting's. ``quiet``
    keeps the transcript out of what the run prints.

    Both engines name a transcript after its input, the extension dropped, and
    both pass over an input they cannot transcribe and exit 0 - so what a
    caller trusts is the file, never the status.
    """
    slots = int(plan.get("batchSlots") or 0)
    head = [*inputs, "--output_dir", output_dir, "--model", model]
    if task:
        head += ["--task", task]
    if language:
        head += ["--language", language]
    lines = ["--max_line_width", str(WHISPER_LINE_WIDTH),
             "--max_line_count", str(WHISPER_LINE_COUNT)]
    prompt = ["--initial_prompt", initial_prompt] if initial_prompt else []
    if diarize or engine() == "whisperx":
        # WhisperX always batches, so a plan with no slots runs one window at
        # a time. Its lines are cut at the words alignment finds, and a
        # translation is not aligned - it refuses the line flags outright.
        argv = [*launcher(plan["device"], WHISPERX_COMMAND), *head,
                "--compute_type", plan["computeType"],
                "--device", plan["device"],
                "--threads", str(_whisperx_threads(plan)),
                "--batch_size", str(max(slots, 1)), *prompt]
        if cued and task != "translate":
            argv += lines
        if diarize:
            argv += ["--diarize"]
        return argv + ["--output_format", output_format,
                       "--verbose", "False", "--print_progress", "False"]
    # Nought slots is the unbatched path. The line flags ride with the batch
    # because batching segments on the voice detection alone, which writes
    # one cue per speech run.
    batch = (["--batched", "True", "--batch_size", str(slots)]
             if slots else [])
    if slots and cued:
        batch += ["--word_timestamps", "True", *lines]
    argv = [*launcher(plan["device"]), *head,
            "--compute_type", plan["computeType"],
            "--vad_filter", "True", *prompt, *batch,
            "--output_format", output_format, "--device", plan["device"],
            "--threads", str(plan["threads"])]
    return argv + (["--verbose", "False"] if quiet else [])
