"""The OCR engines a step reads pictures of text with, and the order to try
them in.

The best reader comes first and the one that always runs last, so a step works
on any machine, at whatever that machine can do:

1. ``vision``, a vision model of the step's own roster task
   (:mod:`medialib.lib.llmroster`), under -A;
2. ``paddle`` (PP-OCR) on the GPU, where its install has CUDA and the card has
   :data:`PADDLE_GPU_MIB` free - asked afresh each time, since another program
   may hold the card;
3. ``tesseract`` on the CPU;
4. ``paddle`` on the CPU, with the GPU hidden from it.

A GPU too full after all is one more failure the next engine answers. What each
engine is run with, and what counts as having read something, is the step's.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import Callable

from medialib.lib import enums, gpu, llmclient, llmroster, modelserver

__all__ = ["ENGINES", "PADDLE_GPU_MIB", "card_turn", "environment", "order",
           "paddle_has_cuda", "paddle_on_gpu", "said", "tesseract_languages",
           "vision_options"]

ENGINES = ("vision", "paddle", "tesseract")

# The free VRAM, in MiB, paddle is tried on the GPU with: its detection and
# recognition models take about 1.5 GiB between them.
PADDLE_GPU_MIB = 2048

# Asked once a run.
_tesseract_languages: set[str] | None = None
_paddle_cuda: bool | None = None


def order(variable: str, task: llmroster.Task,
          environ=None) -> tuple[tuple[str, str], ...]:
    """The engines to try, in order, as (engine, device): device is "cpu"
    for an engine to keep off the GPU, "" for one left to choose.

    The names the setting ``variable`` gives, the known ones, in its order;
    or, without it, the order the module says. ``vision`` only where the
    roster has a model for ``task``."""
    environ = os.environ if environ is None else environ
    has_vision = bool(llmroster.optional(task, environ)[0])
    named = (environ.get(variable) or "").replace(",", " ").split()
    if named:
        chosen = [enums.shell_lower(name) for name in named]
        return tuple((name, "") for name in dict.fromkeys(chosen)
                     if name in ENGINES and (name != "vision" or has_vision))
    found = [("vision", "")] if has_vision else []
    if paddle_on_gpu():
        found.append(("paddle", ""))
    found.append(("tesseract", ""))
    found.append(("paddle", "cpu"))
    return tuple(found)


def paddle_on_gpu() -> bool:
    """Whether paddle can read on the GPU now: its install has CUDA, and the
    card has :data:`PADDLE_GPU_MIB` free."""
    return paddle_has_cuda() and modelserver.free_vram() >= PADDLE_GPU_MIB


def paddle_has_cuda() -> bool:
    """Whether the Python paddleocr runs in has a paddle built with CUDA:
    asked of the interpreter its script names."""
    global _paddle_cuda
    if _paddle_cuda is None:
        _paddle_cuda = False
        script = shutil.which("paddleocr")
        try:
            with open(script or "", "rb") as handle:
                first = handle.readline().decode("utf-8", "replace")
            if first.startswith("#!"):
                done = subprocess.run(
                    [first[2:].strip(), "-c",
                     "import paddle; "
                     "print(paddle.device.is_compiled_with_cuda())"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, timeout=120)
                _paddle_cuda = done.stdout.strip().endswith("True")
        except (OSError, subprocess.TimeoutExpired):
            pass
    return _paddle_cuda


def tesseract_languages() -> set[str]:
    """The languages tesseract has data for, by their data files' names;
    empty where it is not installed."""
    global _tesseract_languages
    if _tesseract_languages is None:
        try:
            done = subprocess.run(["tesseract", "--list-langs"],
                                  stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  errors="replace")
            _tesseract_languages = {line.strip()
                                    for line in done.stdout.splitlines()[1:]}
        except OSError:
            _tesseract_languages = set()
    return _tesseract_languages


def card_turn(engine: str, device: str,
              log: Callable[[str], None]) -> contextlib.AbstractContextManager:
    """What ``engine`` runs in: paddle on the GPU reads in the card's turn, so
    no model is loaded onto it meanwhile; on the CPU nothing is waited for."""
    if engine == "paddle" and device != "cpu":
        return modelserver.card_turn(gpu.OCR, PADDLE_GPU_MIB, log)
    return contextlib.nullcontext()


def environment(device: str) -> dict[str, str] | None:
    """The environment an engine is started with on ``device``: None for this
    process's own, or one with the GPU hidden."""
    return dict(os.environ, CUDA_VISIBLE_DEVICES="") if device == "cpu" else None


def said(engine: str, device: str) -> str:
    return engine + " (CPU)" if device == "cpu" else engine


def vision_options(llm: llmclient.Llm) -> dict | None:
    """Per-request options for reading text off pictures on the openai
    protocol: deterministic on local servers, and without thinking there when
    the task asks for none (its effort goes as ``reasoning_effort``; this is
    the switch the servers that ignore it read) - with any option configured
    on ``llm`` taking precedence."""
    if llm.api != "openai":
        return None
    options: dict = {}
    if llm.local:
        options = {"temperature": 0}
        if llm.effort == "none":
            options["chat_template_kwargs"] = {"enable_thinking": False}
    options.update(llm.options)
    return options or None
