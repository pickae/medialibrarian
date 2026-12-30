"""Film grain taken out of a video on the GPU, ahead of an encoder that cannot do it
itself (convert-video's ``-g scrub``), or ahead of a software encoder whose card has
answered for the step (its denoise moved off the CPU).

The filter is a small CUDA program, ``config/grainscrub.cu``, that stands in a pipe
between the ffmpeg that decodes and the one that encodes. It is built with the CUDA
toolkit's ``nvcc`` the first time it is needed, and kept under a name that says which
source it was built from.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess

from medialib import commands
from medialib.lib import safety

__all__ = ["P010_FORMAT", "PIXEL_FORMAT", "READ_ARGS", "WRITE_ARGS",
           "Unavailable", "pipeline_argv", "settle", "works"]

PIXEL_FORMAT = "format=yuv420p10le"
P010_FORMAT = "format=p010le"

# Raw pictures in Matroska, which carries each one's time and the HDR metadata.
WRITE_ARGS = ("-c:v", "rawvideo", "-allow_raw_vfw", "1", "-f", "matroska", "pipe:1")
# -seek_timestamp: a chunk whose first frame is not at 0 is not moved there.
READ_ARGS = ("-c:v", "rawvideo", "-seek_timestamp", "1", "-f", "matroska",
             "-i", "pipe:0")

_USUAL_NVCC = "/usr/local/cuda/bin/nvcc"


class Unavailable(Exception):
    """The filter cannot be had on this machine."""


def _nvcc() -> str:
    return shutil.which("nvcc") or shutil.which(_USUAL_NVCC) or ""


def settle() -> str:
    """The path of the filter, built first where it is not there yet. Raises
    :class:`Unavailable`."""
    source = os.path.join(commands.config_dir(), "grainscrub.cu")
    with open(source, "rb") as handle:
        mark = hashlib.sha256(handle.read()).hexdigest()[:12]
    folder = os.path.join(commands.script_dir(), "data", "grainscrub")
    binary = os.path.join(folder, "grainscrub-" + mark)
    if os.access(binary, os.X_OK):
        return binary
    nvcc = _nvcc()
    if not nvcc:
        raise Unavailable("its filter is built with the CUDA toolkit's nvcc, which is "
                          "neither on PATH nor in /usr/local/cuda/bin")
    libraries = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))),
                             "lib64")
    made = "%s.%d" % (binary, os.getpid())
    try:
        os.makedirs(folder, exist_ok=True)
        done = subprocess.run(
            [nvcc, "-O3", "-std=c++17", "-o", made, source, "-lcufft",
             "-Xlinker", "-rpath", "-Xlinker", libraries],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise Unavailable("nvcc could not build its filter:\n"
                              + done.stdout.decode("utf-8", "replace").strip())
        os.replace(made, binary)
    except OSError as failed:
        raise Unavailable("its filter could not be built: %s" % failed) from failed
    finally:
        safety.remove_quietly(made)
    return binary


# The level the proof-run below asks for: any level will do, as long as the
# filter is asked to do real work at one.
_PROBE_LEVEL = "10"


def works(binary: str) -> None:
    """Raise :class:`Unavailable` unless ``binary`` really runs on this
    machine's card. A moment of synthetic pictures is put through it - small
    enough that a card with little free still has room for it - because a
    filter built for another generation of card, or against a runtime the
    driver does not speak, builds fine and fails only here."""
    source = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "color=c=black:s=256x256:r=5:d=0.4",
        "-vf", PIXEL_FORMAT, *WRITE_ARGS,
    ]
    line = "set -o pipefail; %s | %s > /dev/null" % (
        shlex.join(source), shlex.join([binary, _PROBE_LEVEL]))
    try:
        done = subprocess.run(["bash", "-c", line], stdin=subprocess.DEVNULL,
                              capture_output=True)
    except OSError as failed:
        raise Unavailable(
            "its filter could not be tested on this machine's card: %s"
            % failed) from failed
    if done.returncode != 0:
        said = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise Unavailable(
            "its filter is built but does not run on this machine's card: %s"
            % (said[0] if said else "it ended with status %d"
               % done.returncode))


def pipeline_argv(binary: str, level: str, read: list, encode: list, *,
                  input_format: str = "") -> list:
    """The one command that decodes with ``read``, takes out the grain of the
    libsvtav1 film-grain ``level`` and encodes with ``encode``. One command, under
    pipefail and with its signals caught, for the reasons that
    :func:`medialib.lib.upscale.pipeline_argv` has."""
    scrub = [binary, level, input_format] if input_format else [binary, level]
    line = "set -o pipefail; trap : INT TERM HUP; %s | %s | %s" % (
        shlex.join(read), shlex.join(scrub), shlex.join(encode))
    return ["bash", "-c", line]
