"""Film grain taken out of a video on the GPU, ahead of an encoder that cannot do it
itself (convert-video's ``-g scrub``).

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

__all__ = ["DECODE_ARGS", "PIXEL_FORMAT", "READ_ARGS", "WRITE_ARGS", "Unavailable",
           "pipeline_argv", "settle"]

# The filter's pictures come from system memory either way, and the NVIDIA decoder
# puts them there several times faster than the Intel one.
DECODE_ARGS = ("-hwaccel", "cuda")

PIXEL_FORMAT = "format=yuv420p10le"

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


def pipeline_argv(binary: str, level: str, read: list, encode: list) -> list:
    """The one command that decodes with ``read``, takes out the grain of the
    libsvtav1 film-grain ``level`` and encodes with ``encode``. One command, under
    pipefail and with its signals caught, for the reasons that
    :func:`medialib.lib.upscale.pipeline_argv` has."""
    line = "set -o pipefail; trap : INT TERM HUP; %s | %s | %s" % (
        shlex.join(read), shlex.join([binary, level]), shlex.join(encode))
    return ["bash", "-c", line]
