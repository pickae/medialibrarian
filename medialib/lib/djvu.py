"""Decoding DjVu documents to PDF and writing searchable DjVu from PDF.

:func:`to_pdf` turns a DjVu document into a PDF of its page images via
``ddjvu``, so the rest of the document pipeline can prepare, OCR or recreate it
like any other scan. :func:`from_pdf` turns a finished PDF - with its invisible
text layer, bookmarks, links, page labels and crop - into a bundled DjVu via
``pdf2djvu``.
"""

from __future__ import annotations

import os
import subprocess

from medialib.lib import (
    enums,
    llmclient,
    resolutionlimit,
    runcontext,
    runlog,
    toolcapture,
)

__all__ = [
    "DECODE_TOOLS",
    "ENCODE_TOOLS",
    "EXTENSIONS",
    "DjvuError",
    "from_pdf",
    "is_djvu",
    "to_pdf",
]

EXTENSIONS = ("djvu", "djv")
DECODE_TOOLS = ("ddjvu",)
ENCODE_TOOLS = ("pdf2djvu",)

# The resolution range pdf2djvu accepts for -d / --dpi.
_MIN_DPI = 72
_MAX_DPI = 6000


class DjvuError(Exception):
    """A DjVu document could not be decoded or written; the message says why."""


def is_djvu(path: str) -> bool:
    """Whether ``path`` carries a DjVu file extension."""
    return enums.lower_extension_of(path) in EXTENSIONS


def to_pdf(src: str, dest: str) -> None:
    """Decode the DjVu file ``src`` to a PDF at ``dest``."""
    if runcontext.interrupted():
        raise llmclient.RunInterruptedError("the run was interrupted")
    done = toolcapture.watched(
        ["ddjvu", "-format=pdf", os.path.abspath(src), os.path.abspath(dest)],
        announce=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if runcontext.interrupted():
        raise llmclient.RunInterruptedError("the run was interrupted")
    if done.returncode != 0 or not os.path.isfile(dest) or not os.path.getsize(dest):
        raise DjvuError("%s could not be decoded from DjVu" % os.path.basename(src))


def from_pdf(src: str, dest: str, *,
             limit: resolutionlimit.Limit = resolutionlimit.NONE,
             jobs: int | None = None) -> None:
    """Encode the PDF ``src`` as a bundled DjVu at ``dest``, keeping its text
    layer, bookmarks, links, page labels and crop."""
    if runcontext.interrupted():
        raise llmclient.RunInterruptedError("the run was interrupted")
    argv = ["pdf2djvu", "-q", "-o", os.path.abspath(dest)]
    if limit.dpi:
        dpi = max(_MIN_DPI, min(_MAX_DPI, int(round(limit.dpi))))
        argv += ["-d", str(dpi)]
    workers = runlog.jobs_per_core(2) if jobs is None else max(1, jobs)
    if workers > 1:
        argv += ["-j", str(workers)]
    argv.append(os.path.abspath(src))
    done = toolcapture.watched(
        argv, announce=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if runcontext.interrupted():
        raise llmclient.RunInterruptedError("the run was interrupted")
    if done.returncode != 0 or not os.path.isfile(dest) or not os.path.getsize(dest):
        raise DjvuError("%s could not be written as DjVu" % os.path.basename(src))
