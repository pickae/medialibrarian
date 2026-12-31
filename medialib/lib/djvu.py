"""Decoding DjVu documents to PDF and writing searchable DjVu from PDF.

:func:`to_pdf` turns a DjVu document into a PDF of its page images via
``ddjvu``, so the rest of the document pipeline can prepare, OCR or recreate it
like any other scan. :func:`from_pdf` turns a finished PDF - with its invisible
text layer, bookmarks, links, page labels and crop - into a bundled DjVu via
``pdf2djvu``.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator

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
    "TEXT_TOOLS",
    "DjvuError",
    "as_pdf",
    "can_decode",
    "from_pdf",
    "is_djvu",
    "to_pdf",
]

EXTENSIONS = enums.DJVU_EXTENSIONS
DECODE_TOOLS = ("ddjvu",)
ENCODE_TOOLS = ("pdf2djvu",)
TEXT_TOOLS = ("djvutxt",)

# The resolution range pdf2djvu accepts for -d / --dpi.
_MIN_DPI = 72
_MAX_DPI = 6000


class DjvuError(Exception):
    """A DjVu document could not be decoded or written; the message says why."""


def is_djvu(path: str) -> bool:
    """Whether ``path`` carries a DjVu file extension."""
    return enums.lower_extension_of(path) in EXTENSIONS


def can_decode() -> bool:
    """Whether the tools needed to decode DjVu to PDF are on PATH."""
    return all(shutil.which(tool) is not None for tool in DECODE_TOOLS)


def to_pdf(src: str, dest: str, *, page: int | None = None) -> None:
    """Decode the DjVu file ``src`` (or a single 1-based ``page``) to a PDF at
    ``dest``."""
    if runcontext.interrupted():
        raise llmclient.RunInterruptedError("the run was interrupted")
    argv = ["ddjvu", "-format=pdf"]
    if page is not None:
        argv.append("-page=%d" % page)
    argv += [os.path.abspath(src), os.path.abspath(dest)]
    done = toolcapture.watched(
        argv, announce=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if runcontext.interrupted():
        raise llmclient.RunInterruptedError("the run was interrupted")
    if done.returncode != 0 or not os.path.isfile(dest) or not os.path.getsize(dest):
        raise DjvuError("%s could not be decoded from DjVu" % os.path.basename(src))


@contextlib.contextmanager
def as_pdf(path: str, *, page: int | None = None,
           scratch_dir: str | None = None) -> Iterator[str]:
    """Yield ``path`` as a PDF: unchanged for a non-DjVu file, or decoded to a
    temporary PDF (and removed on exit) for a DjVu file."""
    if not is_djvu(path):
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="medialibDjvu-",
                                     dir=scratch_dir) as folder:
        pdf = os.path.join(folder, "decoded.pdf")
        to_pdf(path, pdf, page=page)
        yield pdf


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
