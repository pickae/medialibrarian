"""Which images inside an e-book are advertising or a publisher's promotion, for
``ingest-books -d``.

The images are judged by :mod:`medialib.lib.aiads`; here is what is particular to
an e-book:

* the book's own cover, declared in the ``.opf`` manifest or named
  ``cover.<ext>``, is not looked at and stays;
* an image whose name holds a junk word is looked at like the others, first, so
  one that is part of the book after all is kept;
* a picture is described by its path and size inside the book;
* where no model could look - the ``bookJunkImagesLlm`` setting is ``off``, none
  is set up, or none sees pictures - the junk words in the names decide.
"""

from __future__ import annotations

import os
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence

from medialib.lib import (
    aiads,
    formatting,
    llmclient,
    llmpages,
    llmroster,
    runlog,
)

__all__ = [
    "KIND",
    "MAX_IMAGES_PER_BOOK",
    "batch_prompt",
    "junk_images",
    "matches_junk_name",
    "prompt",
]

# Cap on candidate images inspected per book so an image-heavy textbook does
# not trigger hundreds of vision calls. Substring matches are always inspected
# first; anything past the cap is kept untouched.
MAX_IMAGES_PER_BOOK = 64

# Whether a model is asked at all: on unless set to off.
SWITCH_VARIABLE = "bookJunkImagesLlm"

KIND = aiads.Kind(
    task=llmroster.BOOK_IMAGE_CHECK,
    switch=SWITCH_VARIABLE,
    purpose="images",
    what="e-book",
    unit="image",
    role=(
        "You classify images extracted from an e-book to decide whether "
        "each picture is part of the book or advertising / publisher "
        "promotional junk."
    ),
    keep=(
        "the book's own cover, title page, or half-title",
        "story illustrations, chapter headings, drop caps, ornaments, scene breaks",
        "maps, diagrams, charts, tables, equations, sheet music, photographs",
        "author portraits, publisher imprint/colophon logos on title or copyright pages",
    ),
    safety=(
        "never guess that an illustration, a decorative graphic or an unclear "
        "picture is an ad. Filenames can be misleading (a real illustration may "
        'contain "teaser" or "backadd", and an advert may have a generic '
        "name): judge primarily from what the picture shows, using the book "
        "title and filename only as context.",
    ),
)


def matches_junk_name(path: str, junk_substrings: Sequence[str]) -> bool:
    """Whether the file's basename matches any fixed junk-name substring."""
    lowered = os.path.basename(path).lower()
    return any(word.lower() in lowered for word in junk_substrings)


def prompt(relative_path: str, book_name: str = "", *, title: str = "",
           author: str = "", matched_substring: bool = False,
           size_bytes: int | None = None) -> str:
    """What the vision model is told alongside one e-book image."""
    lines = ["Classify the e-book image shown above as part of the book or advertising."]
    context: list[str] = []
    if book_name:
        context.append("E-book file: %s" % book_name)
    if title:
        context.append("Book title: %s" % title)
    if author:
        context.append("Author: %s" % author)
    size_part = " (%s)" % formatting.fmt_bytes(size_bytes) if size_bytes is not None else ""
    context.append("Image path inside e-book: %s%s" % (relative_path, size_part))
    if matched_substring:
        context.append(
            "Note: its filename matched a junk-name heuristic, which can be a "
            "false positive - judge from the picture itself.")
    lines.append("\n".join(context))
    lines.append(
        'Answer with JSON only: {"verdict": "book" | "ad" | "unsure", '
        '"confidence": "high" | "medium" | "low", "why": "<one short sentence>"}')
    return "\n\n".join(lines) + "\n"


def batch_prompt(pictures: Sequence[tuple[str, bool, int | None]],
                 book_name: str = "", *, title: str = "",
                 author: str = "") -> str:
    """What the vision model is told alongside several e-book images, each
    shown after its ``Image N:`` label. ``pictures`` are each image's
    ``(relative_path, matched_substring, size_bytes)``, in the order shown."""
    count = len(pictures)
    lines = ["Classify each of the %d e-book images shown below, each after "
             "its number, as part of the book or advertising. Judge each "
             "picture on its own." % count]
    context: list[str] = []
    if book_name:
        context.append("E-book file: %s" % book_name)
    if title:
        context.append("Book title: %s" % title)
    if author:
        context.append("Author: %s" % author)
    if context:
        lines.append("\n".join(context))
    described: list[str] = []
    for number, (relative_path, matched, size_bytes) in enumerate(pictures, 1):
        size_part = (" (%s)" % formatting.fmt_bytes(size_bytes)
                     if size_bytes is not None else "")
        note = (" - its filename matched a junk-name heuristic, which can be "
                "a false positive: judge from the picture itself"
                if matched else "")
        described.append("Image %d: %s%s%s" % (number, relative_path,
                                               size_part, note))
    lines.append("\n".join(described))
    lines.append(
        "Answer with a JSON array only, of exactly %d objects, one per image "
        'in order: [{"verdict": "book" | "ad" | "unsure", '
        '"confidence": "high" | "medium" | "low", '
        '"why": "<one short sentence>"}, ...]' % count)
    return "\n\n".join(lines) + "\n"


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _opf_metadata(directory: str) -> tuple[str, str, set[str]]:
    """Best-effort ``(title, author, cover_paths)`` from any ``.opf`` package
    document under ``directory``. Malformed or absent files yield empty values."""
    title = ""
    author = ""
    covers: set[str] = set()
    for parent, _dirs, names in os.walk(directory):
        for name in sorted(names):
            if not name.lower().endswith(".opf"):
                continue
            opf_path = os.path.join(parent, name)
            try:
                tree = ET.parse(opf_path)
            except (ET.ParseError, OSError, ValueError):
                continue
            root = tree.getroot()
            cover_ids: set[str] = set()
            items_by_id: dict[str, str] = {}
            for element in root.iter():
                tag = element.tag.rsplit("}", 1)[-1].lower()
                if tag == "title" and not title:
                    text = " ".join((element.text or "").split())
                    if text:
                        title = text
                elif tag == "creator" and not author:
                    text = " ".join((element.text or "").split())
                    if text:
                        author = text
                elif tag == "meta":
                    if (element.attrib.get("name") or "").strip().lower() == "cover":
                        content = (element.attrib.get("content") or "").strip()
                        if content:
                            cover_ids.add(content)
                elif tag == "item":
                    href = (element.attrib.get("href") or "").strip()
                    if not href:
                        continue
                    item_id = (element.attrib.get("id") or "").strip()
                    resolved = _norm_path(
                        os.path.join(parent, urllib.parse.unquote(href)))
                    if item_id:
                        items_by_id[item_id] = resolved
                    props = (element.attrib.get("properties") or "").split()
                    if "cover-image" in props:
                        covers.add(resolved)
            for cover_id in cover_ids:
                if cover_id in items_by_id:
                    covers.add(items_by_id[cover_id])
            if title or author or covers:
                break
    return title, author, covers


def _is_cover_path(path: str, opf_covers: set[str],
                   junk_substrings: Sequence[str]) -> bool:
    """Whether ``path`` is the book's own cover: declared in the ``.opf``
    manifest, or named ``cover.<ext>`` (unless explicitly matched by a custom
    junk substring)."""
    if _norm_path(path) in opf_covers:
        return True
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return stem == "cover" and not matches_junk_name(path, junk_substrings)


def _for_looking(path: str, dest: str) -> str:
    """``path`` as a JPEG to look at, or itself where it cannot be converted."""
    return llmpages.prepared(path, dest, original=llmpages.ALWAYS)


def _size(path: str) -> int | None:
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def junk_images(directory: str, image_paths: Sequence[str],
                junk_substrings: Sequence[str], *, book_name: str = "",
                lookers: Sequence[llmclient.Llm] | None = None,
                meter_file: str = "",
                prepare: Callable[[str, str], str] | None = None) -> list[str]:
    """Which of ``image_paths``, inside the unpacked e-book ``directory``, are
    to be deleted: the confident ads among the first
    :data:`MAX_IMAGES_PER_BOOK`, those named like junk before the others. Where
    no model could look, the ones named like junk."""
    if not image_paths:
        return []
    named = [path for path in image_paths
             if matches_junk_name(path, junk_substrings)]
    if lookers is None:
        lookers = aiads.models_for(KIND)
    if not lookers or not aiads.enabled(KIND):
        return named

    title, author, covers = _opf_metadata(directory)
    images = [path for path in image_paths
              if not _is_cover_path(path, covers, junk_substrings)]
    images.sort(key=lambda path: path not in named)
    del images[MAX_IMAGES_PER_BOOK:]
    if not images:
        return []
    labels = [os.path.relpath(path, directory).replace(os.sep, "/")
              for path in images]
    shown = [(label, path in named, _size(path))
             for label, path in zip(labels, images, strict=True)]

    def alone(number: int) -> str:
        label, matched, size = shown[number - 1]
        return prompt(label, book_name, title=title, author=author,
                      matched_substring=matched, size_bytes=size)

    with tempfile.TemporaryDirectory(prefix="aibookimg.") as scratch:
        judged = aiads.judge(
            images, KIND, name=book_name, labels=labels, models=lookers,
            group=lambda numbers: batch_prompt(
                [shown[number - 1] for number in numbers], book_name,
                title=title, author=author),
            alone=alone, prepare=prepare or _for_looking, scratch=scratch,
            meter_file=meter_file)
    if not judged.looked:
        return named
    dropped = aiads.to_drop(judged.verdicts, KIND, paths=images,
                            name=book_name, labels=labels)
    for at, path in enumerate(images):
        if path in named and at not in dropped:
            runlog.log("%s: kept, though it is named like junk" % labels[at])
    return [images[at] for at in sorted(dropped)]
