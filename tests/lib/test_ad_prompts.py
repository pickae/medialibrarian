"""What the checks for advertisement pages tell a model, word for word.

The prompts were tuned on real books, where a small change of wording moves
verdicts, so each is kept in ``tests/data/adPrompts`` as it is sent. A change
that means to alter one writes them again (``REGEN=1``) and is judged by the
difference.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib

import pytest

from medialib.lib import aibookimages, aicomicads, aicomicscan, aidocumentads
from medialib.lib.comicchapters import ComicChapter

pytestmark = pytest.mark.pure

HOME = pathlib.Path(__file__).parents[1] / "data" / "adPrompts"
_JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 100


class _Listening:
    """A model that answers nothing and keeps what it was told."""

    name = model = "listening"
    harness = context_tokens = None

    def __init__(self):
        self.told = []

    @contextlib.contextmanager
    def serving(self, _log):
        yield self

    def lanes(self):
        return 1

    def sees_images(self):
        return True

    def ask_pictures(self, system, group, alone, images, _tally, **_options):
        self.told.append({"system": system, "together": group, "alone": list(alone)})
        return [None] * len(images)


def _comic(paths, model):
    aicomicads.verdicts(
        paths, book_name="Series/Ember Coast 05.cbz", models=[model],
        chapters=[ComicChapter(0, "Part One"), ComicChapter(2, "")],
        prepare=lambda path, _dest: path)


def _comic_and_chapters(paths, model):
    aicomicscan.scan_pages(paths, book_name="Series/Ember Coast 05.cbz",
                           models=[model], prepare=lambda path, _dest: path)


def _document(paths, model):
    aidocumentads.verdicts(paths, doc_name="Pump Manual", models=[model],
                           prepare=lambda path, _dest: path)


def _book(paths, model):
    folder = pathlib.Path(paths[0]).parent
    (folder / "content.opf").write_text(
        '<package xmlns:dc="http://purl.org/dc/elements/1.1/"><metadata>'
        "<dc:title>The Salt Lantern</dc:title><dc:creator>Orla Vennick"
        "</dc:creator></metadata></package>", encoding="utf-8")
    aibookimages.junk_images(str(folder), paths, ("3.jpg",),
                             book_name="The Salt Lantern.epub", lookers=[model],
                             prepare=lambda path, _dest: path)


@pytest.mark.parametrize("name, check, batch", [
    ("comic", _comic, "comicAdsBatch"),
    ("comicAndChapters", _comic_and_chapters, "comicAdsBatch"),
    ("document", _document, "documentAdsBatch"),
    ("book", _book, "bookJunkImagesBatch")])
def test_a_check_tells_the_model_what_it_always_told_it(
        tmp_path, monkeypatch, name, check, batch):
    monkeypatch.setenv(aibookimages.KIND.switch, "on")
    monkeypatch.setenv(batch, "3")
    paths = []
    for number in range(1, 5):
        path = tmp_path / ("%d.jpg" % number)
        path.write_bytes(_JPEG)
        paths.append(str(path))
    model = _Listening()
    check(paths, model)
    assert len({told["system"] for told in model.told}) == 1
    said = json.dumps({"system": model.told[0]["system"].split("\n"), "asked": [
        {"together": told["together"].split("\n"),
         "alone": [one.split("\n") for one in told["alone"]]}
        for told in model.told]}, indent=1, ensure_ascii=False) + "\n"
    kept = HOME / (name + ".json")
    if os.environ.get("REGEN"):
        kept.parent.mkdir(exist_ok=True)
        kept.write_text(said, encoding="utf-8")
    assert said == kept.read_text(encoding="utf-8")
