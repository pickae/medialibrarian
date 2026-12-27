"""Tests for vision classification of e-book images vs advertising during
``ingest-books -d`` - medialib.lib.aibookimages.

What is pinned: prompt construction and strict JSON parsing; false-positive
substring rescue when the model sees book content or is unsure; removing
advertising only on high-confidence ``"ad"`` verdicts; always keeping images
on low/medium confidence, ``"unsure"``, malformed JSON, or ``LlmError``;
protecting the book's own cover; clean fallback to ``JUNK_IMAGE_SUBSTRINGS``
when switched off or when no vision model is available; ImageMagick
preparation and cleanup; logging and ``modelmeter`` recording.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import re

import pytest

from medialib.cli import ingest_books as ib
from medialib.lib import (
    aiads,
    aibookimages,
    llmclient,
    llmpages,
    llmrequest,
    llmroster,
    modelmeter,
)

pytestmark = pytest.mark.pure

_JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 100
_PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 100


class _VisionModel:
    """Stand-in vision model mapping relative paths (or a single default) to
    answers or exceptions, recording every prompt and picture shown."""

    def __init__(self, answers, *, sees: bool = True,
                 serve_error: Exception | None = None, name: str = "vision-stub"):
        self.answers = answers
        self.sees = sees
        self.serve_error = serve_error
        self.name = name
        self.model = name
        self.harness = None
        self.shown: list[tuple[str, str, list[bytes]]] = []

    # The client's own grouping and one-at-a-time fallback, over this ask.
    ask_pictures = llmclient.Llm.ask_pictures

    @contextlib.contextmanager
    def serving(self, log):
        if self.serve_error is not None:
            raise self.serve_error
        yield self

    def lanes(self) -> int:
        return 1

    def sees_images(self) -> bool:
        return self.sees

    def ask(self, system: str, prompt: str, tally=None, images=(), *,
            numbered: bool = False, **_request) -> str:
        raw_images = [pathlib.Path(p).read_bytes() for p in images]
        self.shown.append((system, prompt, raw_images))
        if isinstance(self.answers, Exception):
            raise self.answers
        if numbered and len(images) > 1 and isinstance(self.answers, dict):
            # A group: each "Image N: <path>" line answered as it would be
            # alone, the answers gathered into one array.
            described = re.findall(r"^Image \d+: (.*)$", prompt, re.MULTILINE)
            reply = "[%s]" % ", ".join(self._reply(line) for line in described)
        else:
            reply = self._reply(prompt)
        if isinstance(reply, Exception):
            raise reply
        if tally is not None:
            tally.add(0.5, 25, 400)
        return reply

    def _reply(self, prompt: str):
        if callable(self.answers):
            return self.answers(prompt)
        if isinstance(self.answers, dict):
            return next(
                (val for key, val in self.answers.items() if key in prompt),
                '{"verdict": "unsure", "confidence": "low", "why": "default"}',
            )
        return self.answers

    @property
    def groups(self) -> list[int]:
        """How many pictures each request showed, in order."""
        return [len(raw) for _system, _prompt, raw in self.shown]


def _as_is(path: str, _dest: str) -> str:
    return path


def _make_book(tmp_path: pathlib.Path, files: dict[str, bytes | str]) -> list[str]:
    images: list[str] = []
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        if rel.lower().endswith((".jpg", ".jpeg", ".png", ".svg")):
            images.append(str(path))
    return sorted(images)


@pytest.fixture(autouse=True)
def _enable_switch(monkeypatch):
    monkeypatch.setenv(aibookimages.KIND.switch, "on")


class TestPromptAndParsing:
    def test_prompt_carries_context_and_substring_warning(self):
        text = aibookimages.prompt(
            "OEBPS/images/teaser_dragon.jpg",
            "The Quiet Orchard.epub",
            title="The Quiet Orchard",
            author="Ann Mirelle",
            matched_substring=True,
            size_bytes=24_576,
        )
        assert "The Quiet Orchard.epub" in text
        assert "Book title: The Quiet Orchard" in text
        assert "Author: Ann Mirelle" in text
        assert "OEBPS/images/teaser_dragon.jpg" in text
        assert "false positive" in text
        assert '"verdict"' in text and '"confidence"' in text
        system_lower = aiads.system_prompt(aibookimages.KIND).lower()
        assert "when in doubt" in system_lower
        assert "small thumbnails" in system_lower
        assert "towards the end" in system_lower
        assert "differ from the rest in color scheme" in system_lower

    @pytest.mark.parametrize("raw, expected", [
        ('{"verdict": "ad", "confidence": "high", "why": "other book promo"}',
         aiads.Verdict("ad", "high", "other book promo")),
        ('Here is my answer:\n```json\n{"verdict": "BOOK", "confidence": "Medium", '
         '"why": "chapter map"}\n```',
         aiads.Verdict("book", "medium", "chapter map")),
        ('{"verdict": "unsure", "confidence": "low"}',
         aiads.Verdict("unsure", "low", "")),
    ])
    def test_parse_verdict_accepts_valid_json(self, raw, expected):
        assert aiads.parse_verdict(raw) == expected

    @pytest.mark.parametrize("bad", [
        "",
        "not json at all",
        "[]",
        '{"verdict": "ad"}',
        '{"confidence": "high"}',
        '{"verdict": "junk", "confidence": "high"}',
        '{"verdict": "ad", "confidence": "certain"}',
        '{"verdict": "ad", "confidence": 0.99}',
        '{"verdict": null, "confidence": "high"}',
    ])
    def test_parse_verdict_rejects_malformed_or_invalid_values(self, bad):
        verdict = aiads.parse_verdict(bad)
        assert verdict is None

    @pytest.mark.parametrize("verdict, confidence, drop", [
        ("ad", "high", True),
        ("ad", "medium", False),
        ("ad", "low", False),
        ("book", "high", False),
        ("book", "medium", False),
        ("unsure", "high", False),
        ("unsure", "low", False),
    ])
    def test_only_high_confidence_ad_is_dropped(self, verdict, confidence, drop):
        parsed = aiads.Verdict(verdict, confidence)
        assert aiads.to_drop([parsed], aibookimages.KIND,
                             paths=["a.jpg"]) == ({0} if drop else set())


class TestClassificationDecisions:
    def test_false_positive_substring_image_is_rescued_when_book_or_unsure(
            self, tmp_path):
        images = _make_book(tmp_path, {
            "OEBPS/images/teaser_illustration.jpg": _JPEG,
            "OEBPS/images/backadd_map.png": _PNG,
        })
        model = _VisionModel({
            "teaser_illustration.jpg":
                '{"verdict": "book", "confidence": "high", "why": "story illustration"}',
            "backadd_map.png":
                '{"verdict": "unsure", "confidence": "low", "why": "unclear sketch"}',
        })
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            book_name="Novel.epub", lookers=[model], prepare=_as_is,
        )
        assert dropped == []
        assert model.groups == [2]

    def test_high_confidence_ads_dropped_both_named_and_unnamed(self, tmp_path):
        images = _make_book(tmp_path, {
            "OEBPS/content.opf": (
                '<?xml version="1.0"?>'
                '<package xmlns:dc="http://purl.org/dc/elements/1.1/">'
                '<metadata><dc:title>The Salt Lantern</dc:title>'
                '<dc:creator>Orla Vennick</dc:creator></metadata>'
                '<manifest><item id="c" href="images/title_art.jpg" '
                'properties="cover-image"/></manifest></package>'
            ),
            "OEBPS/images/title_art.jpg": _JPEG,
            "OEBPS/images/cover.png": _PNG,
            "OEBPS/images/page1.jpg": _JPEG,
            "OEBPS/images/img_042.jpg": _JPEG,
            "OEBPS/images/teaser_promo.jpg": _JPEG,
        })
        model = _VisionModel({
            "page1.jpg":
                '{"verdict": "book", "confidence": "high", "why": "map of the salt flats"}',
            "img_042.jpg":
                '{"verdict": "ad", "confidence": "high", "why": "newsletter promo"}',
            "teaser_promo.jpg":
                '{"verdict": "ad", "confidence": "high", "why": "other book teaser"}',
        })
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            book_name="The Salt Lantern.epub", lookers=[model], prepare=_as_is,
        )
        assert sorted(pathlib.Path(p).name for p in dropped) == [
            "img_042.jpg", "teaser_promo.jpg"]
        # Both the OPF cover and cover.png were protected without asking the model.
        asked_prompts = "\n".join(p for _s, p, _i in model.shown)
        assert "title_art.jpg" not in asked_prompts
        assert "cover.png" not in asked_prompts
        assert "Book title: The Salt Lantern" in asked_prompts
        assert "Author: Orla Vennick" in asked_prompts

    @pytest.mark.parametrize("reply", [
        '{"verdict": "ad", "confidence": "low", "why": "maybe an ad"}',
        '{"verdict": "ad", "confidence": "medium", "why": "probably promo"}',
        '{"verdict": "unsure", "confidence": "high", "why": "cannot tell"}',
        "sorry, I cannot classify this image",
        '{"verdict": "ad"}',
        llmclient.LlmError("server timed out"),
    ])
    def test_ambiguous_malformed_or_error_always_keeps_the_image(
            self, tmp_path, reply):
        images = _make_book(tmp_path, {
            "OEBPS/images/teaser_maybe.jpg": _JPEG,
            "OEBPS/images/img01.jpg": _JPEG,
        })
        model = _VisionModel(reply)
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert dropped == []

    def test_serving_error_keeps_images_instead_of_dropping(self, tmp_path):
        images = _make_book(tmp_path, {
            "OEBPS/images/teaser_ad.jpg": _JPEG,
            "OEBPS/images/page1.jpg": _JPEG,
        })
        model = _VisionModel("{}", serve_error=llmclient.LlmError("connection refused"))
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert dropped == []

    def test_switch_off_falls_back_to_junk_substrings(self, tmp_path, monkeypatch):
        monkeypatch.setenv(aibookimages.KIND.switch, "off")
        images = _make_book(tmp_path, {
            "OEBPS/images/teaser_ad.jpg": _JPEG,
            "OEBPS/images/BackAdd.png": _PNG,
            "OEBPS/images/page1.jpg": _JPEG,
        })
        model = _VisionModel('{"verdict": "book", "confidence": "high"}')
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert sorted(pathlib.Path(p).name for p in dropped) == [
            "BackAdd.png", "teaser_ad.jpg"]
        assert model.shown == []

    def test_no_vision_model_falls_back_to_junk_substrings(self, tmp_path, monkeypatch):
        llmroster.forget()
        for name in llmclient.SETTING_FIELDS.values():
            monkeypatch.delenv(name, raising=False)
        images = _make_book(tmp_path, {
            "OEBPS/images/teaser_ad.jpg": _JPEG,
            "OEBPS/images/page1.jpg": _JPEG,
        })
        # Empty roster from environment:
        dropped_none = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS, prepare=_as_is,
        )
        assert [pathlib.Path(p).name for p in dropped_none] == ["teaser_ad.jpg"]

        # Looker present but cannot see images:
        blind = _VisionModel('{"verdict": "book", "confidence": "high"}', sees=False)
        dropped_blind = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[blind], prepare=_as_is,
        )
        assert [pathlib.Path(p).name for p in dropped_blind] == ["teaser_ad.jpg"]
        assert blind.shown == []

    def test_cap_prioritises_substring_matches_and_keeps_overflow(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(aibookimages, "MAX_IMAGES_PER_BOOK", 2)
        images = _make_book(tmp_path, {
            "OEBPS/images/a.jpg": _JPEG,
            "OEBPS/images/b.jpg": _JPEG,
            "OEBPS/images/c.jpg": _JPEG,
            "OEBPS/images/teaser_hero.jpg": _JPEG,
        })
        model = _VisionModel({
            "teaser_hero.jpg":
                '{"verdict": "book", "confidence": "high", "why": "hero art"}',
            "a.jpg":
                '{"verdict": "ad", "confidence": "high", "why": "promo"}',
        })
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert model.groups == [2]
        asked = model.shown[0][1]
        assert asked.index("teaser_hero.jpg") < asked.index("a.jpg")
        assert "b.jpg" not in asked and "c.jpg" not in asked
        assert [pathlib.Path(p).name for p in dropped] == ["a.jpg"]


_AD = {"verdict": "ad", "confidence": "high", "why": "promo"}
_BOOK = {"verdict": "book", "confidence": "high", "why": "illustration"}


class TestBatching:
    def test_images_are_grouped_by_the_setting(self, tmp_path, monkeypatch):
        monkeypatch.setenv("bookJunkImagesBatch", "2")
        images = _make_book(tmp_path, {
            "OEBPS/images/p1.jpg": _JPEG,
            "OEBPS/images/p2.jpg": _JPEG,
            "OEBPS/images/p3.jpg": _JPEG,
            "OEBPS/images/p4.jpg": _JPEG,
            "OEBPS/images/p5.jpg": _JPEG,
        })
        model = _VisionModel({"p4.jpg": json.dumps(_AD), "p5.jpg": json.dumps(_AD)})
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            book_name="Paper Kites.epub", lookers=[model], prepare=_as_is,
        )
        assert model.groups == [2, 2, 1]
        assert sorted(pathlib.Path(p).name for p in dropped) == ["p4.jpg", "p5.jpg"]
        first = model.shown[0][1]
        assert "Image 1: OEBPS/images/p1.jpg" in first
        assert "Image 2: OEBPS/images/p2.jpg" in first
        assert "exactly 2 objects" in first
        assert "E-book file: Paper Kites.epub" in first
        # A group of one is asked as a single image is.
        assert "shown above" in model.shown[2][1]

    def test_batch_verdicts_map_to_their_images_in_order(self, tmp_path, monkeypatch):
        monkeypatch.setenv("bookJunkImagesBatch", "3")
        images = _make_book(tmp_path, {
            "OEBPS/images/a1.jpg": _JPEG,
            "OEBPS/images/a2.png": _PNG,
            "OEBPS/images/a3.jpg": _JPEG,
        })
        model = _VisionModel(lambda _prompt: json.dumps([_BOOK, _AD, _BOOK]))
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert model.groups == [3]
        assert model.shown[0][2] == [_JPEG, _PNG, _JPEG]
        assert [pathlib.Path(p).name for p in dropped] == ["a2.png"]

    @pytest.mark.parametrize("batch_reply", [
        "I cannot tell which is which.",
        json.dumps(_AD),
        json.dumps([_AD]),
        llmclient.LlmError("the batch timed out"),
    ])
    def test_bad_batch_answer_falls_back_to_one_at_a_time(
            self, tmp_path, monkeypatch, batch_reply):
        monkeypatch.setenv("bookJunkImagesBatch", "2")
        images = _make_book(tmp_path, {
            "OEBPS/images/b1.jpg": _JPEG,
            "OEBPS/images/b2.jpg": _JPEG,
        })

        def answer(prompt: str):
            if "JSON array" in prompt:
                return batch_reply
            return json.dumps(_AD if "b2.jpg" in prompt else _BOOK)

        model = _VisionModel(answer)
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert model.groups == [2, 1, 1]
        assert [pathlib.Path(p).name for p in dropped] == ["b2.jpg"]

    def test_unreadable_entry_alone_is_asked_again(self, tmp_path, monkeypatch):
        monkeypatch.setenv("bookJunkImagesBatch", "3")
        images = _make_book(tmp_path, {
            "OEBPS/images/c1.jpg": _JPEG,
            "OEBPS/images/c2.jpg": _JPEG,
            "OEBPS/images/c3.jpg": _JPEG,
        })

        def answer(prompt: str):
            if "JSON array" in prompt:
                return json.dumps([_AD, {"verdict": "ad", "confidence": "sure"}, _BOOK])
            return json.dumps(_AD)

        model = _VisionModel(answer)
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert model.groups == [3, 1]
        assert "c2.jpg" in model.shown[1][1]
        assert sorted(pathlib.Path(p).name for p in dropped) == ["c1.jpg", "c2.jpg"]

    def test_picture_not_prepared_for_looking_is_asked_alone(self, tmp_path):
        images = _make_book(tmp_path, {
            "OEBPS/images/d1.jpg": _JPEG,
            "OEBPS/images/d2.svg": "<svg/>",
            "OEBPS/images/d3.jpg": _JPEG,
        })
        model = _VisionModel({"d2.svg": llmclient.LlmError("not a picture")})
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=_as_is,
        )
        assert model.groups == [2, 1]
        assert "d2.svg" in model.shown[1][1]
        assert dropped == []


class TestMeterLoggingAndIntegration:
    def test_modelmeter_records_and_decisions_are_logged(
            self, tmp_path, capsys):
        images = _make_book(tmp_path, {
            "OEBPS/images/teaser_art.jpg": _JPEG,
            "OEBPS/images/promo_banner.jpg": _JPEG,
        })
        model = _VisionModel({
            "teaser_art.jpg":
                '{"verdict": "book", "confidence": "high", "why": "chapter art"}',
            "promo_banner.jpg":
                '{"verdict": "ad", "confidence": "high", "why": "buy next book"}',
        })
        meter = tmp_path / "bookImagesModel.meter"
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], meter_file=str(meter), prepare=_as_is,
        )
        assert [pathlib.Path(p).name for p in dropped] == ["promo_banner.jpg"]
        spans, tally = modelmeter.gathered(str(meter))
        assert (tally.requests, tally.tokens, tally.read) == (1, 25, 400)
        assert spans.all()
        output = capsys.readouterr().err
        assert "teaser_art.jpg: kept, though it is named like junk" in output
        assert "promo_banner.jpg: dropped ad (buy next book)" in output

    def test_for_looking_invokes_imagemagick_capped_at_look_geometry(
            self, tmp_path, monkeypatch):
        src = tmp_path / "big.png"
        src.write_bytes(_PNG)
        dest = tmp_path / "out.jpg"
        calls: list[list[str]] = []

        def fake_run(argv, **_kwargs):
            calls.append(list(argv))
            dest.write_bytes(_JPEG)

        monkeypatch.setattr(llmpages.subprocess, "run", fake_run)
        result = aibookimages._for_looking(str(src), str(dest))
        assert result == str(dest)
        assert calls
        assert llmpages.LOOK_GEOMETRY + ">" in calls[0]

    def test_report_image_model_prints_total_for_multiple_requests(
            self, tmp_path, capsys):
        meter = tmp_path / "bookImagesModel.meter"
        spans, tally = modelmeter.Spans(), modelmeter.Tally()
        spans.add(1.0, 2.5)
        tally.add(0.7, 20, 300)
        tally.add(0.8, 30, 400)
        modelmeter.record(str(meter), spans, tally)
        ib.report_image_model(str(meter))
        err = capsys.readouterr().err
        assert "Book-image model over the run:" in err
        assert "2 request(s)" in err

    def test_prepare_converts_and_cleans_up_temp_image(self, tmp_path):
        images = _make_book(tmp_path, {
            "OEBPS/images/vector.svg": "<svg/>",
        })
        created_dests: list[pathlib.Path] = []

        def fake_prepare(src: str, dest: str) -> str:
            pathlib.Path(dest).write_bytes(_JPEG)
            created_dests.append(pathlib.Path(dest))
            return dest

        model = _VisionModel('{"verdict": "book", "confidence": "high"}')
        dropped = aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=[model], prepare=fake_prepare,
        )
        assert dropped == []
        assert created_dests and not created_dests[0].exists()
        assert model.shown[0][2] == [_JPEG]
        # Nothing extra left inside the unpacked book directory.
        assert list((tmp_path / "OEBPS" / "images").iterdir()) == [
            tmp_path / "OEBPS" / "images" / "vector.svg"]

    def test_clean_book_folder_uses_vision_model_when_enabled(self, tmp_path):
        _make_book(tmp_path, {
            "OEBPS/fonts/serif.ttf": b"font",
            "OEBPS/images/cover.png": _PNG,
            "OEBPS/images/teaser_scene.jpg": _JPEG,
            "OEBPS/images/promo_store.jpg": _JPEG,
            "OEBPS/images/diagram.png": _PNG,
            "OEBPS/content.opf": "x",
        })
        model = _VisionModel({
            "teaser_scene.jpg":
                '{"verdict": "book", "confidence": "high", "why": "scene drawing"}',
            "promo_store.jpg":
                '{"verdict": "ad", "confidence": "high", "why": "store advert"}',
            "diagram.png":
                '{"verdict": "book", "confidence": "high", "why": "technical chart"}',
        })
        ib.clean_book_folder(str(tmp_path), book_name="Guide.epub",
                             lookers=[model], prepare=_as_is)
        assert not (tmp_path / "OEBPS/fonts/serif.ttf").exists()
        assert (tmp_path / "OEBPS/images/cover.png").exists()
        assert (tmp_path / "OEBPS/images/teaser_scene.jpg").exists()
        assert (tmp_path / "OEBPS/images/diagram.png").exists()
        assert not (tmp_path / "OEBPS/images/promo_store.jpg").exists()


class TestTheNextModel:
    _AD = '{"verdict": "ad", "confidence": "high", "why": "promo"}'

    def _dropped(self, tmp_path, images, *models):
        return [pathlib.Path(path).name for path in aibookimages.junk_images(
            str(tmp_path), images, ib.JUNK_IMAGE_SUBSTRINGS,
            lookers=list(models), prepare=_as_is)]

    def test_images_the_first_gave_no_verdict_on_go_to_the_next(self, tmp_path):
        images = _make_book(tmp_path, {"a.jpg": _JPEG, "b.jpg": _JPEG})
        first = _VisionModel({"a.jpg": self._AD, "b.jpg": "no idea"})
        second = _VisionModel(self._AD, name="second")
        assert sorted(self._dropped(tmp_path, images, first, second)) \
            == ["a.jpg", "b.jpg"]
        assert len(second.shown) == 1

    def test_a_server_that_is_gone_is_asked_once(self, tmp_path):
        images = _make_book(tmp_path, {"a.jpg": _JPEG, "b.jpg": _JPEG})
        gone = _VisionModel(llmrequest._UnavailableError("refused"))
        second = _VisionModel(
            {"a.jpg": self._AD, "b.jpg": self._AD}, name="second")
        assert sorted(self._dropped(tmp_path, images, gone, second)) \
            == ["a.jpg", "b.jpg"]
        assert len(gone.shown) == 1

    def test_an_image_no_model_judged_is_kept(self, tmp_path):
        images = _make_book(tmp_path, {"a.jpg": _JPEG, "b.jpg": _JPEG})
        assert self._dropped(tmp_path, images, _VisionModel("no idea"),
                             _VisionModel("nor I", name="second")) == []
