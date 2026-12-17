"""Shared vision-LLM advertisement detection building blocks for e-books
(:mod:`medialib.lib.aibookimages`), comics (:mod:`medialib.lib.aicomicads`),
and scanned documents (:mod:`medialib.lib.aidocumentads`).

Both formats look for the same kinds of promotional junk — publisher series
overviews with small cover thumbnails, cross-promotion banners, and unofficial
online distributor/scanlator pages with a different color scheme or visual
style, all of which cluster towards the end of a book or chapter — and share
the same strict JSON verdict schema and image preparation. Each caller supplies
only its own book/comic context and where the image appears in the book.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from medialib.lib import imagecodecs, imagemagick, llmclient

__all__ = [
    "LOOK_GEOMETRY",
    "VERDICTS",
    "CONFIDENCES",
    "VERDICT_SHAPE",
    "COMMON_AD_CRITERIA",
    "COMMON_POSITION_GUIDANCE",
    "Verdict",
    "system_prompt",
    "parse_verdict",
    "should_drop",
    "is_direct_picture",
    "prepare_for_looking",
]

# Sharp enough to read small cover thumbnails, promotional text, URLs and
# release-group banners while keeping vision token usage modest.
LOOK_GEOMETRY = "1024x1024"

VERDICTS = ("book", "ad", "unsure")
CONFIDENCES = ("high", "medium", "low")

VERDICT_SHAPE = (
    '{"verdict": "book" | "ad" | "unsure", '
    '"confidence": "high" | "medium" | "low", '
    '"why": "<one short sentence>"}'
)

COMMON_AD_CRITERIA = (
    "Series overview, checklist, or backlist graphics/pages showing an "
    "overview of an ongoing series of books or comics or other volumes/issues, "
    "especially grids or lists displaying small thumbnails of their covers "
    '(for example "Also by...", "Also in this series", "Already published", '
    '"Collect them all", "Read the next book", "Coming soon", "Sneak peek", '
    '"Preview", or publisher series catalogues).',
    "Promotional or advertising material for other titles, merchandise, "
    "subscriptions, newsletter signup cards, store / social-media / website / "
    "app call-to-action banners, QR codes selling other books, coupons, "
    "previews/teasers of unrelated series, or third-party commercial "
    "advertisements.",
    "Unofficial pages or graphics added by whoever scanned, ripped, or "
    "distributed the file online rather than by the publisher (uploader / "
    "scanlator credit pages, release-group banners, site/tracker/forum plugs, "
    "donation requests). These are ALWAYS to be removed; they often appear at "
    "the end (or occasionally the very start) of the file and can often be "
    "recognized because they have a completely different color scheme, "
    "layout, typography, or visual/art style than the whole rest of the book.",
)

COMMON_POSITION_GUIDANCE = (
    "Position and visual-style guidance:\n"
    "- Advertisements (both publisher series overviews/promos and unofficial "
    "online distributor material) are especially common towards the end of a "
    "book, and towards the end of individual chapters or issues inside a "
    "collected edition. Look extra closely when an image or page is towards "
    "the end of the book or a chapter, and compare its color scheme and "
    "visual/art style against the rest of the book."
)


@dataclass(frozen=True)
class Verdict:
    """One parsed model judgement of a book image or comic page."""

    verdict: str
    confidence: str
    why: str = ""

    @property
    def is_high_confidence_ad(self) -> bool:
        """True only for an explicit, high-confidence ``"ad"`` verdict."""
        return self.verdict == "ad" and self.confidence == "high"

    def is_confident_ad(self, *, allow_medium: bool = False) -> bool:
        """Whether this verdict is a confident ``"ad"`` judgement."""
        if self.verdict != "ad":
            return False
        if allow_medium:
            return self.confidence in ("high", "medium")
        return self.confidence == "high"


def system_prompt(
    *,
    role: str,
    keep_items: Sequence[str],
    extra_ad_items: Sequence[str] = (),
    extra_safety: str = "",
    batch_note: bool = False,
) -> str:
    """Build a vision-model system prompt combining shared ad-detection rules
    with format-specific ``role``, ``keep_items``, and ``extra_safety``."""
    keep_lines = "\n".join("- " + item for item in keep_items)
    ad_lines = "\n".join(
        "- " + item for item in (*COMMON_AD_CRITERIA, *extra_ad_items)
    )
    safety_text = (
        "Safety rule: when in doubt, or when the picture could plausibly "
        'belong to this book\'s own content, answer "book" or "unsure".'
    )
    if extra_safety:
        safety_text = safety_text + " " + extra_safety.strip()
    answer_text = (
        "Answer with JSON only, in this exact form:\n" + VERDICT_SHAPE
    )
    if batch_note:
        answer_text += (
            "\nFor several images, answer with a JSON array of one such "
            "verdict object per image, in order."
        )
    return "\n\n".join((
        role.strip(),
        'Classify as "book" (KEEP):\n' + keep_lines,
        'Classify as "ad" (REMOVE / JUNK) when the picture is promotional or '
        "advertising material not part of this book's own content:\n" + ad_lines,
        COMMON_POSITION_GUIDANCE,
        safety_text,
        answer_text,
    ))


def _verdict_of(found) -> Verdict | None:
    """``found``, one decoded JSON value, as a :class:`Verdict`; None unless
    it is an object with an allowed verdict and confidence."""
    if not isinstance(found, dict):
        return None
    raw_verdict = found.get("verdict")
    raw_confidence = found.get("confidence")
    if not isinstance(raw_verdict, str) or not isinstance(raw_confidence, str):
        return None
    verdict = raw_verdict.strip().lower()
    confidence = raw_confidence.strip().lower()
    if verdict not in VERDICTS or confidence not in CONFIDENCES:
        return None
    why = " ".join(str(found.get("why") or "").split())
    return Verdict(verdict=verdict, confidence=confidence, why=why)


def parse_verdict(answer: str) -> Verdict | None:
    """Strict JSON parse of the model's answer. Returns None on anything
    malformed, missing required fields, or outside the allowed values."""
    return _verdict_of(llmclient.longest_json(answer or ""))


def should_drop(verdict: Verdict | None, *, allow_medium: bool = False) -> bool:
    """Whether ``verdict`` authorises deleting the image or page."""
    return verdict is not None and verdict.is_confident_ad(
        allow_medium=allow_medium
    )


def is_direct_picture(path: str) -> bool:
    """Whether ``path`` is a non-empty JPEG, PNG, GIF or WebP file accepted
    directly by :mod:`medialib.lib.llmclient`."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(12)
    except OSError:
        return False
    return (
        head.startswith(b"\xff\xd8\xff")
        or head.startswith(b"\x89PNG")
        or head[:4] == b"GIF8"
        or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
    )


def prepare_for_looking(
    path: str,
    dest: str,
    *,
    geometry: str = LOOK_GEOMETRY,
    fallback_to_source: bool = True,
    runner: Callable[..., object] = subprocess.run,
) -> str:
    """Render ``path`` as a JPEG no larger than ``geometry`` at ``dest``.

    Returns ``dest`` on success; on failure returns ``path`` when
    ``fallback_to_source`` is True, or ``""`` otherwise.
    """
    try:
        runner(
            imagemagick.convert_argv([
                "-quiet",
                imagecodecs.coder_prefixed(path) + "[0]",
                "-resize",
                geometry + ">",
                "-quality",
                "85",
                dest,
            ]),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return path if fallback_to_source else ""
    if is_direct_picture(dest):
        return dest
    return path if fallback_to_source else ""
