"""Optional -A LLM judge for confirming borderline paper/Zotero duplicates.

When two papers share a similar title or author list but differ in year,
venue, or preprint/published status, deterministic matching cannot safely
merge them. Under ``-A``, this judge decides whether a candidate pair is the
same work (``"duplicate"``) or distinct works/editions (``"distinct"``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from medialib.lib import llmclient, llmjudge, llmroster, settings

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "CHOICES",
    "PaperPair",
    "enabled",
    "judge_pairs",
]

SWITCH_VARIABLE = "paperDedupLlm"
PURPOSE = "paper-dedup"
CHOICES = ("duplicate", "distinct")

SYSTEM = (
    "You compare pairs of academic paper records to decide whether they "
    "represent the same work (including preprint vs. published journal/"
    "conference version) or genuinely distinct works/parts.\n"
    "Reply ONLY with a JSON array of objects:\n"
    '[{"id": 1, "choice": "duplicate|distinct", '
    '"confidence": "high|medium|low", "reason": "short reason"}]\n'
)


@dataclass(frozen=True)
class PaperPair:
    """Two paper records to compare."""

    key: str
    left_title: str
    right_title: str
    left_authors: str = ""
    right_authors: str = ""
    left_year: str = ""
    right_year: str = ""
    left_id: str = ""
    right_id: str = ""


def enabled() -> bool:
    return settings.switched_on(SWITCH_VARIABLE)


def judge_pairs(
    pairs: Sequence[PaperPair],
    *,
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
) -> dict[str, str]:
    """Return ``{pair.key: "duplicate" | "distinct"}`` for confident verdicts."""
    if not pairs or not enabled():
        return {}

    by_id = {idx: p for idx, p in enumerate(pairs, 1)}

    def render(idx: int, p: PaperPair) -> str:
        return (
            '%d.\n'
            '  A: "%s" | authors: %s | year: %s | id: %s\n'
            '  B: "%s" | authors: %s | year: %s | id: %s'
            % (
                idx,
                p.left_title, p.left_authors or "?", p.left_year or "?", p.left_id or "-",
                p.right_title, p.right_authors or "?", p.right_year or "?", p.right_id or "-",
            )
        )

    verdicts = llmjudge.ask_items(
        llmroster.PAPER_DEDUP,
        SYSTEM,
        pairs,
        render_item=render,
        choices=CHOICES,
        purpose=PURPOSE,
        models=models,
        meter_file=meter_file,
        preamble="Decide whether each pair is the same work or distinct:",
    )

    out: dict[str, str] = {}
    for idx, verdict in verdicts.items():
        if not llmjudge.is_confident(verdict.confidence):
            continue
        pair = by_id.get(idx)
        if pair is not None and verdict.choice in CHOICES:
            out[pair.key] = verdict.choice
    return out
