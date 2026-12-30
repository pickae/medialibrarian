"""Optional -A LLM judge for ambiguous filename/folder renames.

When deterministic name cleaning (:mod:`medialib.lib.cleannamesindividually`)
strips more than half of a name, leaves a very short stem, or creates a
borderline change, this module can ask a language model (via
:mod:`medialib.lib.llmjudge` and :data:`llmroster.CLEAN_NAMES`) whether to
keep the proposed clean name or preserve the original.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

from medialib.lib import llmclient, llmjudge, llmroster, settings

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "CHOICES",
    "RenameProposal",
    "enabled",
    "is_ambiguous",
    "review",
]

SWITCH_VARIABLE = "cleanNamesLlm"
PURPOSE = "clean-names"
CHOICES = ("accept", "keep_original")

SYSTEM = (
    "You review proposed file and folder renames made by an automated "
    "cleaner that removes release tags, site names, and messy separators.\n"
    "For each item, decide:\n"
    '- "accept" if the proposed clean name keeps the real title/meaning\n'
    '- "keep_original" if cleaning accidentally stripped important title '
    "words, dates, part numbers, or made the name ambiguous.\n"
    "Reply ONLY with a JSON array of objects, one per item:\n"
    '[{"id": 1, "choice": "accept|keep_original", '
    '"confidence": "high|medium|low", "reason": "short reason"}]\n'
)


@dataclass(frozen=True)
class RenameProposal:
    """One proposed deterministic rename to consider for review."""

    original: str
    proposed: str
    item_type: str = "file"


def enabled() -> bool:
    return settings.switched_on(SWITCH_VARIABLE)


def is_ambiguous(original: str, proposed: str) -> bool:
    """True when deterministic cleaning changed ``original`` drastically
    enough to merit an optional LLM sanity check."""
    if not original or not proposed or original == proposed:
        return False
    orig_stem = os.path.splitext(original)[0].strip()
    prop_stem = os.path.splitext(proposed)[0].strip()
    if not prop_stem:
        return True
    if len(prop_stem) <= 3 and len(orig_stem) >= 8:
        return True
    return len(orig_stem) >= 12 and len(prop_stem) < len(orig_stem) * 0.35


def review(
    proposals: Sequence[RenameProposal],
    *,
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
) -> dict[str, str]:
    """Ask :data:`llmroster.CLEAN_NAMES` to review ambiguous rename proposals.

    Returns a mapping ``{original: chosen_name}`` for items where the model
    confidently chose ``"keep_original"`` (mapping ``original -> original``)
    or ``"accept"`` (mapping ``original -> proposed``). Unanswered or low-
    confidence items are omitted so the caller keeps its default behavior.
    """
    if not proposals or not enabled():
        return {}
    ambiguous = [p for p in proposals if is_ambiguous(p.original, p.proposed)]
    if not ambiguous:
        return {}

    by_id = {idx: p for idx, p in enumerate(ambiguous, 1)}

    def render_item(idx: int, p: RenameProposal) -> str:
        return '%d. [%s] "%s" -> "%s"' % (idx, p.item_type, p.original, p.proposed)

    verdicts = llmjudge.ask_items(
        llmroster.CLEAN_NAMES,
        SYSTEM,
        ambiguous,
        render_item=render_item,
        choices=CHOICES,
        purpose=PURPOSE,
        models=models,
        meter_file=meter_file,
        preamble="Review these proposed renames:",
    )

    decisions: dict[str, str] = {}
    for item_id, verdict in verdicts.items():
        if not llmjudge.is_confident(verdict.confidence):
            continue
        proposal = by_id.get(item_id)
        if proposal is None:
            continue
        decisions[proposal.original] = (
            proposal.original if verdict.choice == "keep_original"
            else proposal.proposed
        )
    return decisions
