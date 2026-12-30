"""Optional -A LLM judge for classifying unknown file types in content-census.

When :mod:`medialib.cli.content_census` encounters extensions outside the
curated extension tables, this judge can classify them into standard census
buckets (``video``, ``audio``, ``image``, ``ebook``, ``comic``, ``document``,
``archive``, ``subtitle``, ``metadata``, ``other``) using sample filenames.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from medialib.lib import llmclient, llmjudge, llmroster, settings

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "BUCKETS",
    "enabled",
    "classify_extensions",
]

SWITCH_VARIABLE = "censusClassifyLlm"
PURPOSE = "census-classify"
BUCKETS = (
    "video", "audio", "image", "ebook", "comic", "document",
    "archive", "subtitle", "metadata", "other",
)

SYSTEM = (
    "You classify unknown file extensions encountered in a personal media "
    "library census into one of these buckets:\n"
    + ", ".join(BUCKETS) + ".\n"
    "Reply ONLY with a JSON array of objects:\n"
    '[{"id": 1, "choice": "<bucket>", '
    '"confidence": "high|medium|low", "reason": "short reason"}]\n'
)


def enabled() -> bool:
    return settings.switched_on(SWITCH_VARIABLE)


def classify_extensions(
    samples_by_ext: Mapping[str, Sequence[str]],
    *,
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
) -> dict[str, str]:
    """Return ``{ext: bucket}`` for extensions confidently classified."""
    if not samples_by_ext or not enabled():
        return {}

    ordered = sorted(samples_by_ext.items())
    by_id = {idx: ext for idx, (ext, _samples) in enumerate(ordered, 1)}

    def render(idx: int, pair: tuple[str, Sequence[str]]) -> str:
        ext, samples = pair
        shown = ", ".join(str(s) for s in list(samples)[:5]) or "(no sample names)"
        return "%d. .%s — samples: %s" % (idx, ext, shown)

    verdicts = llmjudge.ask_items(
        llmroster.CENSUS_CLASSIFY,
        SYSTEM,
        ordered,
        render_item=render,
        choices=BUCKETS,
        purpose=PURPOSE,
        models=models,
        meter_file=meter_file,
        preamble="Classify these unknown file extensions:",
    )

    out: dict[str, str] = {}
    for idx, verdict in verdicts.items():
        if not llmjudge.is_confident(verdict.confidence):
            continue
        ext = by_id.get(idx)
        if ext is not None and verdict.choice in BUCKETS:
            out[ext] = verdict.choice
    return out
