"""Optional -A LLM judge for cleaning messy .cue sheet track titles.

Used by :mod:`medialib.cli.cue_to_chapters` when a cue sheet carries ALL-CAPS,
truncated, or release-tagged track titles and the user opted into AI via ``-A``.
"""

from __future__ import annotations

from collections.abc import Sequence

from medialib.lib import llmclient, llmjudge, llmroster, settings

__all__ = ["SWITCH_VARIABLE", "PURPOSE", "enabled", "tidy_titles"]

SWITCH_VARIABLE = "cueTitlesLlm"
PURPOSE = "cue-titles"

SYSTEM = (
    "You tidy track/chapter titles read from a .cue sheet.\n"
    "Fix ALL-CAPS, underscore separators, stray track-number prefixes, and "
    "obvious ripper junk, while preserving the real title words and language.\n"
    "Never invent titles that are not supported by the input.\n"
    "Reply ONLY with a JSON array of objects, one per track:\n"
    '[{"id": 1, "choice": "Cleaned Title", '
    '"confidence": "high|medium|low", "reason": "short reason"}]\n'
)


def enabled() -> bool:
    return settings.switched_on(SWITCH_VARIABLE)


def _needs_cleanup(titles: Sequence[str]) -> bool:
    for t in titles:
        s = t.strip()
        if not s:
            continue
        if "_" in s or (len(s) >= 6 and s.isupper()):
            return True
    return False


def tidy_titles(
    titles: Sequence[str],
    *,
    album: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
) -> list[str]:
    """Return a list of cleaned titles the same length as ``titles``.

    When the switch is off, no model is available, or titles already look
    clean, returns ``list(titles)`` unchanged.
    """
    result = list(titles)
    if not titles or not enabled() or not _needs_cleanup(titles):
        return result

    preamble = (
        'Album / release: "%s"\nTidy these cue sheet titles:' % album
        if album else "Tidy these cue sheet titles:"
    )

    verdicts = llmjudge.ask_items(
        llmroster.CUE_TITLES,
        SYSTEM,
        titles,
        render_item=lambda idx, title: '%d. "%s"' % (idx, title),
        choices=(),
        purpose=PURPOSE,
        models=models,
        meter_file=meter_file,
        preamble=preamble,
    )

    for idx, verdict in verdicts.items():
        if not llmjudge.is_confident(verdict.confidence):
            continue
        cleaned = verdict.choice.strip()
        if cleaned and 1 <= idx <= len(result):
            result[idx - 1] = cleaned
    return result
