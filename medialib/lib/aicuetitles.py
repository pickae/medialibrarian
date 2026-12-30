"""Optional -A LLM title cleaner for messy .cue sheet track titles.

Used by :mod:`medialib.cli.cue_to_chapters` when a cue sheet carries ALL-CAPS,
truncated, or release-tagged track titles and the user opted into AI via ``-A``.
Because this task rewrites free-text titles rather than picking from a discrete
choice enum, it calls :mod:`llmladder` directly (like :mod:`aititles`) instead
of :mod:`llmjudge`.
"""

from __future__ import annotations

from collections.abc import Sequence

from medialib.lib import llmclient, llmladder, llmroster, runlog, settings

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

    if models is None:
        resolved, _why = llmroster.optional(llmroster.CUE_TITLES)
        ladder: list[llmclient.Llm] = list(resolved)
    else:
        ladder = list(models)
    if not ladder:
        return result

    preamble = (
        'Album / release: "%s"\nTidy these cue sheet titles:' % album
        if album else "Tidy these cue sheet titles:"
    )
    lines = ['%d. "%s"' % (idx, title) for idx, title in enumerate(titles, 1)]
    user_prompt = preamble + "\n" + "\n".join(lines) + "\n"

    def failed(name: str, error: llmclient.LlmError) -> None:
        runlog.detail("    %s (%s) failed: %s" % (PURPOSE, name, error))

    with llmladder.metered(PURPOSE, runlog.say, meter_file) as usage:
        given = llmladder.ask(ladder, SYSTEM, user_prompt, usage, PURPOSE, failed)
    if not given.text:
        return result

    found = llmclient.longest_json(given.text)
    if isinstance(found, dict):
        for val in found.values():
            if isinstance(val, list):
                found = val
                break
    if not isinstance(found, list):
        return result

    for entry in found:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        if (not isinstance(raw_id, int) or isinstance(raw_id, bool)
                or not (1 <= raw_id <= len(result))):
            continue
        conf = str(entry.get("confidence") or "").strip().lower()
        if conf != "high":
            continue
        raw_title = entry.get("choice")
        if not isinstance(raw_title, str):
            continue
        cleaned = " ".join(raw_title.strip().split())
        if cleaned:
            result[raw_id - 1] = cleaned
    return result
