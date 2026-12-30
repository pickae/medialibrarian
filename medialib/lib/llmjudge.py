"""Shared typed LLM judge harness built on :mod:`llmladder`, :mod:`llmbatch`,
and :mod:`llmroster`.

Many ``-A`` judgment modules repeat the same scaffolding:
- resolving optional models for a task (and filtering for web-search or vision
  capability);
- metering requests and walking down the model ladder;
- extracting JSON via :func:`llmclient.longest_json`;
- validating confidence thresholds, offered-ID/allowlist choices, and bounded
  reason strings;
- splitting items into batches and falling back to one-at-a-time requests when
  a batch fails or returns unparseable output.

This module centralizes that scaffolding while leaving each caller in full
control of its prompt, schema, and conservative acceptance policy.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from medialib.lib import (
    enums,
    instructions,
    llmbatch,
    llmclient,
    llmladder,
    llmroster,
    modelmeter,
    runlog,
)

__all__ = [
    "CONFIDENCES",
    "is_confident",
    "normalize_choice",
    "bounded_reason",
    "capable_models",
    "parse_single",
    "parse_batch",
    "ask_single",
    "ask_batch",
    "ChoiceVerdict",
    "ask_items",
]

T = TypeVar("T")
I = TypeVar("I")  # noqa: E741

CONFIDENCES = enums.CONFIDENCE_LEVELS
_CONFIDENCE_RANK = {level: idx for idx, level in enumerate(CONFIDENCES)}


def is_confident(value: object, minimum: str = "high") -> bool:
    """Whether ``value`` names a confidence level at least as high as ``minimum``.

    Higher-confidence levels have a lower index in :data:`CONFIDENCES`
    (``"high"`` < ``"medium"`` < ``"low"``).
    """
    text = str(value or "").strip().lower()
    if text not in _CONFIDENCE_RANK or minimum not in _CONFIDENCE_RANK:
        return False
    return _CONFIDENCE_RANK[text] <= _CONFIDENCE_RANK[minimum]


def normalize_choice(raw: object, allowed: Sequence[str], *,
                     abstain: str = "none") -> str:
    """Match ``raw`` case-insensitively against ``allowed``; return the
    canonical spelling from ``allowed``, or ``""`` for ``abstain`` / unknown."""
    if not isinstance(raw, str):
        return ""
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return ""
    low = enums.shell_lower(cleaned)
    if abstain and low == enums.shell_lower(abstain):
        return ""
    lookup = {enums.shell_lower(item): item for item in allowed}
    return lookup.get(low, "")


def bounded_reason(raw: object, limit: int = 200) -> str:
    """Single-line, length-bounded reason text from a model verdict."""
    if not isinstance(raw, str):
        return ""
    return " ".join(raw.split())[:limit]


def capable_models(task: llmroster.Task, *, models: Sequence[llmclient.Llm] | None = None,
                   search: str = "", purpose: str = "",
                   vision: bool = False) -> list[llmclient.Llm]:
    """Resolve ``models`` (or :func:`llmroster.optional` for ``task``) and
    filter by required runtime capability (``search=ONLY`` or ``vision``)."""
    if models is not None:
        resolved: list[llmclient.Llm] = list(models)
    else:
        optional_models, _reason = llmroster.optional(task)
        resolved = list(optional_models)
    if search == llmladder.ONLY:
        resolved = [m for m in resolved if m.searching(purpose or task.name) is not None]
    if vision:
        resolved = [m for m in resolved if m.sees_images()]
    return resolved


def parse_single(text: str, parser: Callable[[dict], T | None]) -> T | None:
    """Extract the longest JSON object from ``text`` and pass it to ``parser``."""
    data = llmclient.longest_json(text)
    if not isinstance(data, dict):
        return None
    return parser(data)


def parse_batch(text: str, key: str, expected: set[int],
                item_parser: Callable[[dict], T | None], *,
                index_key: str = "n") -> dict[int, T] | None:
    """Parse a numbered batch response ``{key: [{index_key: n, ...}, ...]}``.

    Returns ``None`` when the response is not a valid JSON object with a list
    under ``key`` (signalling that the caller should fall back to single-item
    requests). Unknown indices and duplicate indices are dropped conservatively.
    """
    data = llmclient.longest_json(text)
    if not isinstance(data, dict):
        return None
    entries = data.get(key)
    if not isinstance(entries, list):
        return None
    results: dict[int, T] = {}
    seen: set[int] = set()
    duplicates: set[int] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_n = entry.get(index_key)
        if not isinstance(raw_n, int) or isinstance(raw_n, bool):
            continue
        if raw_n not in expected:
            continue
        if raw_n in seen:
            duplicates.add(raw_n)
            results.pop(raw_n, None)
            continue
        seen.add(raw_n)
        parsed = item_parser(entry)
        if parsed is not None:
            results[raw_n] = parsed
    for dup in duplicates:
        results.pop(dup, None)
    return results


def ask_single(task: llmroster.Task, system: str, prompt: str,
               parser: Callable[[dict], T | None], *,
               purpose: str = "",
               models: Sequence[llmclient.Llm] | None = None,
               meter_file: str = "",
               search: str = "",
               images: Sequence[str] = (),
               instructed: bool = False,
               log: Callable[[str], None] = runlog.log,
               detail: Callable[[str], None] = runlog.detail) -> T | None:
    """Ask a model ladder one structured JSON question and parse its verdict."""
    ladder = capable_models(task, models=models, search=search,
                            purpose=purpose or task.name, vision=bool(images))
    if not ladder:
        return None
    sys_prompt = system
    if instructed:
        extra = instructions.section(task)
        if extra:
            sys_prompt = sys_prompt + "\n\n" + extra

    def failed(name: str, error: llmclient.LlmError) -> None:
        detail("    %s (%s) failed: %s" % (purpose or task.name, name, error))

    with llmladder.metered(purpose or task.name, log, meter_file) as usage:
        answer = llmladder.ask(ladder, sys_prompt, prompt, usage,
                               purpose or task.name, failed,
                               search=search, images=images)
        if not answer:
            return None
        return parse_single(answer.text, parser)


def ask_batch(task: llmroster.Task, items: Sequence[I],
              batch_system: str,
              batch_prompt_fn: Callable[[Sequence[I]], str],
              batch_key: str,
              item_parser: Callable[[dict], T | None],
              single_fn: Callable[[I, Sequence[llmclient.Llm], modelmeter.Usage], T | None], *,
              purpose: str = "",
              models: Sequence[llmclient.Llm] | None = None,
              meter_file: str = "",
              search: str = "",
              index_key: str = "n",
              log: Callable[[str], None] = runlog.log,
              detail: Callable[[str], None] = runlog.detail) -> list[T | None]:
    """Ask a model ladder about ``items`` in task-sized batches, falling back
    to ``single_fn`` for any batch that fails or returns unparseable JSON."""
    if not items:
        return []
    ladder = capable_models(task, models=models, search=search,
                            purpose=purpose or task.name)
    if not ladder:
        return [None] * len(items)

    size = llmroster.batch_size(task, ladder[0]) if task.batching else len(items)
    chunks = llmbatch.split(items, max(1, size))
    out: list[T | None] = []

    def failed(name: str, error: llmclient.LlmError) -> None:
        detail("    %s (%s) failed: %s" % (purpose or task.name, name, error))

    with llmladder.metered(purpose or task.name, log, meter_file) as usage:
        for chunk in chunks:
            if len(chunk) == 1:
                out.append(single_fn(chunk[0], ladder, usage))
                continue
            answer = llmladder.ask(ladder, batch_system, batch_prompt_fn(chunk),
                                   usage, purpose or task.name, failed,
                                   search=search)
            parsed = (parse_batch(answer.text, batch_key,
                                  set(range(1, len(chunk) + 1)),
                                  item_parser, index_key=index_key)
                      if answer else None)
            if parsed is None:
                if answer.not_now:
                    out.extend([None] * len(chunk))
                    continue
                for item in chunk:
                    out.append(single_fn(item, ladder, usage))
                continue
            for idx in range(1, len(chunk) + 1):
                out.append(parsed.get(idx))
    return out


@dataclass(frozen=True)
class ChoiceVerdict:
    """One validated ``{"id", "choice", "confidence", "reason"}`` verdict."""

    choice: str
    confidence: str
    reason: str = ""


def ask_items(
    task: llmroster.Task,
    system: str,
    items: Sequence[I],
    *,
    render_item: Callable[[int, I], str],
    choices: Sequence[str] = (),
    purpose: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
    preamble: str = "",
    search: str = "",
    log: Callable[[str], None] = runlog.say,
    detail: Callable[[str], None] = runlog.detail,
) -> dict[int, ChoiceVerdict]:
    """Ask a model to judge a numbered list of ``items`` and return validated
    ``{1-based id: ChoiceVerdict}`` answers.

    Expects the model to return a JSON array of objects containing ``id``,
    ``choice``, ``confidence``, and optional ``reason``. When ``choices`` is
    non-empty, each ``choice`` is normalized against ``choices``; when empty,
    any non-empty string choice is accepted.
    """
    if not items:
        return {}
    ladder = capable_models(task, models=models, search=search,
                            purpose=purpose or task.name)
    if not ladder:
        return {}

    lines = [render_item(idx, item) for idx, item in enumerate(items, 1)]
    user_prompt = (preamble + "\n" if preamble else "") + "\n".join(lines) + "\n"

    def failed(name: str, error: llmclient.LlmError) -> None:
        detail("    %s (%s) failed: %s" % (purpose or task.name, name, error))

    with llmladder.metered(purpose or task.name, log, meter_file) as usage:
        given = llmladder.ask(
            ladder,
            instructions.section(task) + system,
            user_prompt,
            usage,
            purpose or task.name,
            failed,
            search=search,
        )
    if not given.text:
        return {}

    found = llmclient.longest_json(given.text)
    if isinstance(found, dict):
        for val in found.values():
            if isinstance(val, list):
                found = val
                break
    if not isinstance(found, list):
        return {}

    valid_ids = set(range(1, len(items) + 1))
    verdicts: dict[int, ChoiceVerdict] = {}
    for entry in found:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        if not isinstance(raw_id, int) or isinstance(raw_id, bool) or raw_id not in valid_ids:
            continue
        raw_choice = entry.get("choice")
        if choices:
            choice = normalize_choice(raw_choice, choices)
        elif isinstance(raw_choice, str):
            choice = " ".join(raw_choice.strip().split())
        else:
            choice = ""
        if not choice:
            continue
        raw_conf = str(entry.get("confidence") or "").strip().lower()
        if raw_conf not in _CONFIDENCE_RANK:
            continue
        verdicts[raw_id] = ChoiceVerdict(
            choice=choice,
            confidence=raw_conf,
            reason=bounded_reason(entry.get("reason")),
        )
    return verdicts
