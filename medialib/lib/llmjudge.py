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
from typing import Generic, TypeVar, overload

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
    "Answer",
    "ask_json",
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


@dataclass(frozen=True)
class Answer(Generic[T]):
    """Outcome of a single :func:`ask_json` call, carrying both the parsed
    value and ladder metadata (which model answered, raw text, and whether
    the ladder stopped due to a transient ``not_now`` failure)."""

    value: T | None = None
    model: str = ""
    served_by: str = ""
    raw: str = ""
    not_now: bool = False


@overload
def ask_json(task: llmroster.Task, system: str, prompt: str,
             parser: None = None, *,
             purpose: str = "",
             models: Sequence[llmclient.Llm] | None = None,
             meter_file: str = "",
             search: str = "",
             images: Sequence[str] = (),
             instructed: bool = False,
             log: Callable[[str], None] = runlog.log,
             detail: Callable[[str], None] = runlog.detail,
             on_error: Callable[[str, llmclient.LlmError], None] | None = None,
             into: modelmeter.Usage | None = None,
             indent: str = "") -> Answer[None]: ...


@overload
def ask_json(task: llmroster.Task, system: str, prompt: str,
             parser: Callable[[dict], T | None], *,
             purpose: str = "",
             models: Sequence[llmclient.Llm] | None = None,
             meter_file: str = "",
             search: str = "",
             images: Sequence[str] = (),
             instructed: bool = False,
             log: Callable[[str], None] = runlog.log,
             detail: Callable[[str], None] = runlog.detail,
             on_error: Callable[[str, llmclient.LlmError], None] | None = None,
             into: modelmeter.Usage | None = None,
             indent: str = "") -> Answer[T]: ...


def ask_json(task: llmroster.Task, system: str, prompt: str,
             parser: Callable[[dict], T | None] | None = None, *,
             purpose: str = "",
             models: Sequence[llmclient.Llm] | None = None,
             meter_file: str = "",
             search: str = "",
             images: Sequence[str] = (),
             instructed: bool = False,
             log: Callable[[str], None] = runlog.log,
             detail: Callable[[str], None] = runlog.detail,
             on_error: Callable[[str, llmclient.LlmError], None] | None = None,
             into: modelmeter.Usage | None = None,
             indent: str = "") -> Answer[T]:
    """Ask a model ladder one structured JSON question and return an
    :class:`Answer` with the parsed value (when ``parser`` is given) and
    ladder metadata."""
    ladder = capable_models(task, models=models, search=search,
                            purpose=purpose or task.name, vision=bool(images))
    if not ladder:
        return Answer()
    sys_prompt = system
    if instructed:
        extra = instructions.section(task)
        if extra:
            sys_prompt = sys_prompt + "\n\n" + extra

    def _default_failed(name: str, error: llmclient.LlmError) -> None:
        detail("    %s (%s) failed: %s" % (purpose or task.name, name, error))

    failed = on_error or _default_failed
    with llmladder.metered(purpose or task.name, log, meter_file,
                           into=into, indent=indent) as usage:
        given = llmladder.ask(ladder, sys_prompt, prompt, usage,
                              purpose or task.name, failed,
                              search=search, images=images)
    if not given.text:
        return Answer(model=given.model, served_by=given.served_by,
                      raw="", not_now=given.not_now)
    parsed = parse_single(given.text, parser) if parser is not None else None
    return Answer(value=parsed, model=given.model, served_by=given.served_by,
                  raw=given.text, not_now=given.not_now)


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
    return ask_json(task, system, prompt, parser,
                    purpose=purpose, models=models, meter_file=meter_file,
                    search=search, images=images, instructed=instructed,
                    log=log, detail=detail).value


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


_DEFAULT_ITEM_BATCHING = llmbatch.Batching(
    "", item_tokens=120, answer_tokens=80, base_tokens=1500,
)
_DEFAULT_MAX_BATCH = 50


def _items_batch_size(task: llmroster.Task, llm: llmclient.Llm,
                      batch_size: int | None) -> int:
    """How many items one :func:`ask_items` request sends together, bounded by
    :mod:`llmbatch` and the model's context window when known."""
    if task.batching is not None:
        size = llmroster.batch_size(task, llm)
        return max(1, min(size, batch_size)) if batch_size else max(1, size)
    cap = batch_size if batch_size and batch_size >= 1 else _DEFAULT_MAX_BATCH
    context = getattr(llm, "context_tokens", None)
    if isinstance(context, int) and not isinstance(context, bool):
        fitted = llmbatch.fit(_DEFAULT_ITEM_BATCHING, context,
                              llmbatch.effort_of(llm))
        return max(1, min(cap, fitted))
    return cap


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
    batch_size: int | None = None,
    log: Callable[[str], None] = runlog.say,
    detail: Callable[[str], None] = runlog.detail,
) -> dict[int, ChoiceVerdict]:
    """Ask a model to judge a numbered list of ``items`` in
    :mod:`llmbatch`-sized batches and return validated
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

    per_request = _items_batch_size(task, ladder[0], batch_size)
    indexed = list(enumerate(items, 1))
    chunks = llmbatch.split(indexed, per_request)

    def failed(name: str, error: llmclient.LlmError) -> None:
        detail("    %s (%s) failed: %s" % (purpose or task.name, name, error))

    sys_prompt = instructions.section(task) + system
    verdicts: dict[int, ChoiceVerdict] = {}

    with llmladder.metered(purpose or task.name, log, meter_file) as usage:
        for chunk in chunks:
            lines = [render_item(idx, item) for idx, item in chunk]
            user_prompt = ((preamble + "\n" if preamble else "")
                           + "\n".join(lines) + "\n")
            given = llmladder.ask(
                ladder,
                sys_prompt,
                user_prompt,
                usage,
                purpose or task.name,
                failed,
                search=search,
            )
            if not given.text:
                if given.not_now:
                    break
                continue

            found = llmclient.longest_json(given.text)
            if isinstance(found, dict):
                for val in found.values():
                    if isinstance(val, list):
                        found = val
                        break
            if not isinstance(found, list):
                continue

            valid_ids = {idx for idx, _item in chunk}
            for entry in found:
                if not isinstance(entry, dict):
                    continue
                raw_id = entry.get("id")
                if (not isinstance(raw_id, int) or isinstance(raw_id, bool)
                        or raw_id not in valid_ids):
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
