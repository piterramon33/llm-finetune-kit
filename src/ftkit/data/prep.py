"""Data prep: validate -> clean -> dedupe -> group-aware split -> chat-template rendering.

Output (``data.processed_dir``): ``train.jsonl``, ``val.jsonl``, ``test.jsonl`` and
``stats.json``. Each row holds TRL's prompt/completion conversational format (the loss is
computed on the completion only), the full ``messages`` list, metadata used by evaluation,
and, when a tokenizer is given, ``text``: the conversation rendered with the model's chat
template, for inspection and token-length statistics.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from ftkit.config import Config
from ftkit.data.schema import Conversation, Message
from ftkit.data.sources import raw_records, write_jsonl

SPLITS = ("train", "val", "test")


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[dict[str, str]], **kwargs: Any) -> Any: ...


_SPACES_RE = re.compile(r"[ \t ]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Unicode NFKC, unify newlines, collapse runs of spaces and blank lines, trim."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()


def clean_conversation(conv: Conversation) -> Conversation:
    messages = [Message(role=m.role, content=normalize_text(m.content)) for m in conv.messages]
    return conv.model_copy(update={"messages": messages})


def dedupe_key(conv: Conversation) -> str:
    """Case- and whitespace-insensitive fingerprint of every turn."""
    canon = "\x1e".join(f"{m.role}:{' '.join(m.content.lower().split())}" for m in conv.messages)
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()


@dataclass
class PrepReport:
    raw: int = 0
    invalid: int = 0
    too_long: int = 0
    duplicates: int = 0
    kept: int = 0
    errors: list[str] = field(default_factory=list)
    split_sizes: dict[str, int] = field(default_factory=dict)
    intents: dict[str, dict[str, int]] = field(default_factory=dict)
    escalation_rate: dict[str, float] = field(default_factory=dict)
    token_stats: dict[str, float] = field(default_factory=dict)


def validate_records(rows: Iterable[dict[str, Any]], report: PrepReport) -> list[Conversation]:
    valid: list[Conversation] = []
    for row in rows:
        report.raw += 1
        try:
            valid.append(Conversation.model_validate(row))
        except ValidationError as exc:
            report.invalid += 1
            if len(report.errors) < 20:
                first = exc.errors()[0]
                report.errors.append(f"{row.get('id', '?')}: {first['loc']} {first['msg']}")
    return valid


def clean_and_dedupe(convs: Iterable[Conversation], max_chars: int, report: PrepReport) -> list[Conversation]:
    seen: set[str] = set()
    out: list[Conversation] = []
    for conv in convs:
        conv = clean_conversation(conv)
        if sum(len(m.content) for m in conv.messages) > max_chars:
            report.too_long += 1
            continue
        key = dedupe_key(conv)
        if key in seen:
            report.duplicates += 1
            continue
        seen.add(key)
        out.append(conv)
    report.kept = len(out)
    return out


def split_records(
    convs: list[Conversation], val: float, test: float, seed: int, group_by: str = "template_id"
) -> dict[str, list[Conversation]]:
    """Stratified by intent; all records sharing a group key go to the same split."""

    def key(c: Conversation) -> str:
        return c.group_key if group_by == "template_id" else c.id

    by_intent: dict[str, dict[str, list[Conversation]]] = defaultdict(lambda: defaultdict(list))
    for conv in convs:
        by_intent[conv.intent][key(conv)].append(conv)

    rng = random.Random(seed)
    result: dict[str, list[Conversation]] = {s: [] for s in SPLITS}
    for intent in sorted(by_intent):
        groups = sorted(by_intent[intent])
        rng.shuffle(groups)
        n = len(groups)
        n_test = round(n * test) if n >= 3 else 0
        n_val = round(n * val) if n >= 3 else 0
        if test > 0 and n >= 3:
            n_test = max(1, n_test)
        if val > 0 and n >= 3:
            n_val = max(1, n_val)
        while n_test + n_val >= n and (n_test or n_val):  # keep at least one training group
            if n_val >= n_test and n_val:
                n_val -= 1
            else:
                n_test -= 1
        assignment = (
            [("test", g) for g in groups[:n_test]]
            + [("val", g) for g in groups[n_test : n_test + n_val]]
            + [("train", g) for g in groups[n_test + n_val :]]
        )
        for split, group in assignment:
            result[split].extend(by_intent[intent][group])
    for split in SPLITS:
        rng.shuffle(result[split])
    return result


def render_text(messages: list[dict[str, str]], tokenizer: ChatTokenizer) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def to_row(conv: Conversation, tokenizer: ChatTokenizer | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": conv.id,
        "intent": conv.intent,
        "escalate": conv.escalate,
        "template_id": conv.template_id,
        "facts": conv.facts,
        "source": conv.source,
        "prompt": conv.prompt_messages(),
        "completion": conv.completion_messages(),
        "messages": [m.model_dump() for m in conv.messages],
    }
    if tokenizer is not None:
        row["text"] = render_text(row["messages"], tokenizer)
    return row


def _token_stats(rows: list[dict[str, Any]], tokenizer: Any) -> dict[str, float]:
    if tokenizer is None or not rows or not callable(tokenizer):
        return {}
    lengths = sorted(len(tokenizer(r["text"])["input_ids"]) for r in rows if "text" in r)
    if not lengths:
        return {}
    return {
        "mean": round(sum(lengths) / len(lengths), 1),
        "p95": float(lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))]),
        "max": float(lengths[-1]),
    }


def run_prep(cfg: Config, tokenizer: ChatTokenizer | None = None) -> PrepReport:
    report = PrepReport()
    convs = validate_records(raw_records(cfg), report)
    convs = clean_and_dedupe(convs, cfg.data.max_chars, report)
    splits = split_records(convs, cfg.data.split.val, cfg.data.split.test, cfg.seed, cfg.data.split.group_by)

    out_dir = Path(cfg.data.processed_dir)
    all_rows: list[dict[str, Any]] = []
    for split, items in splits.items():
        rows = [to_row(c, tokenizer if cfg.data.render_text else None) for c in items]
        write_jsonl(out_dir / f"{split}.jsonl", rows)
        all_rows.extend(rows)
        report.split_sizes[split] = len(rows)
        report.intents[split] = dict(sorted(Counter(c.intent for c in items).items()))
        report.escalation_rate[split] = (
            round(sum(c.escalate for c in items) / len(items), 3) if items else 0.0
        )
    report.token_stats = _token_stats(all_rows, tokenizer)

    (out_dir / "stats.json").write_text(json.dumps(report.__dict__, indent=2), encoding="utf-8")
    return report
