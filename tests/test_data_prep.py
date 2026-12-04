from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from ftkit.config import Config
from ftkit.data import synth
from ftkit.data.prep import (
    PrepReport,
    clean_and_dedupe,
    normalize_text,
    run_prep,
    split_records,
    to_row,
    validate_records,
)
from ftkit.data.schema import Conversation
from ftkit.data.sources import bitext_row_to_record, read_jsonl
from ftkit.prompts import parse_reply


def _conv(cid: str, user: str, assistant: str, intent: str = "x", tid: str | None = None) -> dict:
    return {
        "id": cid,
        "intent": intent,
        "template_id": tid,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def test_synthetic_generator_is_deterministic_and_valid() -> None:
    a = [c.model_dump() for c in synth.generate(5, seed=1)]
    b = [c.model_dump() for c in synth.generate(5, seed=1)]
    assert a == b
    assert len(a) == 5 * len(synth.INTENTS)
    assert {r["intent"] for r in a} == set(synth.INTENTS)


def test_synthetic_escalation_labels_match_marker() -> None:
    for conv in synth.generate(20, seed=3):
        parsed = parse_reply(conv.messages[-1].content)
        assert parsed.escalate == conv.escalate, conv.id
        assert parsed.well_formed, conv.id
        for fact in conv.facts:
            assert fact.lower() in conv.messages[-1].content.lower(), (conv.id, fact)


def test_schema_rejects_bad_turn_order() -> None:
    report = PrepReport()
    rows = [
        _conv("ok", "hi", "hello"),
        {"id": "bad1", "messages": [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]},
        {"id": "bad2", "messages": [{"role": "user", "content": "only user"}]},
        {
            "id": "bad3",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "   "}],
        },
        {
            "id": "bad4",
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "system", "content": "s"},
                {"role": "assistant", "content": "a"},
            ],
        },
    ]
    valid = validate_records(rows, report)
    assert [c.id for c in valid] == ["ok"]
    assert report.invalid == 4 and len(report.errors) == 4


def test_normalize_text() -> None:
    assert normalize_text("  Hello\u00a0\u00a0 world \r\n\r\n\r\n\nBye  ") == "Hello world\n\nBye"
    assert normalize_text("ﬁne") == "fine"  # NFKC ligature


def test_dedupe_is_case_and_whitespace_insensitive() -> None:
    report = PrepReport()
    convs = validate_records(
        [
            _conv("1", "Where is my order?", "Need your number."),
            _conv("2", "where is  my ORDER?", "need your number."),
            _conv("3", "Different question", "Different answer"),
        ],
        report,
    )
    kept = clean_and_dedupe(convs, max_chars=10_000, report=report)
    assert [c.id for c in kept] == ["1", "3"]
    assert report.duplicates == 1


def test_too_long_records_dropped() -> None:
    report = PrepReport()
    convs = validate_records([_conv("1", "x" * 500, "y")], report)
    assert clean_and_dedupe(convs, max_chars=100, report=report) == []
    assert report.too_long == 1


def test_group_split_has_no_template_leakage() -> None:
    convs = list(synth.generate(30, seed=0))
    splits = split_records(convs, val=0.1, test=0.15, seed=0, group_by="template_id")
    groups = {s: {c.template_id for c in items} for s, items in splits.items()}
    assert not groups["train"] & groups["test"]
    assert not groups["train"] & groups["val"]
    assert not groups["val"] & groups["test"]
    assert sum(len(v) for v in splits.values()) == len(convs)
    # every intent is represented in train and test
    for intent in synth.INTENTS:
        assert any(c.intent == intent for c in splits["train"])
        assert any(c.intent == intent for c in splits["test"])


def test_split_is_deterministic() -> None:
    convs = list(synth.generate(10, seed=0))
    a = split_records(convs, 0.1, 0.1, seed=5)
    b = split_records(convs, 0.1, 0.1, seed=5)
    assert {k: [c.id for c in v] for k, v in a.items()} == {k: [c.id for c in v] for k, v in b.items()}


class StubTokenizer:
    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False):
        return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in conversation)

    def __call__(self, text):
        return {"input_ids": text.split()}


def test_to_row_prompt_completion_and_template() -> None:
    conv = Conversation.model_validate(_conv("1", "hi", "hello"))
    row = to_row(conv, StubTokenizer())
    assert row["prompt"][-1] == {"role": "user", "content": "hi"}
    assert row["completion"] == [{"role": "assistant", "content": "hello"}]
    assert row["text"].endswith("<|assistant|>hello<|end|>")


def test_run_prep_end_to_end(small_cfg: Config) -> None:
    report = run_prep(small_cfg, StubTokenizer())
    out = Path(small_cfg.data.processed_dir)
    sizes = {s: len(list(read_jsonl(out / f"{s}.jsonl"))) for s in ("train", "val", "test")}
    assert sizes == report.split_sizes
    assert (
        sum(sizes.values())
        == report.kept
        == report.raw - report.duplicates - report.invalid - report.too_long
    )
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["token_stats"]["max"] > 0
    train_ids = {r["id"] for r in read_jsonl(out / "train.jsonl")}
    test_ids = {r["id"] for r in read_jsonl(out / "test.jsonl")}
    assert not train_ids & test_ids
    row = next(read_jsonl(out / "train.jsonl"))
    assert {"prompt", "completion", "messages", "text", "escalate", "facts"} <= row.keys()


def test_bitext_mapping_adds_escalation_marker() -> None:
    rec = bitext_row_to_record(
        {
            "instruction": "talk to a person",
            "intent": "human_agent",
            "category": "CONTACT",
            "response": "Sure.",
        },
        0,
        "Lumen Goods",
    )
    conv = Conversation.model_validate(rec)
    assert conv.escalate and parse_reply(conv.messages[-1].content).escalate
    plain = Conversation.model_validate(
        bitext_row_to_record(
            {"instruction": "track order", "intent": "track_order", "response": "Here is how."}, 1, "X"
        )
    )
    assert not plain.escalate


@pytest.mark.parametrize("n", [1, 3])
def test_tiny_intents_still_split(n: int) -> None:
    convs = [Conversation.model_validate(_conv(str(i), f"q{i}", f"a{i}", tid=f"t{i}")) for i in range(n)]
    splits = split_records(convs, 0.1, 0.2, seed=0)
    assert len(splits["train"]) >= 1
    assert Counter(c.id for v in splits.values() for c in v) == Counter(c.id for c in convs)
