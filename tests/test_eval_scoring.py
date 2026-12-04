from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftkit.config import Config
from ftkit.data.prep import run_prep
from ftkit.data.sources import read_jsonl
from ftkit.eval import runner
from ftkit.eval.judge import (
    JUDGE_SCHEMA,
    Judgment,
    aggregate,
    build_judge_prompt,
    judge_one,
    parse_judgment,
)
from ftkit.eval.metrics import EvalExample, compute_metrics, fact_recall, rouge_l_f1, token_f1
from ftkit.eval.runner import run_eval, score
from ftkit.llm.fake import FakeProvider

from .conftest import StubGenerator


def test_rouge_and_token_f1() -> None:
    assert rouge_l_f1("the cat sat", "the cat sat") == pytest.approx(1.0)
    assert rouge_l_f1("", "the cat") == 0.0
    assert rouge_l_f1("cat the", "the cat") == pytest.approx(0.5)
    assert token_f1("a b c", "a b d") == pytest.approx(2 / 3)
    assert token_f1("a a", "a") == pytest.approx(2 / 3)


def test_fact_recall() -> None:
    assert fact_recall("Tracking 1Z999, arrives Friday", ["1Z999", "friday"]) == 1.0
    assert fact_recall("arrives Friday", ["1Z999", "Friday"]) == 0.5
    assert fact_recall("anything", []) is None


def test_compute_metrics_escalation_confusion() -> None:
    examples = [
        EvalExample("Connecting you.\n[ESCALATE: human]", "x\n[ESCALATE: human]", True),  # TP
        EvalExample("Sure, here you go.", "x\n[ESCALATE: fraud]", True),  # FN
        EvalExample("Let me get someone.\n[ESCALATE: unsure]", "Shipping is 3-5 days", False),  # FP
        EvalExample(
            "Shipping takes 3-5 business days.",
            "Shipping takes 3-5 business days.",
            False,
            facts=["3-5 business days"],
        ),  # TN
    ]
    m = compute_metrics(examples)
    assert m["n"] == 4
    assert m["escalation_accuracy"] == 0.5
    assert m["escalation_precision"] == 0.5
    assert m["escalation_recall"] == 0.5
    assert m["escalation_f1"] == 0.5
    assert m["fact_recall"] == 1.0 and m["fact_examples"] == 1
    assert m["format_ok"] == 1.0


def test_compute_metrics_empty() -> None:
    assert compute_metrics([]) == {"n": 0}


def test_parse_judgment_validates() -> None:
    ok = parse_judgment(
        'Sure: {"helpfulness": 4, "policy_compliance": 5, "escalation": 3, "rationale": "fine"}'
    )
    assert ok == {"helpfulness": 4, "policy_compliance": 5, "escalation": 3, "rationale": "fine"}
    with pytest.raises(ValueError):
        parse_judgment("no json here")
    with pytest.raises(ValueError):
        parse_judgment('{"helpfulness": 9, "policy_compliance": 5, "escalation": 3}')
    with pytest.raises(ValueError):
        parse_judgment('{"helpfulness": true, "policy_compliance": 5, "escalation": 3}')


def test_judge_prompt_contains_all_parts() -> None:
    prompt = build_judge_prompt(
        [{"role": "system", "content": "POLICY"}, {"role": "user", "content": "Q?"}], "REF", "CAND", True
    )
    for part in ("POLICY", "USER: Q?", "REF", "CAND", 'escalates="true"'):
        assert part in prompt


def test_judge_with_fake_provider_default_and_scripted() -> None:
    fake = FakeProvider()
    j = judge_one(fake, [{"role": "user", "content": "hi"}], "ref", "cand", False)
    assert j.error is None and j.scores["helpfulness"] == 3  # schema midpoint placeholder
    assert fake.calls[0]["json_schema"] == JUDGE_SCHEMA

    scripted = FakeProvider(
        responses=[
            '{"helpfulness": 5, "policy_compliance": 4, "escalation": 5, "rationale": "good"}',
            "not json",
        ]
    )
    good = judge_one(scripted, [{"role": "user", "content": "hi"}], "ref", "cand", False)
    bad = judge_one(scripted, [{"role": "user", "content": "hi"}], "ref", "cand", False)
    assert good.scores["helpfulness"] == 5
    assert bad.scores is None and "ValueError" in bad.error

    agg = aggregate([good, bad, Judgment(scores=None, error="x")])
    assert agg == {
        "judged": 1,
        "judge_errors": 2,
        "judge_helpfulness": 5.0,
        "judge_policy_compliance": 4.0,
        "judge_escalation": 5.0,
    }


def test_score_computes_delta() -> None:
    rows = [
        {
            "prompt": [{"role": "user", "content": "q"}],
            "completion": [{"role": "assistant", "content": "a b"}],
            "escalate": False,
            "facts": [],
            "intent": "x",
        }
    ]
    metrics, judgments = score(rows, {"base": ["zzz"], "finetuned": ["a b"]}, FakeProvider(), 5)
    assert metrics["delta_finetuned_minus_base"]["rouge_l"] == pytest.approx(1.0)
    assert len(judgments["base"]) == 1
    assert "by_intent" in metrics["finetuned"]


def test_run_eval_end_to_end_with_stubs(small_cfg: Config) -> None:
    run_prep(small_cfg)
    out = run_eval(small_cfg, StubGenerator(), judge=FakeProvider())
    for name in ("meta.json", "metrics.json", "predictions.jsonl", "report.md"):
        assert (out / name).exists(), name
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["smoke"] is True
    assert meta["judge"] == {
        "enabled": True,
        "provider": "fake",
        "model": "fake-1",
        "max_examples": small_cfg.eval.judge.max_examples,
        "meaningful": False,
    }
    assert meta["n_examples"] == small_cfg.eval.max_examples
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {"base", "finetuned", "delta_finetuned_minus_base"}
    preds = list(read_jsonl(out / "predictions.jsonl"))
    assert len(preds) == meta["n_examples"]
    assert {"base", "finetuned", "judge_base", "judge_finetuned", "reference"} <= preds[0].keys()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Smoke run" in report and "placeholders" in report


def test_run_eval_requires_adapter_for_finetuned_arm(small_cfg: Config) -> None:
    run_prep(small_cfg)
    with pytest.raises(ValueError, match="adapter"):
        run_eval(small_cfg, StubGenerator(has_adapter=False))
    out = run_eval(small_cfg, StubGenerator(has_adapter=False), arms=("base",))
    assert Path(out, "metrics.json").exists()


def test_broken_judge_never_loses_predictions(small_cfg: Config) -> None:
    """An SDK error (e.g. no API key) is recorded, the judge is dropped after a few calls,
    and the predictions are still written."""

    def no_key(*_: object, **__: object) -> str:
        raise TypeError("Could not resolve authentication method")

    run_prep(small_cfg)
    judge = FakeProvider(responder=no_key)
    out = run_eval(small_cfg, StubGenerator(), judge=judge)
    assert len(judge.calls) == runner.JUDGE_FAIL_FAST
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    for arm in ("base", "finetuned"):
        assert metrics[arm]["judged"] == 0
        assert metrics[arm]["judge_errors"] == min(small_cfg.eval.judge.max_examples, metrics[arm]["n"])
    preds = list(read_jsonl(out / "predictions.jsonl"))
    assert len(preds) == small_cfg.eval.max_examples
    assert "TypeError" in preds[0]["judge_base"]["error"]
    assert preds[-1]["judge_finetuned"]["error"].startswith("skipped")
