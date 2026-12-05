from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftkit.card import CARD_NAME, latest_results, run_card
from ftkit.cli import main
from ftkit.config import Config
from ftkit.data.prep import run_prep
from ftkit.eval.runner import run_eval
from ftkit.llm.fake import FakeProvider

from .conftest import StubGenerator


def _write_train_summary(cfg: Config, **extra: object) -> None:
    adapter = Path(cfg.train.output_dir)
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"\0" * 2048)
    summary = {
        "device": "cuda",
        "gpu": "Tesla T4",
        "quantized_4bit": True,
        "train_examples": 400,
        "train_runtime_s": 1380.0,
        "global_step": 120,
        "config": cfg.model_dump(),
        **extra,
    }
    (adapter / "train_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _evaluated(cfg: Config, judge: FakeProvider | None = None) -> Path:
    run_prep(cfg)
    return run_eval(cfg, StubGenerator(), judge=judge)


def _row(card: str, label: str) -> list[str]:
    line = next(ln for ln in card.splitlines() if ln.startswith(f"| {label} |"))
    return [cell.strip() for cell in line.strip("|").split("|")][1:]


def test_card_copies_metrics_and_training_facts(small_cfg: Config) -> None:
    out = _evaluated(small_cfg)
    _write_train_summary(small_cfg)
    path = run_card(small_cfg)
    assert path == out / CARD_NAME
    card = path.read_text(encoding="utf-8")
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))

    base, ft, delta = _row(card, "Escalation F1")
    assert base == f"{metrics['base']['escalation_f1']:.4f}"
    assert ft == f"{metrics['finetuned']['escalation_f1']:.4f}"
    assert delta == f"{metrics['delta_finetuned_minus_base']['escalation_f1']:+.4f}"
    assert _row(card, "Judge: helpfulness (1–5)") == ["not run"] * 3
    assert "Judge: not run." in card

    assert "Tesla T4, 23.0 min of training, 120 steps" in card
    assert "QLoRA (4-bit NF4 base, LoRA r=" in card
    assert "LoRA adapter (2.0 KB)" in card
    assert "merged model: not exported" in card
    assert "**Smoke run.**" in card  # smoke.yaml
    assert "license: Apache-2.0" in card
    assert "### By intent" in card
    assert "TODO: the owner chooses a license" in card


def test_fake_judge_scores_are_left_out(small_cfg: Config) -> None:
    out = _evaluated(small_cfg, judge=FakeProvider())
    card = run_card(small_cfg, results=str(out)).read_text(encoding="utf-8")
    assert _row(card, "Judge: escalation (1–5)") == ["not run"] * 3
    assert "offline fake provider" in card


def test_real_judge_scores_are_copied(small_cfg: Config) -> None:
    out = _evaluated(small_cfg, judge=FakeProvider())
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta["judge"].update(provider="anthropic", model="claude-sonnet-5-5", meaningful=True)
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))

    card = run_card(small_cfg, results=str(out)).read_text(encoding="utf-8")
    base, ft, _ = _row(card, "Judge: helpfulness (1–5)")
    assert base == f"{metrics['base']['judge_helpfulness']:.3f}"
    assert ft == f"{metrics['finetuned']['judge_helpfulness']:.3f}"
    assert "`anthropic` / `claude-sonnet-5-5` over" in card


def test_judge_that_scored_nothing_is_reported_as_not_run(small_cfg: Config) -> None:
    def no_key(*_a: object, **_k: object) -> str:
        raise TypeError("no API key")

    out = _evaluated(small_cfg, judge=FakeProvider(responder=no_key))
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta["judge"].update(provider="anthropic", meaningful=True)
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    card = run_card(small_cfg, results=str(out)).read_text(encoding="utf-8")
    assert "scored nothing" in card
    assert _row(card, "Judge: policy compliance (1–5)") == ["not run"] * 3


def test_missing_training_summary_says_not_measured(small_cfg: Config) -> None:
    _evaluated(small_cfg)
    card = run_card(small_cfg).read_text(encoding="utf-8")
    assert "| Hardware / time | not measured |" in card
    assert "LoRA adapter (not measured)" in card


def test_latest_results_and_errors(small_cfg: Config) -> None:
    with pytest.raises(FileNotFoundError):
        latest_results(small_cfg)
    results = Path(small_cfg.eval.results_dir)
    (results / f"{small_cfg.run_name}_20260101T000000Z").mkdir(parents=True)
    newest = results / f"{small_cfg.run_name}_20261231T000000Z"
    newest.mkdir()
    assert latest_results(small_cfg) == newest
    with pytest.raises(FileNotFoundError, match="ftkit eval"):
        run_card(small_cfg)


def test_cli_card_command(small_cfg: Config, tmp_path: Path) -> None:
    out = _evaluated(small_cfg)
    config = tmp_path / "cfg.yaml"
    config.write_text(json.dumps(small_cfg.model_dump()), encoding="utf-8")  # JSON is valid YAML
    target = tmp_path / "card.md"
    assert main(["card", "-c", str(config), "--results", str(out), "--out", str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith(f"# Model card: `{small_cfg.run_name}`")
