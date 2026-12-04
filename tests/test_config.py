from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ftkit.config import Config, deep_merge, load_config

from .conftest import ROOT

CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_shipped_config_loads(path: Path) -> None:
    cfg = load_config(path)
    assert isinstance(cfg, Config)
    assert cfg.model.revision, "every shipped config pins a model revision"


def test_smoke_extends_base() -> None:
    base = load_config(ROOT / "configs" / "base.yaml")
    smoke = load_config(ROOT / "configs" / "smoke.yaml")
    assert smoke.smoke is True and base.smoke is False
    assert smoke.model.base_model == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert smoke.model.load_in_4bit is False
    # inherited untouched from base.yaml
    assert smoke.lora.target_modules == base.lora.target_modules
    assert smoke.data.split.test == base.data.split.test


def test_cli_style_overrides() -> None:
    cfg = load_config(
        ROOT / "configs" / "smoke.yaml", ["train.max_steps=2", "eval.judge.enabled=false", "seed=7"]
    )
    assert cfg.train.max_steps == 2
    assert cfg.eval.judge.enabled is False
    assert cfg.seed == 7


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("train:\n  learning_rat: 0.1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_split_must_leave_training_data(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("data:\n  split:\n    val: 0.5\n    test: 0.45\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_circular_extends_detected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_deep_merge_does_not_mutate() -> None:
    base = {"a": {"b": 1, "c": 2}}
    out = deep_merge(base, {"a": {"b": 5}})
    assert out == {"a": {"b": 5, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}
