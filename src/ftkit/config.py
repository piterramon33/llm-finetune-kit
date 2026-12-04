"""Typed YAML configuration.

A config file may set ``extends: other.yaml`` (path relative to the file). The parent is
loaded first and the child is deep-merged on top, so a small override file (for example
``configs/smoke.yaml``) only lists what differs from ``configs/base.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SyntheticConfig(_Strict):
    store_name: str = "Lumen Goods"
    n_per_intent: int = Field(default=120, ge=1)


class SplitConfig(_Strict):
    val: float = Field(default=0.1, ge=0.0, lt=1.0)
    test: float = Field(default=0.1, ge=0.0, lt=1.0)
    # Records sharing this key always land in the same split (unseen phrasings in test).
    group_by: Literal["template_id", "id"] = "template_id"

    @model_validator(mode="after")
    def _check_sum(self) -> SplitConfig:
        if self.val + self.test >= 0.9:
            raise ValueError("split.val + split.test must leave at least 10% for training")
        return self


class DataConfig(_Strict):
    source: Literal["synthetic", "bitext", "jsonl"] = "synthetic"
    raw_path: str = "data/raw/synthetic.jsonl"
    processed_dir: str = "data/processed"
    synthetic: SyntheticConfig = SyntheticConfig()
    split: SplitConfig = SplitConfig()
    max_chars: int = Field(default=6000, ge=100)
    bitext_max_rows: int | None = None
    render_text: bool = True


class ModelConfig(_Strict):
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    revision: str | None = None
    load_in_4bit: bool = True
    torch_dtype: Literal["float16", "bfloat16", "float32", "auto"] = "float16"
    trust_remote_code: bool = False
    device: Literal["auto", "cpu", "cuda"] = "auto"


class LoraSettings(_Strict):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] | str = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )


class TrainConfig(_Strict):
    output_dir: str = "outputs/adapter"
    num_train_epochs: float = 2.0
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_length: int = 1024
    logging_steps: int = 10
    eval_steps: int | None = 50
    save_steps: int = 200
    save_total_limit: int = 2
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    fp16: bool = True
    bf16: bool = False
    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    report_to: list[str] = Field(default_factory=list)


class JudgeConfig(_Strict):
    enabled: bool = False
    provider: str | None = None  # None -> LLM_PROVIDER env var -> "anthropic"
    model: str | None = None  # None -> LLM_MODEL env var -> provider default
    max_examples: int = 50


class EvalConfig(_Strict):
    results_dir: str = "eval/results"
    max_examples: int | None = 200
    max_new_tokens: int = 256
    batch_size: int = 8
    judge: JudgeConfig = JudgeConfig()


class GGUFConfig(_Strict):
    enabled: bool = False
    llama_cpp_dir: str = "llama.cpp"
    quantization: str = "q4_k_m"
    outfile: str | None = None


class ExportConfig(_Strict):
    merged_dir: str = "outputs/merged"
    gguf: GGUFConfig = GGUFConfig()
    ollama_model_name: str = "support-assistant"


class ServeConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = 8000
    adapter_path: str | None = None  # None -> train.output_dir
    max_new_tokens: int = 256


class Config(_Strict):
    run_name: str = "support-assistant"
    seed: int = 42
    smoke: bool = False
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    lora: LoraSettings = LoraSettings()
    train: TrainConfig = TrainConfig()
    eval: EvalConfig = EvalConfig()
    export: ExportConfig = ExportConfig()
    serve: ServeConfig = ServeConfig()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_raw(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular 'extends' chain at {path}")
    seen.add(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    parent = data.pop("extends", None)
    if parent:
        data = deep_merge(_load_raw(path.parent / parent, seen), data)
    return data


def _apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``a.b.c=value`` overrides; values are parsed as YAML scalars."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = data
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return data


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    data = _load_raw(Path(path), set())
    data = _apply_overrides(data, overrides or [])
    return Config.model_validate(data)
