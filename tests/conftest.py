from __future__ import annotations

from pathlib import Path

import pytest

from ftkit.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]


class StubGenerator:
    """Stands in for HFGenerator: no torch, no downloads. Replies depend on the arm."""

    def __init__(self, has_adapter: bool = True) -> None:
        self.has_adapter = has_adapter
        self.calls: list[dict] = []

    def generate(self, prompts, use_adapter=True, max_new_tokens=None):
        self.calls.append({"prompts": prompts, "use_adapter": use_adapter, "max_new_tokens": max_new_tokens})
        out = []
        for prompt in prompts:
            last = prompt[-1]["content"].lower()
            if use_adapter and ("human" in last or "charge" in last):
                out.append("I'm connecting you with our team.\n[ESCALATE: customer requested a human]")
            elif use_adapter:
                out.append("Standard shipping takes 3-5 business days and is free on orders over $50.")
            else:
                out.append("Hello! How can I help?")
        return out


@pytest.fixture
def stub_generator() -> StubGenerator:
    return StubGenerator()


@pytest.fixture
def small_cfg(tmp_path: Path) -> Config:
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.raw_path = str(tmp_path / "raw.jsonl")
    cfg.data.synthetic.n_per_intent = 12
    cfg.eval.results_dir = str(tmp_path / "results")
    cfg.train.output_dir = str(tmp_path / "adapter")
    cfg.export.merged_dir = str(tmp_path / "merged")
    return cfg
