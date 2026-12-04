from __future__ import annotations

from pathlib import Path

from ftkit.config import Config
from ftkit.export import plan_gguf, render_modelfile


def test_plan_gguf_commands(small_cfg: Config) -> None:
    small_cfg.export.gguf.llama_cpp_dir = "llama.cpp"
    plan = plan_gguf(small_cfg, python="python")
    convert, quantize = plan.commands
    assert convert[:2] == ["python", str(Path("llama.cpp") / "convert_hf_to_gguf.py")]
    assert convert[2] == small_cfg.export.merged_dir
    assert convert[-2:] == ["--outtype", "f16"]
    assert quantize[1:] == [str(plan.f16_file), str(plan.quant_file), "Q4_K_M"]
    assert plan.quant_file.name == "smoke-q4_k_m.gguf"


def test_plan_gguf_f16_only(small_cfg: Config) -> None:
    small_cfg.export.gguf.quantization = "f16"
    plan = plan_gguf(small_cfg)
    assert len(plan.commands) == 1 and plan.quant_file == plan.f16_file


def test_modelfile_uses_embedded_template() -> None:
    text = render_modelfile(Path("out/model-q4_k_m.gguf"), "Test Store")
    assert text.startswith("FROM ./model-q4_k_m.gguf\n")
    assert "TEMPLATE" not in text
    assert "Test Store" in text and "[ESCALATE: <short reason>]" in text
    assert "PARAMETER temperature 0" in text
