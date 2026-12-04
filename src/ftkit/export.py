"""Merge the LoRA adapter into the base weights, then optionally convert to GGUF for
llama.cpp / Ollama.

The base model is reloaded in half (GPU) or full (CPU) precision for the merge, never in
4-bit: merging into quantized weights loses precision. GGUF conversion uses llama.cpp's
``convert_hf_to_gguf.py`` and ``llama-quantize``; the commands are built (and unit-tested)
here and run only when llama.cpp is present.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ftkit.config import Config
from ftkit.prompts import build_system_prompt
from ftkit.utils import resolve_device


def merge_adapter(cfg: Config, adapter_path: str | None = None) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = adapter_path or cfg.train.output_dir
    if not (Path(adapter) / "adapter_config.json").exists():
        raise FileNotFoundError(f"no LoRA adapter at {adapter}; run `ftkit train` first")
    device = resolve_device(cfg.model.device)
    dtype = torch.float16 if device == "cuda" and cfg.model.torch_dtype != "bfloat16" else torch.float32
    if device == "cuda" and cfg.model.torch_dtype == "bfloat16":
        dtype = torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model.base_model,
        revision=cfg.model.revision,
        dtype=dtype,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    out = Path(cfg.export.merged_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(str(out))
    print(f"[export] merged model saved to {out}")
    return out


@dataclass(frozen=True)
class GGUFPlan:
    f16_file: Path
    quant_file: Path
    commands: list[list[str]]


def _quantize_binary(llama_cpp_dir: Path) -> Path:
    exe = "llama-quantize.exe" if sys.platform == "win32" else "llama-quantize"
    for candidate in (
        llama_cpp_dir / "build" / "bin" / exe,
        llama_cpp_dir / "build" / "bin" / "Release" / exe,
        llama_cpp_dir / exe,
    ):
        if candidate.exists():
            return candidate
    return llama_cpp_dir / "build" / "bin" / exe


def plan_gguf(cfg: Config, python: str = sys.executable) -> GGUFPlan:
    merged = Path(cfg.export.merged_dir)
    llama = Path(cfg.export.gguf.llama_cpp_dir)
    quant = cfg.export.gguf.quantization.lower()
    stem = cfg.export.gguf.outfile or cfg.run_name
    out_dir = merged.parent / "gguf"
    f16 = out_dir / f"{stem}-f16.gguf"
    quant_file = out_dir / f"{stem}-{quant}.gguf"
    commands = [
        [
            python,
            str(llama / "convert_hf_to_gguf.py"),
            str(merged),
            "--outfile",
            str(f16),
            "--outtype",
            "f16",
        ],
    ]
    if quant not in ("f16", "none"):
        commands.append([str(_quantize_binary(llama)), str(f16), str(quant_file), quant.upper()])
    else:
        quant_file = f16
    return GGUFPlan(f16_file=f16, quant_file=quant_file, commands=commands)


def render_modelfile(gguf_file: Path, store_name: str, num_ctx: int = 4096) -> str:
    """Minimal Ollama Modelfile. No TEMPLATE: Ollama uses the chat template embedded in the
    GGUF metadata. Order/product data for a conversation can be appended to the system
    prompt by the calling app."""
    system = build_system_prompt(store_name).replace('"""', "'''")
    return (
        f"FROM ./{gguf_file.name}\n"
        f'SYSTEM """{system}"""\n'
        f"PARAMETER temperature 0\n"
        f"PARAMETER num_ctx {num_ctx}\n"
    )


def run_export(cfg: Config, adapter_path: str | None = None, skip_merge: bool = False) -> dict[str, str]:
    out: dict[str, str] = {}
    merged = Path(cfg.export.merged_dir) if skip_merge else merge_adapter(cfg, adapter_path)
    out["merged_dir"] = str(merged)
    plan = plan_gguf(cfg)
    plan.f16_file.parent.mkdir(parents=True, exist_ok=True)
    modelfile = plan.f16_file.parent / "Modelfile"
    modelfile.write_text(render_modelfile(plan.quant_file, cfg.data.synthetic.store_name), encoding="utf-8")
    out["modelfile"] = str(modelfile)

    steps = "\n".join(shlex.join(c) for c in plan.commands)
    gguf_dir = shlex.quote(str(plan.f16_file.parent))
    ollama = f"cd {gguf_dir} && ollama create {cfg.export.ollama_model_name} -f Modelfile"
    if not cfg.export.gguf.enabled:
        print(f"[export] GGUF disabled (export.gguf.enabled=false). To convert later:\n{steps}\n{ollama}")
        return out
    if not (Path(cfg.export.gguf.llama_cpp_dir) / "convert_hf_to_gguf.py").exists():
        where = cfg.export.gguf.llama_cpp_dir
        print(f"[export] llama.cpp not found at {where}; skipping GGUF. Commands:\n{steps}")
        return out
    for cmd in plan.commands:
        print(f"[export] $ {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    out["gguf"] = str(plan.quant_file)
    print(f"[export] GGUF ready: {plan.quant_file}\n[export] Ollama: {ollama}")
    return out
