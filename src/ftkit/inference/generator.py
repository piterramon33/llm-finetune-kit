"""Hugging Face generation backend shared by evaluation, the API and the Gradio demo.

One base model is loaded once. If a LoRA adapter is attached, the "base" arm runs with the
adapter disabled (``model.disable_adapter()``), so the side-by-side comparison costs a single
copy of the weights. Decoding is greedy with identical limits for both arms.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Protocol

from ftkit.config import Config
from ftkit.utils import resolve_device


class ChatGenerator(Protocol):
    """Anything that turns chat prompts into replies. Tests use a stub."""

    has_adapter: bool

    def generate(
        self, prompts: list[list[dict[str, str]]], use_adapter: bool = True, max_new_tokens: int | None = None
    ) -> list[str]: ...


def torch_dtype(name: str, device: str) -> Any:
    import torch

    if device == "cpu" and name in ("float16", "bfloat16", "auto"):
        return torch.float32  # half precision on CPU is slow or unsupported for many ops
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(name, "auto")


class HFGenerator:
    def __init__(
        self,
        base_model: str,
        adapter_path: str | None = None,
        revision: str | None = None,
        device: str = "auto",
        dtype: str = "float16",
        load_in_4bit: bool = False,
        max_new_tokens: int = 256,
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = resolve_device(device)
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model, revision=revision, trust_remote_code=trust_remote_code
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs: dict[str, Any] = {"revision": revision, "trust_remote_code": trust_remote_code}
        if load_in_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype(dtype, self.device),
            )
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["dtype"] = torch_dtype(dtype, self.device)
        model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
        if "device_map" not in kwargs:
            model.to(self.device)

        self.has_adapter = bool(adapter_path)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        self.model = model
        self._torch = torch

    @classmethod
    def from_config(
        cls, cfg: Config, adapter_path: str | None = None, with_adapter: bool = True
    ) -> HFGenerator:
        """Build from a config. The adapter (``serve.adapter_path`` or ``train.output_dir``)
        is attached only if it exists on disk."""
        adapter = adapter_path or cfg.serve.adapter_path or cfg.train.output_dir
        if not with_adapter or not (Path(adapter) / "adapter_config.json").exists():
            adapter = None
        return cls(
            base_model=cfg.model.base_model,
            adapter_path=adapter,
            revision=cfg.model.revision,
            device=cfg.model.device,
            dtype=cfg.model.torch_dtype,
            load_in_4bit=cfg.model.load_in_4bit,
            max_new_tokens=cfg.eval.max_new_tokens,
            trust_remote_code=cfg.model.trust_remote_code,
        )

    def generate(
        self, prompts: list[list[dict[str, str]]], use_adapter: bool = True, max_new_tokens: int | None = None
    ) -> list[str]:
        texts = [
            self.tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts
        ]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(self.model.device)
        adapter_off = self.has_adapter and not use_adapter
        ctx = self.model.disable_adapter() if adapter_off else nullcontext()
        with self._torch.inference_mode(), ctx:
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        return [t.strip() for t in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
