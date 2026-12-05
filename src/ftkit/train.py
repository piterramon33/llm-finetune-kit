"""QLoRA supervised fine-tuning with transformers + PEFT + TRL.

- On CUDA with ``model.load_in_4bit`` the base model is loaded in 4-bit NF4 (QLoRA).
  On CPU (the local smoke run) it is loaded in float32 and trained with plain LoRA.
- Data is TRL's conversational prompt/completion format, so the loss covers only the
  assistant reply (including the chat template's end-of-turn token) and not the prompt.
- Every log event is appended to ``<output_dir>/metrics.jsonl``; a summary goes to
  ``<output_dir>/train_summary.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ftkit.config import Config
from ftkit.utils import git_sha, resolve_device, utc_stamp


def _metrics_callback(path: Path) -> Any:
    from transformers import TrainerCallback

    class JsonlMetrics(TrainerCallback):
        def on_log(
            self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any
        ) -> None:
            if logs:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **logs}) + "\n")

    return JsonlMetrics()


def _gpu_name() -> str | None:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def load_base_for_training(cfg: Config, device: str) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    from ftkit.inference.generator import torch_dtype

    kwargs: dict[str, Any] = {
        "revision": cfg.model.revision,
        "trust_remote_code": cfg.model.trust_remote_code,
    }
    quantized = cfg.model.load_in_4bit and device == "cuda"
    if quantized:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype(cfg.model.torch_dtype, device),
        )
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch_dtype(cfg.model.torch_dtype, device)
    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model, **kwargs)
    if quantized:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.train.gradient_checkpointing
        )
    elif device == "cuda":
        model.to(torch.device("cuda"))
    model.config.use_cache = False
    return model


def run_train(cfg: Config) -> Path:
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg.seed)
    device = resolve_device(cfg.model.device)
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.base_model, revision=cfg.model.revision, trust_remote_code=cfg.model.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    processed = Path(cfg.data.processed_dir)
    files = {"train": str(processed / "train.jsonl")}
    has_val = (processed / "val.jsonl").exists() and (processed / "val.jsonl").stat().st_size > 0
    if has_val:
        files["validation"] = str(processed / "val.jsonl")
    ds = load_dataset("json", data_files=files)
    ds = ds.select_columns(["prompt", "completion"])
    train_ds = ds["train"]
    if cfg.train.max_train_samples:
        train_ds = train_ds.select(range(min(cfg.train.max_train_samples, len(train_ds))))
    eval_ds = ds["validation"] if has_val else None
    if eval_ds is not None and cfg.train.max_eval_samples:
        eval_ds = eval_ds.select(range(min(cfg.train.max_eval_samples, len(eval_ds))))

    model = load_base_for_training(cfg, device)
    peft_config = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    on_gpu = device == "cuda"
    do_eval = eval_ds is not None and bool(cfg.train.eval_steps)
    t = cfg.train
    args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=t.num_train_epochs,
        max_steps=t.max_steps,
        per_device_train_batch_size=t.per_device_train_batch_size,
        per_device_eval_batch_size=t.per_device_eval_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler_type,
        # transformers 5 folded warmup_ratio into warmup_steps: a value < 1 is a ratio
        warmup_steps=t.warmup_ratio,
        weight_decay=t.weight_decay,
        max_length=t.max_length,
        completion_only_loss=True,
        logging_steps=t.logging_steps,
        eval_strategy="steps" if do_eval else "no",
        eval_steps=t.eval_steps if do_eval else None,
        save_strategy="steps",
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        gradient_checkpointing=t.gradient_checkpointing and on_gpu,
        optim=t.optim if on_gpu else "adamw_torch",
        fp16=t.fp16 and on_gpu,
        bf16=t.bf16 and on_gpu,
        use_cpu=not on_gpu,
        report_to=t.report_to or "none",
        seed=cfg.seed,
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds if do_eval else None,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[_metrics_callback(metrics_path)],
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    share = 100 * trainable / total
    print(f"[train] device={device} trainable params: {trainable:,} / {total:,} ({share:.2f}%)")

    started = time.time()
    result = trainer.train()
    final_eval = trainer.evaluate() if do_eval else {}
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    summary = {
        "run_name": cfg.run_name,
        "created_utc": utc_stamp(),
        "git_sha": git_sha(),
        "smoke": cfg.smoke,
        "device": device,
        "gpu": _gpu_name() if on_gpu else None,
        "base_model": cfg.model.base_model,
        "revision": cfg.model.revision,
        "quantized_4bit": cfg.model.load_in_4bit and device == "cuda",
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds) if eval_ds is not None else 0,
        "trainable_params": trainable,
        "total_params": total,
        "global_step": result.global_step,
        "train_loss": result.training_loss,
        "train_runtime_s": round(time.time() - started, 1),
        "final_eval": final_eval,
        "config": cfg.model_dump(),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[train] adapter saved to {out_dir}")
    return out_dir
