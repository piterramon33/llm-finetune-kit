"""Fill in the model card from the files a real run leaves behind.

Reads ``<results>/meta.json`` and ``metrics.json`` (from ``ftkit eval``), the adapter's
``train_summary.json`` (from ``ftkit train``), ``stats.json`` (from ``ftkit prep``) and what
``ftkit export`` wrote. Writes ``<results>/MODEL_CARD.md``. Anything it cannot find is written
as "not measured"; it never estimates a value.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ftkit.config import Config

NOT_MEASURED = "not measured"
CARD_NAME = "MODEL_CARD.md"

# licenses of the base models the configs pin; anything else must be checked by hand
KNOWN_LICENSES = {
    "Qwen/Qwen2.5-1.5B-Instruct": "Apache-2.0",
    "Qwen/Qwen2.5-0.5B-Instruct": "Apache-2.0",
    "HuggingFaceTB/SmolLM2-135M-Instruct": "Apache-2.0",
}

# (label, metrics.json key, how to print it)
METRIC_ROWS = (
    ("Escalation F1", "escalation_f1", "{:.4f}"),
    ("Escalation recall (missed hand-offs = 1 − recall)", "escalation_recall", "{:.4f}"),
    ("Escalation precision", "escalation_precision", "{:.4f}"),
    ("Escalation accuracy", "escalation_accuracy", "{:.4f}"),
    ("Fact recall", "fact_recall", "{:.4f}"),
    ("ROUGE-L", "rouge_l", "{:.4f}"),
    ("Token F1", "token_f1", "{:.4f}"),
    ("Format OK", "format_ok", "{:.4f}"),
    ("Average words per reply", "avg_words", "{:.1f}"),
)
JUDGE_ROWS = (
    ("Judge: helpfulness (1–5)", "judge_helpfulness"),
    ("Judge: policy compliance (1–5)", "judge_policy_compliance"),
    ("Judge: escalation (1–5)", "judge_escalation"),
)


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def latest_results(cfg: Config) -> Path:
    runs = sorted(p for p in Path(cfg.eval.results_dir).glob(f"{cfg.run_name}_*") if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"no eval results for run '{cfg.run_name}' in {cfg.eval.results_dir}")
    return runs[-1]


def _size(path: Path) -> str:
    n = float(path.stat().st_size)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _fmt(value: Any, pattern: str = "{}") -> str:
    if isinstance(value, bool) or value is None:
        return NOT_MEASURED
    if isinstance(value, (int, float)):
        return pattern.format(value)
    return str(value)


def _judge_status(meta: dict[str, Any], metrics: dict[str, Any]) -> tuple[bool, str]:
    """Return (scores are real measurements, sentence for the card)."""
    judge = meta.get("judge") or {}
    if not judge.get("enabled"):
        return False, "Judge: not run."
    who = f"`{judge.get('provider')}` / `{judge.get('model')}`"
    if not judge.get("meaningful"):
        return (
            False,
            f"Judge: {who} is the offline fake provider, so its scores are placeholders and are left out.",
        )
    arms = [metrics.get(a, {}) for a in ("base", "finetuned")]
    judged = [a.get("judged", 0) for a in arms]
    errors = [a.get("judge_errors", 0) for a in arms]
    if not all(judged):
        return False, (
            f"Judge: {who} was enabled but scored nothing (errors: base {errors[0]}, fine-tuned {errors[1]})."
        )
    return True, (
        f"Judge: {who} over {judged[0]} base and {judged[1]} fine-tuned replies "
        f"(errors: base {errors[0]}, fine-tuned {errors[1]})."
    )


def _eval_table(metrics: dict[str, Any], judge_ok: bool) -> list[str]:
    base, ft = metrics.get("base", {}), metrics.get("finetuned", {})
    delta = metrics.get("delta_finetuned_minus_base", {})
    lines = ["| Metric | Base | Fine-tuned | Δ |", "|---|---|---|---|"]
    rows = [(label, key, pattern) for label, key, pattern in METRIC_ROWS]
    rows += [(label, key, "{:.3f}") for label, key in JUDGE_ROWS]
    judge_keys = {key for _, key in JUDGE_ROWS}
    for label, key, pattern in rows:
        if key in judge_keys and not judge_ok:
            cells = ["not run"] * 3
        elif key == "fact_recall" and not ft.get("fact_examples", base.get("fact_examples")):
            cells = ["not measured (no test reply had facts to check)"] * 3
        else:
            signed = pattern.replace("{:", "{:+")
            cells = [_fmt(base.get(key), pattern), _fmt(ft.get(key), pattern), _fmt(delta.get(key), signed)]
        if key == "fact_recall" and ft.get("fact_examples"):
            n = ft["fact_examples"]
            label = f"{label} ({n} {'reply' if n == 1 else 'replies'} with facts)"
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def _by_intent_table(metrics: dict[str, Any]) -> list[str]:
    base = metrics.get("base", {}).get("by_intent", {})
    ft = metrics.get("finetuned", {}).get("by_intent", {})
    if not base and not ft:
        return []
    lines = [
        "| Intent | n | Escalation accuracy (base → fine-tuned) | ROUGE-L (base → fine-tuned) |",
        "|---|---|---|---|",
    ]
    for intent in sorted(set(base) | set(ft)):
        b, f = base.get(intent, {}), ft.get(intent, {})
        n = f.get("n", b.get("n"))
        acc = (
            f"{_fmt(b.get('escalation_accuracy'), '{:.2f}')} → {_fmt(f.get('escalation_accuracy'), '{:.2f}')}"
        )
        rouge = f"{_fmt(b.get('rouge_l'), '{:.2f}')} → {_fmt(f.get('rouge_l'), '{:.2f}')}"
        lines.append(f"| {intent} | {_fmt(n)} | {acc} | {rouge} |")
    return lines


def build_card(
    results_dir: Path,
    meta: dict[str, Any],
    metrics: dict[str, Any],
    train: dict[str, Any] | None,
    stats: dict[str, Any] | None,
    artifacts: dict[str, str],
) -> str:
    cfg = meta.get("config") or {}
    lora = (train or {}).get("config", {}).get("lora") or cfg.get("lora") or {}
    base_model = meta.get("base_model", NOT_MEASURED)
    license_ = KNOWN_LICENSES.get(base_model, "check the model page")
    revision = meta.get("revision") or "latest (not pinned)"

    if train is None:
        method = f"LoRA r={_fmt(lora.get('r'))}, alpha={_fmt(lora.get('alpha'))} (training summary not found)"
        hardware = NOT_MEASURED
    else:
        kind = "QLoRA (4-bit NF4 base" if train.get("quantized_4bit") else "LoRA (unquantized base"
        targets = ", ".join(lora.get("target_modules") or []) or NOT_MEASURED
        method = (
            f"{kind}, LoRA r={_fmt(lora.get('r'))}, alpha={_fmt(lora.get('alpha'))}, targets `{targets}`), "
            "loss on assistant replies only"
        )
        device = train.get("gpu") or train.get("device") or NOT_MEASURED
        runtime = train.get("train_runtime_s")
        minutes = f"{runtime / 60:.1f} min of training" if isinstance(runtime, (int, float)) else NOT_MEASURED
        hardware = f"{device}, {minutes}, {_fmt(train.get('global_step'))} steps"

    source = (cfg.get("data") or {}).get("source", NOT_MEASURED)
    if stats and stats.get("split_sizes"):
        sizes = stats["split_sizes"]
        splits = f"train {sizes.get('train')}, val {sizes.get('val')}, test {sizes.get('test')}"
        data = f"{source}: {splits} (see DATA_CARD.md)"
    elif train:
        data = f"{source}: {train.get('train_examples')} training examples (see DATA_CARD.md)"
    else:
        data = f"{source} (see DATA_CARD.md)"

    judge_ok, judge_line = _judge_status(meta, metrics)
    run_name = meta.get("run_name", results_dir.name)
    lines = [f"# Model card: `{run_name}`", ""]
    lines += [
        f"> Generated by `ftkit card` from `{results_dir.as_posix()}`. Numbers are copied from "
        '`metrics.json`; anything the run did not record says "not measured".',
        "",
    ]
    if meta.get("smoke"):
        lines += [
            "> **Smoke run.** Tiny model and a few training steps: these numbers only show that the "
            "pipeline runs end to end. Do not publish them as model quality.",
            "",
        ]
    lines += [
        "## Summary",
        "",
        "| | |",
        "|---|---|",
        f"| Base model | `{base_model}` at revision `{revision}` (license: {license_}) |",
        f"| Method | {method} |",
        "| Task | E-commerce customer support for a single store policy, with `[ESCALATE: <reason>]` "
        "hand-off to humans |",
        f"| Training data | {data} |",
        f"| Hardware / time | {hardware} |",
        f"| Artifacts | LoRA adapter ({artifacts['adapter']}); merged model: {artifacts['merged']}; "
        f"GGUF: {artifacts['gguf']} |",
        f"| Eval run | `{results_dir.as_posix()}` (git `{meta.get('git_sha') or NOT_MEASURED}`, "
        f"{_fmt(meta.get('n_examples'))} test examples) |",
        "",
        "## Intended use",
        "",
        "Drafting replies for order status, returns, refunds, shipping, cancellations, address changes,",
        "damaged items and product questions **for the store whose policy it was trained on**, with the",
        "order/product data supplied in the system prompt by the calling application. Escalation markers",
        "must be honored by the application (route to a human, do not show the marker to the customer).",
        "",
        "Out of scope: payments, account security, legal, medical or safety advice (these should",
        "escalate), and any store policy other than the one in training.",
        "",
        "## Evaluation (held-out phrasings, greedy decoding, identical prompt for both arms)",
        "",
        *_eval_table(metrics, judge_ok),
        "",
        judge_line,
        "",
    ]
    by_intent = _by_intent_table(metrics)
    if by_intent:
        lines += ["### By intent", "", *by_intent, ""]
    bitext = "bitext" in str(source)
    lines += [
        "## Limitations and risks",
        "",
        "- Trained on synthetic template data: expect lower quality on real customer wording, multi-issue"
        if not bitext
        else "- Trained on the Bitext dataset: expect lower quality on wording outside it, multi-issue",
        "  messages and other languages (see DATA_CARD.md).",
        "- Can still state facts not present in the provided data. Keep a human review path and log",
        "  escalations.",
        "- Missed escalations (false negatives) are the costliest error: watch escalation recall above",
        "  and re-test after any data change.",
        "",
        "## License",
        "",
        f"Base model license: {license_}. Adapter/merged weights: **TODO: the owner chooses a license**.",
    ]
    if bitext:
        lines.append("This run used the Bitext dataset: credit it and see DATA_CARD.md (CDLA-Sharing-1.0).")
    return "\n".join(lines) + "\n"


def _artifacts(cfg: Config, adapter_dir: Path) -> dict[str, str]:
    weights = adapter_dir / "adapter_model.safetensors"
    merged = Path(cfg.export.merged_dir)
    ggufs = sorted((merged.parent / "gguf").glob("*.gguf"))
    return {
        "adapter": _size(weights) if weights.is_file() else NOT_MEASURED,
        "merged": f"`{merged.as_posix()}`" if (merged / "config.json").is_file() else "not exported",
        "gguf": ", ".join(f"`{p.name}` ({_size(p)})" for p in ggufs) if ggufs else "not exported",
    }


def run_card(cfg: Config, results: str | None = None, out: str | None = None) -> Path:
    results_dir = Path(results) if results else latest_results(cfg)
    meta = _read_json(results_dir / "meta.json")
    metrics = _read_json(results_dir / "metrics.json")
    if meta is None or metrics is None:
        raise FileNotFoundError(f"{results_dir} has no meta.json/metrics.json; run `ftkit eval` first")
    adapter_dir = Path(meta.get("adapter_path") or cfg.train.output_dir)
    train = _read_json(adapter_dir / "train_summary.json")
    stats = _read_json(Path(cfg.data.processed_dir) / "stats.json")
    card = build_card(results_dir, meta, metrics, train, stats, _artifacts(cfg, adapter_dir))
    path = Path(out) if out else results_dir / CARD_NAME
    path.write_text(card, encoding="utf-8")
    return path
