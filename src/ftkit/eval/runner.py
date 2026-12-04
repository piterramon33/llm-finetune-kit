"""Base vs fine-tuned evaluation on the held-out test split.

Writes ``<results_dir>/<run_name>_<utc>/`` with ``meta.json``, ``metrics.json``,
``predictions.jsonl`` and ``report.md`` (format documented in eval/results/README.md).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ftkit.config import Config
from ftkit.data.sources import read_jsonl, write_jsonl
from ftkit.eval.judge import Judgment, aggregate, judge_one
from ftkit.eval.metrics import EvalExample, compute_metrics
from ftkit.inference.generator import ChatGenerator
from ftkit.llm.base import LLMProvider
from ftkit.utils import git_sha, utc_stamp

ARMS = ("base", "finetuned")
HEADLINE = (
    "escalation_f1",
    "escalation_accuracy",
    "fact_recall",
    "rouge_l",
    "token_f1",
    "format_ok",
    "avg_words",
)


def load_test_rows(cfg: Config) -> list[dict[str, Any]]:
    rows = list(read_jsonl(Path(cfg.data.processed_dir) / "test.jsonl"))
    if cfg.eval.max_examples:
        rows = rows[: cfg.eval.max_examples]
    if not rows:
        raise ValueError("test split is empty; run `ftkit prep` first")
    return rows


def generate_predictions(
    generator: ChatGenerator,
    rows: list[dict[str, Any]],
    arms: tuple[str, ...],
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, list[str]]:
    preds: dict[str, list[str]] = {}
    for arm in arms:
        use_adapter = arm == "finetuned"
        if use_adapter and not generator.has_adapter:
            raise ValueError(
                "finetuned arm requested but no adapter is loaded; train first or pass --adapter"
            )
        out: list[str] = []
        for i in range(0, len(rows), batch_size):
            batch = [r["prompt"] for r in rows[i : i + batch_size]]
            out.extend(generator.generate(batch, use_adapter=use_adapter, max_new_tokens=max_new_tokens))
            print(f"[eval] {arm}: {min(i + batch_size, len(rows))}/{len(rows)}", flush=True)
        preds[arm] = out
    return preds


def _examples(rows: list[dict[str, Any]], predictions: list[str]) -> list[EvalExample]:
    return [
        EvalExample(
            prediction=pred,
            reference=row["completion"][-1]["content"],
            gold_escalate=bool(row.get("escalate")),
            facts=list(row.get("facts") or []),
            intent=row.get("intent", "unknown"),
        )
        for row, pred in zip(rows, predictions, strict=True)
    ]


def metrics_by_intent(examples: list[EvalExample]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[EvalExample]] = defaultdict(list)
    for ex in examples:
        groups[ex.intent].append(ex)
    keep = ("n", "escalation_accuracy", "fact_recall", "rouge_l")
    return {k: {m: v for m, v in compute_metrics(g).items() if m in keep} for k, g in sorted(groups.items())}


# stop calling the judge if its first calls of the run all fail (bad key, no network)
JUDGE_FAIL_FAST = 3


def score(
    rows: list[dict[str, Any]],
    predictions: dict[str, list[str]],
    judge: LLMProvider | None = None,
    judge_max_examples: int = 50,
) -> tuple[dict[str, Any], dict[str, list[Judgment]]]:
    metrics: dict[str, Any] = {}
    judgments: dict[str, list[Judgment]] = {}
    judge_broken = False
    for arm, preds in predictions.items():
        examples = _examples(rows, preds)
        arm_metrics: dict[str, Any] = dict(compute_metrics(examples))
        arm_metrics["by_intent"] = metrics_by_intent(examples)
        if judge is not None:
            judged: list[Judgment] = []
            for row, pred in list(zip(rows, preds, strict=True))[:judge_max_examples]:
                if judge_broken:
                    judged.append(Judgment(scores=None, error="skipped: judge failed on its first calls"))
                    continue
                gold = row["completion"][-1]["content"]
                judged.append(judge_one(judge, row["prompt"], gold, pred, bool(row.get("escalate"))))
                if not judgments and len(judged) == JUDGE_FAIL_FAST and all(j.error for j in judged):
                    judge_broken = True
                    print(f"[eval] judge failed {JUDGE_FAIL_FAST} times, skipping it: {judged[-1].error}")
            judgments[arm] = judged
            arm_metrics.update(aggregate(judged))
        metrics[arm] = arm_metrics
    if all(a in metrics for a in ARMS):
        metrics["delta_finetuned_minus_base"] = {
            k: round(metrics["finetuned"][k] - metrics["base"][k], 4)
            for k in metrics["base"]
            if isinstance(metrics["base"][k], (int, float)) and k != "n" and k in metrics["finetuned"]
        }
    return metrics, judgments


def render_report(meta: dict[str, Any], metrics: dict[str, Any]) -> str:
    arms = [a for a in ARMS if a in metrics]
    keys = list(HEADLINE) + sorted(k for k in metrics[arms[0]] if k.startswith("judge_"))
    lines = [f"# Evaluation: {meta['run_name']}", ""]
    if meta.get("smoke"):
        lines += [
            "> **Smoke run.** Tiny model, a few training steps: these numbers only prove the pipeline "
            "runs end to end. They say nothing about model quality.",
            "",
        ]
    if meta["judge"]["enabled"] and not meta["judge"]["meaningful"]:
        lines += [
            "> Judge scores come from the offline `fake` provider and are placeholders, not measurements.",
            "",
        ]
    lines += [
        f"- Base model: `{meta['base_model']}` (revision `{meta.get('revision') or 'latest'}`)",
        f"- Adapter: `{meta.get('adapter_path')}`",
        f"- Test examples: {meta['n_examples']}, git: `{meta.get('git_sha')}`, created {meta['created_utc']}",
        "",
        "| metric | " + " | ".join(arms) + " |",
        "|---|" + "---|" * len(arms),
    ]
    for key in keys:
        lines.append(f"| {key} | " + " | ".join(str(metrics[a].get(key, "")) for a in arms) + " |")
    return "\n".join(lines) + "\n"


def run_eval(
    cfg: Config,
    generator: ChatGenerator,
    judge: LLMProvider | None = None,
    arms: tuple[str, ...] = ARMS,
    adapter_path: str | None = None,
    config_dict: dict[str, Any] | None = None,
) -> Path:
    rows = load_test_rows(cfg)
    predictions = generate_predictions(generator, rows, arms, cfg.eval.batch_size, cfg.eval.max_new_tokens)
    metrics, judgments = score(rows, predictions, judge, cfg.eval.judge.max_examples)

    stamp = utc_stamp()
    out_dir = Path(cfg.eval.results_dir) / f"{cfg.run_name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_name": cfg.run_name,
        "created_utc": stamp,
        "git_sha": git_sha(),
        "smoke": cfg.smoke,
        "base_model": cfg.model.base_model,
        "revision": cfg.model.revision,
        "adapter_path": adapter_path or (cfg.train.output_dir if "finetuned" in arms else None),
        "n_examples": len(rows),
        "arms": list(arms),
        "decoding": {"do_sample": False, "max_new_tokens": cfg.eval.max_new_tokens},
        "judge": {
            "enabled": judge is not None,
            "provider": judge.name if judge else None,
            "model": judge.model if judge else None,
            "max_examples": cfg.eval.judge.max_examples if judge else 0,
            "meaningful": judge is not None and judge.name != "fake",
        },
        "config": config_dict or cfg.model_dump(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pred_rows = []
    for i, row in enumerate(rows):
        rec: dict[str, Any] = {
            "id": row["id"],
            "intent": row.get("intent"),
            "gold_escalate": row.get("escalate"),
            "reference": row["completion"][-1]["content"],
        }
        for arm in predictions:
            rec[arm] = predictions[arm][i]
            if arm in judgments and i < len(judgments[arm]):
                j = judgments[arm][i]
                rec[f"judge_{arm}"] = j.scores if j.scores else {"error": j.error}
        pred_rows.append(rec)
    write_jsonl(out_dir / "predictions.jsonl", pred_rows)
    (out_dir / "report.md").write_text(render_report(meta, metrics), encoding="utf-8")
    return out_dir
