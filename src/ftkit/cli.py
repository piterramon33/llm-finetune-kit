"""Command-line entry point: ``ftkit <command> -c configs/<name>.yaml [--set key.path=value ...]``.

Commands: synth, prep, train, eval, export, card, serve, demo,
pipeline (prep -> train -> eval -> export).
The Colab notebook calls exactly these commands.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ftkit.config import Config, load_config

DEFAULT_CONFIG = "configs/base.yaml"


def _load_tokenizer(cfg: Config) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("[prep] transformers not installed: skipping chat-template rendering")
        return None
    return AutoTokenizer.from_pretrained(
        cfg.model.base_model, revision=cfg.model.revision, trust_remote_code=cfg.model.trust_remote_code
    )


def cmd_synth(cfg: Config, args: argparse.Namespace) -> None:
    from ftkit.data import synth
    from ftkit.data.sources import write_jsonl

    out = args.out or cfg.data.raw_path
    n = write_jsonl(
        out,
        (
            c.model_dump()
            for c in synth.generate(cfg.data.synthetic.n_per_intent, cfg.seed, cfg.data.synthetic.store_name)
        ),
    )
    print(f"[synth] wrote {n} conversations to {out}")


def cmd_prep(cfg: Config, args: argparse.Namespace) -> None:
    from ftkit.data.prep import run_prep

    tokenizer = _load_tokenizer(cfg) if cfg.data.render_text and not args.no_tokenizer else None
    report = run_prep(cfg, tokenizer)
    print(
        f"[prep] raw={report.raw} invalid={report.invalid} too_long={report.too_long} "
        f"duplicates={report.duplicates} kept={report.kept} splits={report.split_sizes}"
    )
    if report.token_stats:
        print(f"[prep] tokens per example: {report.token_stats}")
    if report.errors:
        print("[prep] first validation errors:\n  " + "\n  ".join(report.errors[:5]))
    print(f"[prep] wrote {cfg.data.processed_dir}/{{train,val,test}}.jsonl and stats.json")


def cmd_train(cfg: Config, args: argparse.Namespace) -> None:
    from ftkit.train import run_train

    run_train(cfg)


def _judge(cfg: Config, args: argparse.Namespace) -> Any:
    enabled = cfg.eval.judge.enabled if args.judge is None else args.judge
    if not enabled:
        return None
    from ftkit.llm import get_provider

    provider = get_provider(
        args.judge_provider or cfg.eval.judge.provider, args.judge_model or cfg.eval.judge.model
    )
    print(f"[eval] LLM judge: provider={provider.name} model={provider.model}")
    return provider


def cmd_eval(cfg: Config, args: argparse.Namespace) -> None:
    from ftkit.eval.runner import run_eval
    from ftkit.inference.generator import HFGenerator

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    judge = _judge(cfg, args)
    generator = HFGenerator.from_config(cfg, adapter_path=args.adapter, with_adapter="finetuned" in arms)
    out = run_eval(cfg, generator, judge=judge, arms=arms, adapter_path=args.adapter)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"[eval] results written to {out}")


def cmd_export(cfg: Config, args: argparse.Namespace) -> None:
    from ftkit.export import run_export

    if args.gguf:
        cfg.export.gguf.enabled = True
    print(json.dumps(run_export(cfg, args.adapter, skip_merge=args.skip_merge), indent=2))


def cmd_serve(cfg: Config, args: argparse.Namespace) -> None:
    import uvicorn

    from ftkit.inference.generator import HFGenerator
    from ftkit.serve.api import create_app

    generator = HFGenerator.from_config(cfg, adapter_path=args.adapter)
    app = create_app(generator, cfg.data.synthetic.store_name)
    uvicorn.run(app, host=args.host or cfg.serve.host, port=args.port or cfg.serve.port)


def cmd_demo(cfg: Config, args: argparse.Namespace) -> None:
    from ftkit.inference.generator import HFGenerator
    from ftkit.serve.gradio_app import build_demo

    generator = HFGenerator.from_config(cfg, adapter_path=args.adapter)
    build_demo(generator, cfg.data.synthetic.store_name).launch(share=args.share)


def cmd_card(cfg: Config, args: argparse.Namespace) -> None:
    from ftkit.card import run_card

    print(f"[card] model card written to {run_card(cfg, args.results, args.out)}")


def cmd_pipeline(cfg: Config, args: argparse.Namespace) -> None:
    cmd_prep(cfg, argparse.Namespace(no_tokenizer=False))
    cmd_train(cfg, args)
    cmd_eval(
        cfg,
        argparse.Namespace(
            arms="base,finetuned",
            adapter=None,
            judge=args.judge,
            judge_provider=args.judge_provider,
            judge_model=args.judge_model,
        ),
    )
    if not args.skip_export:
        cmd_export(cfg, argparse.Namespace(adapter=None, skip_merge=False, gguf=False))


def _add_judge_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--judge", dest="judge", action="store_true", default=None, help="enable the LLM judge")
    p.add_argument("--no-judge", dest="judge", action="store_false", help="disable the LLM judge")
    p.add_argument("--judge-provider", help="anthropic | openai | gemini | ollama | fake")
    p.add_argument("--judge-model", help="override the judge model id")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=DEFAULT_CONFIG, help="YAML config file")
    common.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set train.max_steps=20 (repeatable)",
    )

    parser = argparse.ArgumentParser(prog="ftkit", description="LLM fine-tuning kit for customer support")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", parents=[common], help="write the synthetic dataset to data.raw_path")
    p.add_argument("--out", help="output JSONL (default: data.raw_path)")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("prep", parents=[common], help="validate, clean, dedupe, split, render chat template")
    p.add_argument("--no-tokenizer", action="store_true", help="skip chat-template rendering (offline)")
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser("train", parents=[common], help="QLoRA/LoRA fine-tuning")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", parents=[common], help="base vs fine-tuned on the test split")
    p.add_argument("--arms", default="base,finetuned", help="comma-separated: base,finetuned")
    p.add_argument("--adapter", help="adapter dir (default: train.output_dir)")
    _add_judge_args(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("export", parents=[common], help="merge adapter; optional GGUF + Ollama Modelfile")
    p.add_argument("--adapter", help="adapter dir (default: train.output_dir)")
    p.add_argument("--skip-merge", action="store_true", help="reuse an existing merged model")
    p.add_argument("--gguf", action="store_true", help="force export.gguf.enabled=true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("serve", parents=[common], help="FastAPI inference endpoint")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--adapter")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("demo", parents=[common], help="Gradio side-by-side chat demo")
    p.add_argument("--adapter")
    p.add_argument("--share", action="store_true", help="create a public Gradio link (Colab)")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("card", parents=[common], help="fill in MODEL_CARD.md from the latest eval results")
    p.add_argument("--results", help="eval results dir (default: the latest one for this run_name)")
    p.add_argument("--out", help="output file (default: <results>/MODEL_CARD.md)")
    p.set_defaults(func=cmd_card)

    p = sub.add_parser("pipeline", parents=[common], help="prep -> train -> eval -> export")
    p.add_argument("--skip-export", action="store_true")
    _add_judge_args(p)
    p.set_defaults(func=cmd_pipeline)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.config).exists():
        print(f"config not found: {args.config}", file=sys.stderr)
        return 2
    cfg = load_config(args.config, args.set)
    args.func(cfg, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
