"""Raw data sources: the in-repo synthetic generator (default), a local JSONL file, or the
optional Bitext dataset downloaded at runtime.

Bitext rows are never written to this repository. See DATA_CARD.md for the license analysis
(CDLA-Sharing-1.0) before you publish anything derived from them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from ftkit.config import Config
from ftkit.data import synth
from ftkit.prompts import build_system_prompt

BITEXT_DATASET = "bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset"
BITEXT_REVISION = "12dd624ddcd3057382b2faad661bcda1fa869491"  # checked 2026-12-04
BITEXT_ESCALATE_INTENTS = {"human_agent": "customer requested a human"}


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def bitext_row_to_record(row: dict[str, Any], index: int, store_name: str) -> dict[str, Any]:
    """Map one Bitext row (instruction/intent/category/response) onto our schema."""
    intent = str(row.get("intent") or "unknown")
    response = str(row.get("response") or "").strip()
    escalate = intent in BITEXT_ESCALATE_INTENTS
    if escalate:
        response = f"{response}\n[ESCALATE: {BITEXT_ESCALATE_INTENTS[intent]}]"
    return {
        "id": f"bitext-{index:06d}",
        "messages": [
            {"role": "system", "content": build_system_prompt(store_name)},
            {"role": "user", "content": str(row.get("instruction") or "")},
            {"role": "assistant", "content": response},
        ],
        "intent": intent,
        "escalate": escalate,
        "template_id": None,
        "facts": [],
        "source": "bitext-cdla-sharing-1.0",
    }


def load_bitext(max_rows: int | None, store_name: str) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset  # optional dependency, imported lazily

    ds = load_dataset(BITEXT_DATASET, split="train", revision=BITEXT_REVISION)
    if max_rows:
        ds = ds.shuffle(seed=0).select(range(min(max_rows, len(ds))))
    for i, row in enumerate(ds):
        yield bitext_row_to_record(row, i, store_name)


def raw_records(cfg: Config) -> Iterator[dict[str, Any]]:
    """Return raw records for the configured source (not yet validated or cleaned)."""
    data = cfg.data
    if data.source == "synthetic":
        for conv in synth.generate(data.synthetic.n_per_intent, cfg.seed, data.synthetic.store_name):
            yield conv.model_dump()
    elif data.source == "jsonl":
        yield from read_jsonl(data.raw_path)
    elif data.source == "bitext":
        yield from load_bitext(data.bitext_max_rows, data.synthetic.store_name)
    else:  # pragma: no cover - guarded by the config Literal
        raise ValueError(f"unknown data source {data.source!r}")
