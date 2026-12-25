# LLM Fine-Tuning Kit: e-commerce customer support

**Fine-tune a small open-source LLM (QLoRA) into a store-specific support agent that follows your policy and knows when to hand off to a human. Free Colab GPU, end to end, one CLI.**

> **Status:** the full pipeline has been verified with a local CPU smoke run (tiny model, a few
> steps). No GPU training run has been recorded in this repo yet, so **there are no quality
> numbers here**. Run the Colab notebook and publish your own in [`MODEL_CARD.md`](MODEL_CARD.md).

## Features

- **Licensing checked first**: Apache-2.0 base models (pinned revisions) and an in-repo synthetic dataset you own outright. An optional CDLA-Sharing dataset loader is documented in [`DATA_CARD.md`](DATA_CARD.md).
- **Data prep**: schema validation, cleaning, dedupe, intent-stratified split that keeps every phrasing template in one split (no test leakage), and chat-template rendering.
- **QLoRA training** with Hugging Face `transformers` + `peft` + `trl`: 4-bit NF4 base, LoRA on all projection layers, loss on assistant replies only, metrics logged to JSONL.
- **Evaluation, base vs fine-tuned**: same system prompt, same greedy decoding, held-out phrasings. Escalation precision, recall and F1, fact recall, ROUGE-L, format checks, per-intent breakdown, plus an optional **LLM-as-judge** rubric (helpfulness, policy compliance, correct escalation) through a swappable provider layer (Anthropic by default, OpenAI, Gemini, Ollama, or an offline fake).
- **Export**: merge the adapter into fp16 weights, then optionally convert to GGUF with llama.cpp and generate an Ollama `Modelfile`.
- **Inference**: FastAPI endpoint (`/v1/chat`, `/v1/compare`) that turns the escalation marker into structured fields, and a Gradio demo with the base and fine-tuned models side by side.
- **Colab notebook** that runs every stage on a free T4 by calling the same CLI.

## Why fine-tune instead of prompting?

A prompt can describe a policy. Fine-tuning makes the model *behave* that way consistently, at a size you can run yourself.

| | Prompt engineering a general model | Fine-tuning a small model (this kit) |
|---|---|---|
| Policy adherence | Depends on the model reading a long policy every turn; small models drift | The policy and tone are in the weights; the prompt stays short |
| Escalation | Easy to over- or under-escalate; the output format is fragile | Trained on explicit examples, with a machine-readable `[ESCALATE: reason]` contract |
| Cost and latency | Large hosted model on every message | 0.5B–1.5B model on a CPU, a small GPU or Ollama; no per-token API bill |
| Data control | Customer messages go to a third-party API | Runs on your own infrastructure |
| Measurability | Hard to compare prompt tweaks | Held-out test set, base vs fine-tuned, same prompt for both |

Prompting is still the right first step, and the base model in this kit gets the full policy in its prompt too. Fine-tuning pays off once you need a cheap, private, consistent model for one narrow job. The eval in this kit is set up to show whether it does.

## Pipeline

```mermaid
flowchart LR
    A[Synthetic generator<br/>or JSONL / Bitext] --> B[ftkit prep<br/>validate · clean · dedupe<br/>group split · chat template]
    B --> C[(train / val / test<br/>JSONL)]
    C --> D[ftkit train<br/>QLoRA: 4-bit base + LoRA<br/>TRL SFTTrainer]
    D --> E[LoRA adapter]
    C --> F[ftkit eval<br/>base vs fine-tuned<br/>metrics + LLM judge]
    E --> F
    F --> G[eval/results/run/<br/>metrics · predictions · report]
    E --> H[ftkit export<br/>merge fp16 → GGUF → Ollama]
    E --> I[ftkit serve · FastAPI]
    E --> J[ftkit demo · Gradio<br/>side by side]
    K[[Provider layer<br/>anthropic · openai · gemini<br/>ollama · fake]] -.judge.-> F
```

## Licensing (checked 2026-12-04)

| Component | Choice | License | Evidence |
|---|---|---|---|
| Default base model | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) @ `989aa79` | Apache-2.0 | `LICENSE` file in the model repo + card metadata |
| Fast variant | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) @ `7ae5576` | Apache-2.0 | `LICENSE` file in the model repo + card metadata |
| CPU smoke-test model | [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) @ `12fd25f` | Apache-2.0 | Card metadata + License section |
| Default dataset | Synthetic generator in `src/ftkit/data/synth.py` | Same as this repo (MIT) | Written for this repo; no third-party data |
| Optional dataset | `bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset` | CDLA-Sharing-1.0 | Not committed; see [`DATA_CARD.md`](DATA_CARD.md) for the clause-by-clause analysis |

Apache-2.0 allows commercial use, modification and redistribution of fine-tuned weights, provided you keep the license and NOTICE and state your changes. Deliberately **not** used: `Qwen2.5-3B` (Qwen Research license, non-commercial) and gated Llama and Gemma models (custom licenses with extra terms). Revisions are pinned in `configs/*.yaml`, so a later license change upstream does not silently change what you train on.

## Quickstart: Colab (GPU training)

1. Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Set `REPO_URL` in the first code cell (or upload a zip of this repo).
3. Optional: add an `ANTHROPIC_API_KEY` Colab secret to enable the LLM judge.
4. **Runtime > Run all.** The notebook runs `ftkit prep → train → eval → export → card`, zips the adapter and results (with the filled-in model card) for download, then starts the demo (that last cell keeps running until you stop it).

## Quickstart: local

Requires Python 3.12 (3.10–3.12 work; very new versions may lack torch wheels). With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[all]"   # or: pip install -e ".[all]" inside a 3.12 venv
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
```

Run the whole pipeline on a CPU with a 135M model in a few minutes (a smoke test; the outputs are not useful replies):

```bash
ftkit prep   -c configs/smoke.yaml
ftkit train  -c configs/smoke.yaml
ftkit eval   -c configs/smoke.yaml      # uses the offline fake judge; scores are placeholders
ftkit export -c configs/smoke.yaml
ftkit serve  -c configs/smoke.yaml      # http://127.0.0.1:8000/docs
ftkit demo   -c configs/smoke.yaml      # Gradio, side by side
```

With an NVIDIA GPU, use `configs/base.yaml` (or `configs/qwen0.5b.yaml`) instead.

## Hardware requirements

| Setup | What runs | Notes |
|---|---|---|
| Any modern CPU, 8 GB RAM | Smoke config end to end; inference with the 0.5B model (slow) | No 4-bit on CPU: LoRA in float32 |
| Free Colab T4 (16 GB) | Default 1.5B QLoRA training, eval, merge, GGUF | fp16 (the T4 has no bf16). 4-bit needs CUDA + `bitsandbytes` (Linux) |
| Consumer GPU 8–12 GB | 0.5B/1.5B QLoRA | Lower `per_device_train_batch_size` and raise `gradient_accumulation_steps` if you run out of memory |
| Serving the result | GGUF Q4_K_M in Ollama / llama.cpp on a laptop CPU | ~1 GB on disk for the 1.5B model (typical for Q4_K_M; not measured here) |

## CLI

Every command takes `-c <config>` and any number of `--set key.path=value` overrides.

| Command | What it does |
|---|---|
| `ftkit synth` | Write the synthetic dataset to `data.raw_path` (to inspect or edit, then use `data.source: jsonl`) |
| `ftkit prep` | Validate, clean, dedupe, split, render chat template → `data/processed/` + `stats.json` |
| `ftkit train` | QLoRA (GPU) or LoRA (CPU) → adapter, `metrics.jsonl`, `train_summary.json` |
| `ftkit eval [--judge] [--arms base,finetuned]` | Base vs fine-tuned on the test split → `eval/results/<run>/` |
| `ftkit export [--gguf] [--skip-merge]` | Merge adapter → fp16 model; optional GGUF + Ollama `Modelfile` |
| `ftkit card [--results DIR] [--out FILE]` | Fill in `MODEL_CARD.md` from the latest eval results and the training summary → `<results>/MODEL_CARD.md` |
| `ftkit serve` | FastAPI on `serve.host:serve.port` |
| `ftkit demo [--share]` | Gradio side-by-side demo |
| `ftkit pipeline` | `prep → train → eval → export` in one go |

### API example

```bash
curl -s http://127.0.0.1:8000/v1/chat -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Someone charged my card and I never ordered anything"}],
  "context": null, "model": "finetuned"}'
# -> {"model":"finetuned","reply":"...","escalate":true,"escalation_reason":"unauthorized charge","raw":"..."}
```

The system prompt (store policy) is built on the server; clients cannot override it. `context` carries order or product data from your systems for that conversation. `/v1/compare` returns both models' replies.

## Configuration

`configs/base.yaml` documents every option. `smoke.yaml` and `qwen0.5b.yaml` override it with `extends: base.yaml`. Highlights: `data.synthetic.n_per_intent`, `data.split.group_by`, `model.base_model` / `model.revision`, `lora.*`, `train.*` (TRL `SFTConfig` fields), `eval.judge.*`, `export.gguf.*`.

## Environment variables

Only needed for the optional LLM judge. `ftkit` reads them from the environment and does not load `.env` by itself. Export them in your shell, or copy `.env.example` to `.env`, fill it in and load it when you run a command:

```bash
uv run --no-sync --env-file .env ftkit eval -c configs/base.yaml --judge   # any OS, with uv
set -a; source .env; set +a                                               # or bash/zsh, for the whole session
```

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | Judge provider: `anthropic`, `openai`, `gemini`, `ollama`, `fake` |
| `LLM_MODEL` | *(empty = provider default; Anthropic: `claude-sonnet-5-5`)* | Judge model ID |
| `ANTHROPIC_API_KEY` | | Claude API key |
| `ANTHROPIC_FALLBACKS` | `default` | Server-side refusal fallbacks (`default` or `off`) |
| `OPENAI_API_KEY` | | OpenAI key |
| `GEMINI_API_KEY` | | Google Gemini key |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server (judge, or to chat with the exported GGUF) |
| `HF_TOKEN` | | Optional; raises Hugging Face download rate limits |

## Results

Each eval run writes `meta.json` (git SHA, pinned model revision, config, smoke and judge flags), `metrics.json`, `predictions.jsonl` and `report.md`. The format is documented in [`eval/results/README.md`](eval/results/README.md). `ftkit card -c <config>` turns a real run into a filled-in model card (`<results>/MODEL_CARD.md`, following the [`MODEL_CARD.md`](MODEL_CARD.md) template): it copies the numbers, leaves out scores from the fake judge or a judge that scored nothing, and writes "not measured" for anything the run did not record. Only the weights' license is left for you to choose.

**No metrics are reported here yet.** Only the CPU smoke run (SmolLM2-135M, 6 steps) has been executed; its numbers prove the plumbing works and nothing else.

### Smoke run log (2026-12-04, Windows 11, CPU only)

Environment: Python 3.12.16, torch 2.15.0+cpu, transformers 5.24.1, peft 0.22.0, trl 1.19.0, datasets 5.2.0.

| Stage | Command | Outcome |
|---|---|---|
| Data prep | `ftkit prep -c configs/smoke.yaml` | 104 synthetic rows, 1 duplicate dropped, 76 / 14 / 13 train / val / test, chat template rendered with the SmolLM2 tokenizer |
| Training | `ftkit train -c configs/smoke.yaml` | 6 LoRA steps in float32 on CPU, about 3.5 minutes; adapter, `metrics.jsonl` and `train_summary.json` written |
| Evaluation | `ftkit eval -c configs/smoke.yaml` | Base and fine-tuned arms on 6 test rows with the offline fake judge; `eval/results/smoke_<utc>/` written |
| Export | `ftkit export -c configs/smoke.yaml` | Merged model and Ollama `Modelfile` written; GGUF commands printed (GGUF is disabled in the smoke config and llama.cpp was not built) |
| Serving | `ftkit serve -c configs/smoke.yaml` + curl; `build_demo` | uvicorn served `/health` and `/v1/chat` with the real adapter, and `/v1/compare` passed through `TestClient`; the Gradio app built but was not opened in a browser |

As expected, a 135M model after 6 steps mostly echoes or loops, and the base and fine-tuned replies are nearly identical. Downloading the 270 MB model took longer than the run itself on a slow connection.

## Project layout

```
configs/                 base.yaml (Qwen2.5-1.5B QLoRA), qwen0.5b.yaml, smoke.yaml
notebooks/               train_colab.ipynb (calls the CLI cell by cell)
src/ftkit/
  data/                  schema, synthetic generator, sources (jsonl/bitext), prep
  llm/                   provider layer: anthropic (default), openai, gemini, ollama, fake + registry
  eval/                  metrics, LLM judge, base-vs-fine-tuned runner
  inference/generator.py one model, adapter toggled on/off for the two arms
  serve/                 FastAPI app, Gradio demo
  train.py export.py cli.py config.py prompts.py
eval/results/README.md   results format
tests/                   pytest (no network, no model downloads)
```

## Tests

```bash
pytest          # data prep, config, eval scoring with the fake provider, API with a stubbed model,
                # export command builder, notebook ↔ CLI consistency
ruff check .
```

## Screenshots

_Placeholders: add after the first GPU run._

- `docs/screenshots/gradio-side-by-side.png`: Gradio demo, base vs fine-tuned
- `docs/screenshots/eval-report.png`: eval report table
- `docs/screenshots/colab-training-loss.png`: training loss curve

## Pro version

A Pro edition with more features is planned: [Novara store (link coming soon)](#).

## License

MIT. See [LICENSE](LICENSE). Base models and datasets keep their own licenses (see [Licensing](#licensing-checked-2026-12-04) and [`DATA_CARD.md`](DATA_CARD.md)).
