# Evaluation results format

`ftkit eval -c <config>` writes one folder per run: `eval/results/<run_name>_<UTC timestamp>/`.
Run folders are git-ignored; publish numbers only from a real run, and copy them into
`MODEL_CARD.md` together with the run folder name.

| File | Contents |
|---|---|
| `meta.json` | Provenance: `run_name`, `created_utc`, `git_sha` (`-dirty` if uncommitted changes), `smoke` flag, `base_model` + pinned `revision`, `adapter_path`, `n_examples`, `arms`, decoding settings, judge `{enabled, provider, model, max_examples, meaningful}` and the full resolved config. |
| `metrics.json` | One object per arm (`base`, `finetuned`) plus `delta_finetuned_minus_base`. |
| `predictions.jsonl` | One line per test example: `id`, `intent`, `gold_escalate`, `reference`, the reply from each arm, and per-arm judge scores (or the judge error). |
| `report.md` | Human-readable table of the headline metrics, with warnings for smoke runs and placeholder judges. |

## Metrics (per arm)

| Key | Meaning |
|---|---|
| `n` | Test examples scored. |
| `escalation_accuracy`, `escalation_precision`, `escalation_recall`, `escalation_f1` | The reply ends with `[ESCALATE: <reason>]` exactly when the reference does. "Escalate" is the positive class. |
| `fact_recall`, `fact_examples` | Share of required facts (tracking number, delivery day, policy numbers, product attribute) present in the reply, over the `fact_examples` test rows that list facts. |
| `rouge_l`, `token_f1` | Lexical overlap with the reference reply (marker removed). Rough signals only: a correct reply can be worded differently. |
| `format_ok` | Share of replies whose escalation marker, if any, is a single well-formed final line. |
| `avg_words` | Mean reply length. |
| `by_intent` | `n`, `escalation_accuracy`, `fact_recall`, `rouge_l` per intent. |
| `judge_helpfulness`, `judge_policy_compliance`, `judge_escalation` | Mean 1–5 LLM-judge scores over the first `judge.max_examples` rows (only with `--judge`). `judged` / `judge_errors` count successes and failures. |

When `meta.json` says `"meaningful": false` the judge was the offline `fake` provider and its
scores are placeholders. When it says `"smoke": true` the whole run is a pipeline check.
