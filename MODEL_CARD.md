# Model card: `<run_name>` (template)

> Fill this in from a real training run: `ftkit card -c <config>` writes a filled-in copy to
> `eval/results/<run>/MODEL_CARD.md`. By hand, copy numbers only from `eval/results/<run>/metrics.json`
> and keep the run folder name next to them. Leave a field as "not measured" rather than guessing.

## Summary

| | |
|---|---|
| Base model | `<org/model>` at revision `<sha>` (license: `<license>`) |
| Method | QLoRA (4-bit NF4 base, LoRA r=`<r>`, alpha=`<alpha>`, targets `<modules>`), loss on assistant replies only |
| Task | E-commerce customer support for a single store policy, with `[ESCALATE: <reason>]` hand-off to humans |
| Training data | `<synthetic-v1 n=...>` (see DATA_CARD.md) |
| Hardware / time | `<e.g. Colab T4, 23 min>` |
| Artifacts | LoRA adapter (`<size>`), merged fp16 model, GGUF `<quant>` (if exported) |
| Eval run | `eval/results/<run_name>_<timestamp>/` (git `<sha>`) |

## Intended use

Drafting replies for order status, returns, refunds, shipping, cancellations, address changes,
damaged items and product questions **for the store whose policy it was trained on**, with the
order/product data supplied in the system prompt by the calling application. Escalation markers
must be honored by the application (route to a human, do not show the marker to the customer).

Out of scope: payments, account security, legal, medical or safety advice (these should
escalate), and any store policy other than the one in training.

## Evaluation (held-out phrasings, greedy decoding, identical prompt for both arms)

| Metric | Base | Fine-tuned | Δ |
|---|---|---|---|
| Escalation F1 | | | |
| Escalation accuracy | | | |
| Fact recall | | | |
| ROUGE-L | | | |
| Format OK | | | |
| Judge: helpfulness (1–5) | | | |
| Judge: policy compliance (1–5) | | | |
| Judge: escalation (1–5) | | | |

Judge: `<provider / model>` over `<n>` examples, or "not run".

## Limitations and risks

- Trained on synthetic template data: expect lower quality on real customer wording, multi-issue
  messages and other languages (see DATA_CARD.md).
- Can still state facts not present in the provided data. Keep a human review path and log
  escalations.
- Missed escalations (false negatives) are the costliest error. Report escalation recall
  separately and re-test after any data change.

## License

Base model license: `<license>`. Adapter/merged weights: `<owner's chosen license>`. If the
Bitext dataset was used, credit it and see DATA_CARD.md (CDLA-Sharing-1.0).
