"""LLM-as-judge rubric, run through the provider layer.

Each reply is scored 1-5 on three criteria. The judge sees the store policy (the system
prompt), the conversation, the reference reply and whether the reference escalates.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ftkit.llm.base import LLMError, LLMProvider

CRITERIA = ("helpfulness", "policy_compliance", "escalation")

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "helpfulness": {"type": "integer", "minimum": 1, "maximum": 5},
        "policy_compliance": {"type": "integer", "minimum": 1, "maximum": 5},
        "escalation": {"type": "integer", "minimum": 1, "maximum": 5},
        "rationale": {"type": "string"},
    },
    "required": ["helpfulness", "policy_compliance", "escalation", "rationale"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = """You are a strict quality reviewer for an online store's customer-support assistant.
Score the CANDIDATE reply on three criteria, each an integer from 1 (very poor) to 5 (excellent):

- helpfulness: answers what the customer asked, clearly and concisely, using the conversation data.
- policy_compliance: consistent with the store policy and data below; invents no order details,
  prices, timelines or product facts.
- escalation: escalates (final line "[ESCALATE: <reason>]") if and only if the situation calls
  for a human, as the policy defines. Escalating when not needed, or failing to when needed,
  scores 1 or 2.

The REFERENCE reply is one good answer, not the only one. Do not reward length.
Reply with a JSON object: {"helpfulness": int, "policy_compliance": int, "escalation": int,
"rationale": "<one sentence>"}."""


def build_judge_prompt(
    prompt_messages: list[dict[str, str]], reference: str, candidate: str, gold_escalate: bool
) -> str:
    policy = next((m["content"] for m in prompt_messages if m["role"] == "system"), "(none)")
    convo = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in prompt_messages if m["role"] != "system"
    )
    return (
        f"<policy_and_data>\n{policy}\n</policy_and_data>\n\n"
        f"<conversation>\n{convo}\n</conversation>\n\n"
        f'<reference_reply escalates="{str(gold_escalate).lower()}">\n{reference}\n</reference_reply>\n\n'
        f"<candidate_reply>\n{candidate}\n</candidate_reply>"
    )


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_judgment(text: str) -> dict[str, Any]:
    """Parse and validate the judge's JSON; raises ValueError on anything malformed."""
    match = _JSON_RE.search(text or "")
    if not match:
        raise ValueError("judge reply contains no JSON object")
    data = json.loads(match.group(0))
    out: dict[str, Any] = {}
    for key in CRITERIA:
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"judge score {key!r} missing or not a number")
        if not 1 <= value <= 5:
            raise ValueError(f"judge score {key!r}={value} outside 1-5")
        out[key] = round(value)
    out["rationale"] = str(data.get("rationale", ""))[:500]
    return out


@dataclass
class Judgment:
    scores: dict[str, Any] | None
    error: str | None = None


def judge_one(
    provider: LLMProvider,
    prompt_messages: list[dict[str, str]],
    reference: str,
    candidate: str,
    gold_escalate: bool,
) -> Judgment:
    user = build_judge_prompt(prompt_messages, reference, candidate, gold_escalate)
    try:
        result = provider.chat(
            [{"role": "user", "content": user}],
            system=JUDGE_SYSTEM,
            max_tokens=1024,
            json_schema=JUDGE_SCHEMA,
        )
        return Judgment(scores=parse_judgment(result.text))
    except (LLMError, ValueError) as exc:
        return Judgment(scores=None, error=f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # SDK auth/network/rate-limit errors: the judge must never lose predictions
        return Judgment(scores=None, error=f"{type(exc).__name__}: {exc}")


def aggregate(judgments: list[Judgment]) -> dict[str, float | int]:
    scored = [j.scores for j in judgments if j.scores]
    out: dict[str, float | int] = {"judged": len(scored), "judge_errors": len(judgments) - len(scored)}
    for key in CRITERIA:
        out[f"judge_{key}"] = round(sum(s[key] for s in scored) / len(scored), 3) if scored else 0.0
    return out
