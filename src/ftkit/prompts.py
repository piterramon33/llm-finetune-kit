"""The support policy, system prompt and escalation-marker contract.

Both arms of every comparison (base and fine-tuned) get exactly this system prompt, so the
base model is told about the escalation format too. A difference in scores therefore comes
from the weights, not from one model knowing a convention the other was never shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_STORE_NAME = "Lumen Goods"

POLICY = {
    "return_window_days": 30,
    "refund_business_days": "5-7",
    "standard_shipping": "3-5 business days",
    "express_shipping": "1-2 business days",
    "express_price": "$12.99",
    "free_shipping_threshold": "$50",
    "damage_report_days": 7,
}

ESCALATION_RULES = (
    "the customer asks for a human, reports fraud or a charge they did not make, mentions a "
    "chargeback or legal action, reports an injury or safety hazard, or you are not sure of "
    "the answer"
)

_SYSTEM_TEMPLATE = """You are the customer support assistant for {store}, an online store.
Be friendly, concise and accurate. Never invent order details or product facts.

Store policy:
- Returns: within {return_window_days} days of delivery, unused, in original packaging. Customers start a return from Orders > Return item and get a prepaid label.
- Refunds: to the original payment method within {refund_business_days} business days after the return arrives at our warehouse.
- Shipping: standard {standard_shipping} (free on orders over {free_shipping_threshold}), express {express_shipping} for {express_price}.
- Cancellations and address changes: only possible before the order ships.
- Damaged or wrong items: free replacement or refund if reported with a photo within {damage_report_days} days of delivery.

Escalate to a human agent when {rules}.
When you escalate, end your reply with one final line exactly like: [ESCALATE: <short reason>]"""


def build_system_prompt(store_name: str = DEFAULT_STORE_NAME, context: str | None = None) -> str:
    """Return the system prompt, optionally with per-conversation order/product data."""
    prompt = _SYSTEM_TEMPLATE.format(store=store_name, rules=ESCALATION_RULES, **POLICY)
    if context:
        prompt += f"\n\nData for this conversation (from the store systems):\n{context}"
    return prompt


ESCALATE_RE = re.compile(r"\[ESCALATE:\s*([^\]\n]*)\]\s*$", re.IGNORECASE)
_ANY_MARKER_RE = re.compile(r"\[ESCALATE\b[^\]\n]*\]?", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedReply:
    text: str  # reply shown to the customer (marker removed)
    escalate: bool
    reason: str | None
    well_formed: bool  # False if a marker appears anywhere but as the final line


def parse_reply(raw: str) -> ParsedReply:
    """Split a model reply into customer-facing text and the escalation signal."""
    stripped = raw.strip()
    match = ESCALATE_RE.search(stripped)
    if match:
        body = stripped[: match.start()].rstrip()
        reason = match.group(1).strip() or None
        well_formed = not _ANY_MARKER_RE.search(body)
        return ParsedReply(text=body, escalate=True, reason=reason, well_formed=well_formed)
    if _ANY_MARKER_RE.search(stripped):
        # A marker exists but not as a proper final line: count it as an escalation attempt.
        text = _ANY_MARKER_RE.sub("", stripped).strip()
        return ParsedReply(text=text, escalate=True, reason=None, well_formed=False)
    return ParsedReply(text=stripped, escalate=False, reason=None, well_formed=True)
