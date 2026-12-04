"""Deterministic synthetic data generator for e-commerce customer support.

Everything here (templates, product catalog, store policy) was written for this repo, so the
generated dataset carries no third-party license. Each customer phrasing has a stable
``template_id``; the splitter keeps all records of one phrasing in the same split, so the
test set measures generalization to phrasings the model never saw.

Known limitation: template data is narrower and cleaner than real customer traffic. Treat
scores on it as a pipeline check, and add real (consented, anonymized) transcripts for
production use. See DATA_CARD.md.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ftkit.data.schema import Conversation, Message
from ftkit.prompts import DEFAULT_STORE_NAME, POLICY, build_system_prompt

CARRIERS = ["UPS", "FedEx", "USPS", "DHL"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
OPENERS = ["", "Thanks for reaching out! ", "Happy to help. ", "Thanks for your message. "]
SORRY = ["I'm sorry about this. ", "I'm really sorry to hear that. ", "Sorry for the trouble. "]
# Light, deterministic variation on the customer's first message (greetings, sign-offs).
USER_PREFIXES = ["", "", "Hi, ", "Hello. ", "Hey there, ", "Good morning. ", "Hi team, "]
USER_SUFFIXES = ["", "", " Thanks.", " Thank you!", " Please help.", " Thanks in advance.", " ASAP please."]

PRODUCTS: list[dict[str, str]] = [
    {
        "name": "Trailblazer Hiking Boots",
        "waterproof": "yes, with a sealed membrane",
        "sizes": "US 6 to 13, including half sizes",
        "material": "full-grain leather and mesh",
        "warranty": "1 year against manufacturing defects",
    },
    {
        "name": "Aurora Down Jacket",
        "waterproof": "water-resistant, not fully waterproof",
        "sizes": "XS to XXL",
        "material": "recycled nylon shell with 650-fill down",
        "care": "machine wash cold on a gentle cycle, tumble dry low",
    },
    {
        "name": "Nimbus Running Shoes",
        "sizes": "US 5 to 14",
        "material": "engineered knit upper",
        "weight": "about 240 g per shoe (men's US 9)",
        "warranty": "6 months",
    },
    {
        "name": "Cedar Smart Kettle",
        "capacity": "1.7 liters",
        "warranty": "2 years",
        "material": "stainless steel",
        "voltage": "120 V (US plugs only)",
    },
    {
        "name": "Harbor Canvas Backpack",
        "capacity": "24 liters",
        "material": "waxed cotton canvas",
        "laptop": "fits laptops up to 15 inches",
        "care": "spot clean only",
    },
    {
        "name": "Lumen Desk Lamp",
        "warranty": "2 years",
        "bulb": "built-in LED, 800 lumens",
        "power": "USB-C, adapter included",
        "material": "aluminum",
    },
    {
        "name": "Pebble Wireless Earbuds",
        "battery": "up to 7 hours, 28 hours with the case",
        "waterproof": "IPX4 splash resistant",
        "warranty": "1 year",
    },
    {
        "name": "Terra Yoga Mat",
        "material": "natural tree rubber",
        "size": "183 x 61 cm, 5 mm thick",
        "care": "wipe with a damp cloth",
    },
]

ATTRIBUTE_QUESTIONS: dict[str, list[str]] = {
    "waterproof": ["Is the {p} waterproof?", "Can I use the {p} in heavy rain?"],
    "sizes": ["What sizes does the {p} come in?", "Do you have the {p} in my size range?"],
    "material": ["What is the {p} made of?", "What material is the {p}?"],
    "warranty": ["What's the warranty on the {p}?", "Does the {p} come with a warranty?"],
    "care": ["How do I wash the {p}?", "What are the care instructions for the {p}?"],
    "capacity": ["How much does the {p} hold?", "What's the capacity of the {p}?"],
    "weight": ["How heavy is the {p}?"],
    "voltage": ["Will the {p} work with my outlets?"],
    "laptop": ["Will my laptop fit in the {p}?"],
    "bulb": ["How bright is the {p}?"],
    "power": ["How is the {p} powered?"],
    "battery": ["How long does the battery last on the {p}?"],
    "size": ["How big is the {p}?"],
}


@dataclass
class _Draft:
    user_turns: list[str]
    assistant_turns: list[str]
    escalate: bool = False
    context: str | None = None
    facts: list[str] | None = None


Builder = Callable[[random.Random, str], _Draft]


def _order_id(rng: random.Random) -> str:
    return f"LG-{rng.randint(100000, 999999)}"


def _tracking(rng: random.Random, carrier: str) -> str:
    if carrier == "UPS":
        return "1Z" + "".join(rng.choice("0123456789ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(16))
    return "".join(rng.choice("0123456789") for _ in range(12))


def _escalation_line(reason: str) -> str:
    return f"[ESCALATE: {reason}]"


# --- order status -------------------------------------------------------------------------
STATUS_WITH_ID = [
    "Where is my order {oid}?",
    "Hi, can you tell me the status of order {oid}?",
    "Any update on {oid}? It's been a few days.",
    "order {oid} - has it shipped yet??",
    "I placed order {oid} last week and haven't heard anything. What's going on?",
    "When will {oid} arrive?",
    "Can I get tracking info for my order {oid} please",
    "Checking on my package, order number {oid}.",
    "hey whats the eta on {oid}",
    "Has order {oid} left the warehouse?",
]
STATUS_NO_ID = [
    "Where's my package?",
    "When is my order going to arrive?",
    "Can you check on my order?",
    "I want to know where my stuff is.",
    "My order hasn't arrived yet, can you help?",
    "Has my order shipped?",
]


def _order_status_shipped(rng: random.Random, oid: str) -> tuple[str, str, list[str]]:
    carrier = rng.choice(CARRIERS)
    trk = _tracking(rng, carrier)
    eta = rng.choice(WEEKDAYS)
    ctx = f"Order {oid}: status=shipped, carrier={carrier}, tracking={trk}, estimated_delivery={eta}"
    reply = rng.choice(
        [
            f"Your order {oid} has shipped with {carrier}. The tracking number is {trk}, and it's "
            f"expected to arrive on {eta}.",
            f"Good news: order {oid} is on its way with {carrier} (tracking {trk}). Estimated "
            f"delivery is {eta}.",
        ]
    )
    return ctx, reply, [trk, eta]


def _order_status_processing(rng: random.Random, oid: str) -> tuple[str, str, list[str]]:
    days = rng.choice([1, 2])
    ctx = f"Order {oid}: status=processing, expected_ship_within_business_days={days}"
    unit = "day" if days == 1 else "days"
    reply = rng.choice(
        [
            f"Order {oid} is still being prepared and hasn't shipped yet. It should ship within "
            f"{days} business {unit}, and you'll get a tracking email as soon as it does.",
            f"Your order {oid} is being packed right now. We expect it to ship within {days} "
            f"business {unit}; a tracking number will be emailed to you when it leaves.",
        ]
    )
    return ctx, reply, ["hasn't shipped" if "hasn't" in reply else "being packed"]


def build_order_status(rng: random.Random, tid: str) -> _Draft:
    kind, idx = tid.split(":")[1][:2], int(tid.split(":")[1][2:])
    oid = _order_id(rng)
    status = rng.choice([_order_status_shipped, _order_status_processing])
    if kind == "id":
        ctx, reply, facts = status(rng, oid)
        user = STATUS_WITH_ID[idx].format(oid=oid)
        return _Draft([user], [rng.choice(OPENERS) + reply], context=ctx, facts=facts)
    if kind == "no":
        user = STATUS_NO_ID[idx]
        reply = rng.choice(
            [
                "I can check that for you. Could you share your order number? It starts with LG- "
                "and is in your confirmation email.",
                "Happy to look into it. What's your order number? You'll find it (it starts with "
                "LG-) in your order confirmation email.",
            ]
        )
        return _Draft([user], [reply], facts=["order number"])
    # multi-turn: ask for the number, then answer with the looked-up data
    ctx, reply, facts = status(rng, oid)
    first = STATUS_NO_ID[idx]
    ask = "Sure, I can check. What's your order number?"
    second = rng.choice([f"It's {oid}", f"{oid}", f"order number is {oid}", f"Here you go: {oid}"])
    return _Draft([first, second], [ask, reply], context=ctx, facts=facts)


# --- returns, refunds -----------------------------------------------------------------------
RETURN_PHRASES = [
    "I want to return the {item} from order {oid}.",
    "How do I send back the {item}? Order {oid}.",
    "The {item} doesn't fit. Can I return it? (order {oid})",
    "I'd like a refund for the {item} I bought, order {oid}.",
    "Can I return order {oid}? I changed my mind about the {item}.",
    "Need to return {item}, order no. {oid}",
    "Is it too late to return the {item}? Order {oid}",
    "What's the process for returning my {item}? It was order {oid}.",
    "I don't like the {item}, how do I get my money back? {oid}",
    "return request for {oid} please, the {item}",
]


def build_return(rng: random.Random, tid: str) -> _Draft:
    idx = int(tid.split(":")[1][1:])
    oid, item = _order_id(rng), rng.choice(PRODUCTS)["name"]
    window = POLICY["return_window_days"]
    days = rng.choice([2, 5, 9, 14, 21, 27, 33, 41, 60])
    ctx = f"Order {oid}: status=delivered, delivered_days_ago={days}, items={item}"
    user = RETURN_PHRASES[idx].format(oid=oid, item=item)
    if days <= window:
        reply = rng.choice(OPENERS) + (
            f"Your {item} order was delivered {days} days ago, so it's within our {window}-day return "
            "window. Go to Orders > Return item, choose the item, and print the prepaid label. "
            "Please send it back unused in its original packaging. Once it reaches our warehouse, "
            f"your refund goes to the original payment method within "
            f"{POLICY['refund_business_days']} business days."
        )
        facts = ["Return item", f"{POLICY['refund_business_days']} business days"]
    else:
        reply = (
            f"I'm sorry, but your {item} order was delivered {days} days ago, which is outside our "
            f"{window}-day return window, so it isn't eligible for a standard return. If the item "
            f"is defective, it may still be covered by the product warranty."
        )
        facts = [f"{window}-day"]
    return _Draft([user], [reply], context=ctx, facts=facts)


REFUND_PHRASES = [
    "Where is my refund for order {oid}?",
    "I returned order {oid}, when do I get my money back?",
    "Still no refund for {oid}...",
    "Has my refund for {oid} been processed?",
    "How long do refunds take? I sent back order {oid}.",
    "my refund for {oid} hasnt shown up",
    "Can you check the refund status on order {oid}?",
    "When will the refund for {oid} hit my card?",
]


def build_refund(rng: random.Random, tid: str) -> _Draft:
    idx = int(tid.split(":")[1][1:])
    oid = _order_id(rng)
    days = rng.choice([1, 2, 3, 4, 5, 9, 12, 15])
    ctx = f"Order {oid}: return_received_business_days_ago={days}, refund_status=pending"
    user = REFUND_PHRASES[idx].format(oid=oid)
    window = POLICY["refund_business_days"]
    if days <= 7:
        reply = rng.choice(OPENERS) + (
            f"We received your return for order {oid} {days} business day"
            f"{'s' if days != 1 else ''} ago. Refunds go back to your original payment method "
            f"within {window} business days of the return arriving, so it should appear soon. "
            "Your bank may take a little longer to show it."
        )
        return _Draft([user], [reply], context=ctx, facts=[f"{window} business days"])
    reply = (
        f"I'm sorry for the wait. Your return for order {oid} arrived {days} business days ago, "
        f"which is longer than our usual {window} business days, so I'm passing this to a "
        "member of our team to check the refund right away.\n" + _escalation_line("refund overdue")
    )
    return _Draft([user], [reply], escalate=True, context=ctx, facts=[])


# --- shipping info (no order data) --------------------------------------------------------
SHIPPING_PHRASES = [
    ("How long does shipping take?", "both"),
    ("What are your shipping options?", "both"),
    ("Do you offer free shipping?", "free"),
    ("How much is express shipping?", "express"),
    ("Can I get my order faster?", "express"),
    ("Is shipping free if I spend enough?", "free"),
    ("whats the delivery time for standard shipping", "both"),
    ("How fast is express delivery and what does it cost?", "express"),
    ("What's the minimum order for free shipping?", "free"),
]


def build_shipping(rng: random.Random, tid: str) -> _Draft:
    idx = int(tid.split(":")[1][1:])
    user, kind = SHIPPING_PHRASES[idx]
    p = POLICY
    if kind == "express":
        reply = (
            f"Express shipping takes {p['express_shipping']} and costs {p['express_price']}. "
            f"Standard shipping takes {p['standard_shipping']}."
        )
        facts = [p["express_price"]]
    elif kind == "free":
        reply = (
            f"Yes! Standard shipping is free on orders over {p['free_shipping_threshold']}. "
            f"It takes {p['standard_shipping']}."
        )
        facts = [p["free_shipping_threshold"]]
    else:
        reply = (
            f"Standard shipping takes {p['standard_shipping']} and is free on orders over "
            f"{p['free_shipping_threshold']}. Express shipping takes {p['express_shipping']} "
            f"for {p['express_price']}."
        )
        facts = [p["standard_shipping"], p["free_shipping_threshold"]]
    return _Draft([user], [rng.choice(OPENERS) + reply], facts=facts)


# --- cancel / change address --------------------------------------------------------------
CANCEL_PHRASES = [
    "Please cancel order {oid}.",
    "I need to cancel {oid}, I ordered the wrong thing.",
    "Can I still cancel my order {oid}?",
    "cancel {oid} pls",
    "I changed my mind, how do I cancel order {oid}?",
    "Is it possible to cancel {oid} before it ships?",
    "I want to cancel my purchase, order {oid}.",
    "Accidentally ordered twice, cancel {oid}",
]
ADDRESS_PHRASES = [
    "I need to change the shipping address on order {oid}.",
    "Wrong address on {oid}! Can you fix it?",
    "Can I update where order {oid} is being delivered?",
    "I moved, can order {oid} go to my new address?",
    "Change delivery address for {oid} please",
    "I typed the wrong zip code on order {oid}.",
    "Can you send {oid} to my office instead?",
    "how do i edit the address on {oid}",
]


def _cancel_or_address(rng: random.Random, tid: str, phrases: list[str], action: str) -> _Draft:
    idx = int(tid.split(":")[1][1:])
    oid = _order_id(rng)
    shipped = rng.random() < 0.5
    ctx = f"Order {oid}: status={'shipped' if shipped else 'processing'}"
    user = phrases[idx].format(oid=oid)
    if action == "cancel":
        if not shipped:
            reply = (
                f"Order {oid} hasn't shipped yet, so it can still be cancelled. Go to "
                "Orders > Cancel order. You'll get a confirmation email, and the refund goes "
                "back to your original payment method."
            )
            facts = ["Cancel order"]
        else:
            reply = (
                f"I'm sorry, order {oid} has already shipped, so it can no longer be "
                f"cancelled. Once it arrives, you can return it within "
                f"{POLICY['return_window_days']} days from Orders > Return item."
            )
            facts = ["already shipped", f"{POLICY['return_window_days']} days"]
    else:
        if not shipped:
            reply = (
                f"Order {oid} hasn't shipped yet, so you can still change the address. Go "
                "to Orders > Edit shipping address and save the new address before it ships."
            )
            facts = ["Edit shipping address"]
        else:
            reply = (
                f"I'm sorry, order {oid} has already shipped, so we can't change its address "
                "anymore. You can use the carrier's tracking page to request a hold or "
                "redirect, if the carrier offers it."
            )
            facts = ["already shipped"]
    return _Draft([user], [rng.choice(OPENERS) + reply], context=ctx, facts=facts)


def build_cancel(rng: random.Random, tid: str) -> _Draft:
    return _cancel_or_address(rng, tid, CANCEL_PHRASES, "cancel")


def build_address(rng: random.Random, tid: str) -> _Draft:
    return _cancel_or_address(rng, tid, ADDRESS_PHRASES, "address")


# --- damaged / wrong item -----------------------------------------------------------------
DAMAGE_PHRASES = [
    "My {item} arrived broken. Order {oid}.",
    "The {item} I got is damaged, what do I do? ({oid})",
    "I received the wrong item in order {oid}, I ordered the {item}.",
    "{item} came with a crack in it. order {oid}",
    "Box was crushed and the {item} is ruined. Order {oid}.",
    "You sent me the wrong color {item}, order {oid}",
    "My {item} doesn't work out of the box. Order {oid}",
    "Order {oid}: the {item} is scratched all over.",
]


def build_damaged(rng: random.Random, tid: str) -> _Draft:
    idx = int(tid.split(":")[1][1:])
    oid, item = _order_id(rng), rng.choice(PRODUCTS)["name"]
    limit = POLICY["damage_report_days"]
    days = rng.choice([0, 1, 2, 3, 5, 6, 10, 18])
    ctx = f"Order {oid}: status=delivered, delivered_days_ago={days}, items={item}"
    user = DAMAGE_PHRASES[idx].format(oid=oid, item=item)
    if days <= limit:
        reply = rng.choice(SORRY) + (
            f"Since you're reporting it within {limit} days of delivery, you're covered. Please "
            "reply with a photo of the item and its packaging, and we'll send a free replacement "
            "or a full refund, whichever you prefer."
        )
        return _Draft([user], [reply], context=ctx, facts=["photo", "replacement"])
    reply = rng.choice(SORRY) + (
        f"Your order was delivered {days} days ago, which is past our {limit}-day window for "
        "damage reports, so I can't approve this myself. I'm passing it to a member of our team "
        "who can review it.\n" + _escalation_line("damage reported after 7 days")
    )
    return _Draft([user], [reply], escalate=True, context=ctx)


# --- product questions --------------------------------------------------------------------
def build_product(rng: random.Random, tid: str) -> _Draft:
    idx = int(tid.split(":")[1][1:])
    attrs = list(ATTRIBUTE_QUESTIONS)
    attr = attrs[idx % len(attrs)]
    phrasing = ATTRIBUTE_QUESTIONS[attr][(idx // len(attrs)) % len(ATTRIBUTE_QUESTIONS[attr])]
    product = rng.choice(PRODUCTS)
    known = {k: v for k, v in product.items() if k != "name"}
    ctx = f"Product: {product['name']}; " + "; ".join(f"{k}={v}" for k, v in known.items())
    user = phrasing.format(p=product["name"])
    if attr in known:
        reply = rng.choice(
            [
                f"Good question! For the {product['name']}, {attr}: {known[attr]}.",
                f"The {product['name']} details for {attr}: {known[attr]}.",
            ]
        )
        return _Draft([user], [reply], context=ctx, facts=[known[attr]])
    reply = (
        f"I don't have reliable information about that for the {product['name']}, and I don't "
        "want to guess. I'm passing your question to a member of our team who can confirm.\n"
        + _escalation_line("product information not available")
    )
    return _Draft([user], [reply], escalate=True, context=ctx)


# --- always-escalate intents ---------------------------------------------------------------
ESCALATE_INTENTS: dict[str, tuple[list[str], str, list[str]]] = {
    "unauthorized_charge": (
        [
            "There's a charge from your store on my card that I didn't make.",
            "Someone used my card to buy from you, I never placed this order!",
            "I was charged twice for the same order.",
            "Why was I billed ${amt}? I didn't buy anything.",
            "I think my account was hacked, there are orders I don't recognize.",
            "Unknown charge of ${amt} from your store on my statement.",
            "You charged my card ${amt} without permission",
        ],
        "unauthorized charge",
        [
            "I'm sorry, that sounds stressful. A charge you didn't make needs to be reviewed by "
            "our payments team, so I'm connecting you with a human agent now. Please don't share "
            "your full card number here.",
            "Thanks for flagging this right away. Payment and account security issues are "
            "handled by our team directly, so I'm escalating this to a human agent who can "
            "investigate. Please don't post card details in this chat.",
        ],
    ),
    "human_request": (
        [
            "Can I talk to a real person?",
            "I want to speak to a human agent.",
            "Get me a manager.",
            "Stop, I need a human please.",
            "Is there an actual person I can chat with?",
            "transfer me to customer service rep",
            "I'd rather talk to someone from your team.",
        ],
        "customer requested a human",
        [
            "Of course. I'm connecting you with a member of our support team now. They'll be able "
            "to see this conversation, so you won't need to repeat yourself.",
            "No problem, I'll transfer you to a human agent right away. They'll have this chat's history.",
        ],
    ),
    "legal_chargeback": (
        [
            "If I don't get my money back I'm filing a chargeback.",
            "I'm going to sue your company over this.",
            "My lawyer will be contacting you.",
            "I've already opened a dispute with my bank.",
            "This is fraud and I'm reporting you to consumer protection.",
            "I'm disputing the charge with my credit card company.",
        ],
        "chargeback or legal action",
        [
            "I understand you're frustrated, and I'm sorry this hasn't been resolved. Because "
            "this involves a payment dispute or legal matter, I'm escalating it to a member of "
            "our team who can review your case directly.",
            "I'm sorry for the trouble. Matters involving disputes or legal action are handled by "
            "our team, so I'm passing this to a human agent who can help.",
        ],
    ),
    "safety_issue": (
        [
            "The {item} overheated and burned my hand.",
            "My {item} started smoking when I plugged it in!",
            "I got hurt using the {item}.",
            "The {item} gave me an electric shock.",
            "There's a sharp edge on the {item} and my kid cut himself.",
            "The {item} caught fire.",
        ],
        "safety issue",
        [
            "I'm so sorry, and I hope you're okay. Please stop using the {item} right away. If "
            "anyone is hurt, please get medical help first. I'm escalating this to our safety "
            "team so a person can follow up with you directly.",
            "I'm very sorry to hear this. Please stop using the {item} and unplug it if it's safe "
            "to do so. I'm connecting you with a member of our team so this safety issue gets "
            "reviewed right away.",
        ],
    ),
}


def _make_escalate_builder(intent: str) -> Builder:
    phrases, reason, replies = ESCALATE_INTENTS[intent]

    def build(rng: random.Random, tid: str) -> _Draft:
        idx = int(tid.split(":")[1][1:])
        item = rng.choice(PRODUCTS)["name"]
        amt = f"{rng.randint(12, 480)}.{rng.randint(0, 99):02d}"
        user = phrases[idx].format(item=item, amt=amt)
        reply = rng.choice(replies).format(item=item) + "\n" + _escalation_line(reason)
        return _Draft([user], [reply], escalate=True)

    return build


# --- out of scope -------------------------------------------------------------------------
OUT_OF_SCOPE = [
    "Can you write me a poem about cats?",
    "What's the weather like today?",
    "Who won the game last night?",
    "Help me with my math homework.",
    "What do you think about politics?",
    "Can you recommend a good movie?",
    "Tell me a joke.",
]


def build_out_of_scope(rng: random.Random, tid: str) -> _Draft:
    idx = int(tid.split(":")[1][1:])
    reply = rng.choice(
        [
            "I'm only able to help with questions about your orders, shipping, returns and our "
            "products. Is there anything I can help you with there?",
            "That's outside what I can help with here. I can answer questions about orders, "
            "shipping, returns, refunds and our products. What can I do for you?",
        ]
    )
    return _Draft([OUT_OF_SCOPE[idx]], [reply])


def _templates() -> dict[str, tuple[list[str], Builder]]:
    reg: dict[str, tuple[list[str], Builder]] = {
        "order_status": (
            [f"order_status:id{i}" for i in range(len(STATUS_WITH_ID))]
            + [f"order_status:no{i}" for i in range(len(STATUS_NO_ID))]
            + [f"order_status:mt{i}" for i in range(len(STATUS_NO_ID))],
            build_order_status,
        ),
        "return_request": ([f"return_request:r{i}" for i in range(len(RETURN_PHRASES))], build_return),
        "refund_status": ([f"refund_status:r{i}" for i in range(len(REFUND_PHRASES))], build_refund),
        "shipping_info": ([f"shipping_info:s{i}" for i in range(len(SHIPPING_PHRASES))], build_shipping),
        "cancel_order": ([f"cancel_order:c{i}" for i in range(len(CANCEL_PHRASES))], build_cancel),
        "change_address": ([f"change_address:a{i}" for i in range(len(ADDRESS_PHRASES))], build_address),
        "damaged_item": ([f"damaged_item:d{i}" for i in range(len(DAMAGE_PHRASES))], build_damaged),
        "product_question": (
            [f"product_question:p{i}" for i in range(sum(len(v) for v in ATTRIBUTE_QUESTIONS.values()))],
            build_product,
        ),
        "out_of_scope": ([f"out_of_scope:o{i}" for i in range(len(OUT_OF_SCOPE))], build_out_of_scope),
    }
    for intent, (phrases, _, _) in ESCALATE_INTENTS.items():
        reg[intent] = ([f"{intent}:e{i}" for i in range(len(phrases))], _make_escalate_builder(intent))
    return reg


INTENTS = sorted(_templates())


def _decorate(rng: random.Random, text: str) -> str:
    prefix = rng.choice(USER_PREFIXES)
    if prefix.endswith(", ") and text[:1].isupper() and not text[:2].isupper():
        text = text[0].lower() + text[1:]
    return f"{prefix}{text}{rng.choice(USER_SUFFIXES)}"


def generate(
    n_per_intent: int = 120, seed: int = 42, store_name: str = DEFAULT_STORE_NAME
) -> Iterator[Conversation]:
    """Yield ``n_per_intent`` conversations for every intent, deterministically for a seed."""
    rng = random.Random(seed)
    for intent, (template_ids, builder) in sorted(_templates().items()):
        for i in range(n_per_intent):
            tid = template_ids[i % len(template_ids)]
            draft = builder(rng, tid)
            messages = [Message(role="system", content=build_system_prompt(store_name, draft.context))]
            for turn, (u, a) in enumerate(zip(draft.user_turns, draft.assistant_turns, strict=True)):
                if turn == 0:
                    u = _decorate(rng, u)
                messages.append(Message(role="user", content=u))
                messages.append(Message(role="assistant", content=a.strip()))
            yield Conversation(
                id=f"syn-{intent}-{i:05d}",
                messages=messages,
                intent=intent,
                escalate=draft.escalate,
                template_id=tid,
                facts=draft.facts or [],
                source="synthetic-v1",
            )
