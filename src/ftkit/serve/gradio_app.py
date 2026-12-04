"""Gradio demo: the same question goes to the base and the fine-tuned model side by side."""

from __future__ import annotations

from typing import Any

from ftkit.inference.generator import ChatGenerator
from ftkit.prompts import DEFAULT_STORE_NAME, build_system_prompt, parse_reply

EXAMPLES = [
    ["Can I still cancel order LG-482913?", "Order LG-482913: status=processing"],
    ["Someone charged my card $129.99 and I never ordered anything!", ""],
    [
        "Is the Aurora Down Jacket waterproof?",
        "Product: Aurora Down Jacket; waterproof=water-resistant, not fully waterproof; sizes=XS to XXL",
    ],
    [
        "I want to return the boots I got 45 days ago.",
        "Order LG-100200: status=delivered, delivered_days_ago=45, items=Trailblazer Hiking Boots",
    ],
]

Turns = list[dict[str, str]]


def format_reply(raw: str) -> str:
    """Customer-facing text plus a visible badge when the model escalates."""
    parsed = parse_reply(raw)
    if parsed.escalate:
        return f"{parsed.text}\n\n🔺 **Escalated to a human** ({parsed.reason or 'no reason given'})"
    return parsed.text


def chat_turn(
    generator: ChatGenerator, store_name: str, message: str, context: str, raw_turns: Turns, use_adapter: bool
) -> tuple[str, Turns]:
    """Run one turn for one arm. ``raw_turns`` holds unformatted model output, so the badge
    shown in the UI never leaks back into the model's context."""
    if use_adapter and not generator.has_adapter:
        raw = "(no fine-tuned adapter loaded)"
    else:
        system = {"role": "system", "content": build_system_prompt(store_name, context.strip() or None)}
        prompt = [system, *raw_turns, {"role": "user", "content": message}]
        raw = generator.generate([prompt], use_adapter=use_adapter)[0]
    turns = [*raw_turns, {"role": "user", "content": message}, {"role": "assistant", "content": raw}]
    return format_reply(raw), turns


def build_demo(generator: ChatGenerator, store_name: str = DEFAULT_STORE_NAME) -> Any:
    import gradio as gr

    def respond(message: str, context: str, view_b: Turns, view_f: Turns, raw_b: Turns, raw_f: Turns):
        if not message.strip():
            return "", view_b, view_f, raw_b, raw_f
        shown_b, raw_b = chat_turn(generator, store_name, message, context, raw_b, use_adapter=False)
        shown_f, raw_f = chat_turn(generator, store_name, message, context, raw_f, use_adapter=True)
        user = {"role": "user", "content": message}
        view_b = [*view_b, user, {"role": "assistant", "content": shown_b}]
        view_f = [*view_f, user, {"role": "assistant", "content": shown_f}]
        return "", view_b, view_f, raw_b, raw_f

    with gr.Blocks(title="Support assistant: base vs fine-tuned") as demo:
        gr.Markdown(
            f"## {store_name} support assistant: base vs fine-tuned\n"
            "Same system prompt, same greedy decoding. Only the weights differ."
        )
        context = gr.Textbox(label="Order / product data for this conversation (optional)", lines=2)
        with gr.Row():
            base = gr.Chatbot(label="Base model", height=420)
            ft = gr.Chatbot(label="Fine-tuned (LoRA)", height=420)
        raw_base, raw_ft = gr.State([]), gr.State([])
        msg = gr.Textbox(label="Customer message", placeholder="Where is my order LG-123456?")
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear")
        gr.Examples(EXAMPLES, inputs=[msg, context])
        io = [msg, context, base, ft, raw_base, raw_ft]
        send.click(respond, io, [msg, base, ft, raw_base, raw_ft])
        msg.submit(respond, io, [msg, base, ft, raw_base, raw_ft])
        clear.click(lambda: ("", [], [], [], []), None, [msg, base, ft, raw_base, raw_ft])
    return demo
