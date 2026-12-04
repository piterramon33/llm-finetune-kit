from __future__ import annotations

from ftkit.prompts import build_system_prompt, parse_reply


def test_system_prompt_mentions_policy_and_marker() -> None:
    prompt = build_system_prompt("Test Store")
    assert "Test Store" in prompt
    assert "30 days" in prompt
    assert "[ESCALATE: <short reason>]" in prompt


def test_system_prompt_appends_context() -> None:
    assert "Order LG-1: status=shipped" in build_system_prompt(context="Order LG-1: status=shipped")


def test_parse_reply_with_marker() -> None:
    parsed = parse_reply("I'm sorry about that.\n[ESCALATE: unauthorized charge]")
    assert parsed.escalate and parsed.well_formed
    assert parsed.reason == "unauthorized charge"
    assert parsed.text == "I'm sorry about that."


def test_parse_reply_without_marker() -> None:
    parsed = parse_reply("  Shipping takes 3-5 business days. ")
    assert not parsed.escalate and parsed.well_formed
    assert parsed.text == "Shipping takes 3-5 business days."


def test_parse_reply_misplaced_marker_counts_but_is_malformed() -> None:
    parsed = parse_reply("[ESCALATE: human] Let me get someone for you.")
    assert parsed.escalate
    assert not parsed.well_formed
    assert "ESCALATE" not in parsed.text


def test_parse_reply_case_insensitive() -> None:
    assert parse_reply("ok\n[escalate: Safety issue]").reason == "Safety issue"
