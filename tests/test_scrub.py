from __future__ import annotations

from ramen_bench.scrub import REDACTED, remove_secrets, scrub


def test_known_secrets_and_patterns() -> None:
    text = (
        "Authorization: Bearer abcdefghijklmnop; X-Provider-Key=pk-123456789 "
        "sk-" + "A" * 24 + " AIza" + "B" * 35 + " ramen_ak_" + "c" * 20 + " plain-secret-1"
    )
    cleaned = scrub(text, ["plain-secret-1"])
    for leaked in ("abcdefghijklmnop", "pk-123456789", "A" * 24, "B" * 35, "c" * 20, "plain-secret-1"):
        assert leaked not in cleaned
    assert REDACTED in cleaned


def test_short_values_are_not_treated_as_secrets() -> None:
    assert scrub("abc", ["abc"]) == "abc"


def test_remove_secrets_keeps_structure() -> None:
    record = {"a": "x secret-value y", "b": [{"c": "secret-value"}], "n": 3, "receipt": {"signature": "zz"}}
    cleaned = remove_secrets(record, ["secret-value"])
    assert cleaned == {"a": f"x {REDACTED} y", "b": [{"c": REDACTED}], "n": 3, "receipt": {"signature": "zz"}}
    assert remove_secrets(record, []) is record
