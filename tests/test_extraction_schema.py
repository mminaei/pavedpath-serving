"""CPU-only unit tests for structured output JSON schema validation."""

from __future__ import annotations

import json

from src.schemas import PERSON_RECORD_SCHEMA, validate_person_record


def test_valid_person_record_passes() -> None:
    raw = json.dumps(
        {
            "name": "Elena Vance",
            "date": "2026-03-14",
            "city": "Seattle",
            "amount": 1284.5,
        }
    )
    parsed_ok, schema_ok, reason, obj = validate_person_record(raw)
    assert parsed_ok is True
    assert schema_ok is True
    assert reason is None
    assert obj is not None and obj["name"] == "Elena Vance"


def test_markdown_fenced_json_fails_strict_parse() -> None:
    raw = '```json\n{"name": "Elena Vance", "date": "2026-03-14", "city": "Seattle", "amount": 1284.5}\n```'
    parsed_ok, schema_ok, reason, obj = validate_person_record(raw)
    assert parsed_ok is False
    assert schema_ok is False
    assert reason == "markdown_fence_or_non_json"
    assert obj is None


def test_string_amount_fails_schema() -> None:
    raw = json.dumps(
        {
            "name": "Elena Vance",
            "date": "2026-03-14",
            "city": "Seattle",
            "amount": "$1,284.50",
        }
    )
    parsed_ok, schema_ok, reason, _ = validate_person_record(raw)
    assert parsed_ok is True
    assert schema_ok is False
    assert reason is not None and "schema_error" in reason


def test_non_iso_date_fails_schema() -> None:
    raw = json.dumps(
        {
            "name": "Elena Vance",
            "date": "March 14, 2026",
            "city": "Seattle",
            "amount": 1284.5,
        }
    )
    parsed_ok, schema_ok, _, _ = validate_person_record(raw)
    assert parsed_ok is True
    assert schema_ok is False


def test_additional_properties_rejected() -> None:
    raw = json.dumps(
        {
            "name": "Elena Vance",
            "date": "2026-03-14",
            "city": "Seattle",
            "amount": 1284.5,
            "currency": "USD",
        }
    )
    parsed_ok, schema_ok, _, _ = validate_person_record(raw)
    assert parsed_ok is True
    assert schema_ok is False
    assert PERSON_RECORD_SCHEMA["additionalProperties"] is False
