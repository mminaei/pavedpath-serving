"""JSON schemas and strict validation helpers for structured output workloads."""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator, ValidationError

PERSON_RECORD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "city": {"type": "string", "minLength": 1},
        "amount": {"type": "number"},
    },
    "required": ["name", "date", "city", "amount"],
    "additionalProperties": False,
}

_VALIDATOR = Draft202012Validator(PERSON_RECORD_SCHEMA)

EXTRACTION_PROMPT_TEMPLATE = (
    "Extract the person's full name, the date in YYYY-MM-DD format, the city, "
    "and the numeric monetary amount from the document below. Return a single JSON "
    'object with keys "name", "date", "city", and "amount".\n\n'
    "Document:\n{document}"
)


def validate_person_record(raw_text: str) -> tuple[bool, bool, str | None, dict[str, Any] | None]:
    """Strictly parse raw_text as JSON and validate against PERSON_RECORD_SCHEMA.

    Does NOT strip markdown code fences or prose preambles, matching strict
    downstream JSON parsers.

    Returns:
        (parsed_ok, schema_ok, failure_reason, parsed_obj)
    """
    stripped = raw_text.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        if "```" in stripped:
            reason = "markdown_fence_or_non_json"
        else:
            reason = f"json_decode_error: {exc.msg}"
        return False, False, reason, None

    try:
        _VALIDATOR.validate(parsed)
    except ValidationError as exc:
        return True, False, f"schema_error: {exc.message}", parsed if isinstance(parsed, dict) else None

    return True, True, None, parsed
