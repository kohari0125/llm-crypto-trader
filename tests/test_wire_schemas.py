"""Wire-schema guard: constrained-decoding hosts reject pathological schemas.

The LM Studio-style locals engine builds a token table whose size grows
roughly with string length bounds and array bounds; beyond a hard limit
(LOCALS_MAX_TABLE_GB, observed HTTP 400 "the schema or regex is too large")
the whole schema is rejected and the call falls back to unconstrained text.
Union `"type": [...]` values are likewise unsupported by the grammar builder.
Wire schemas must therefore carry only cheap constructs (enums, nested
objects, required keys, additionalProperties:false, number ranges); real
length/count validation stays in the pydantic models after parsing.
"""

from __future__ import annotations

import json

from fx_experiment import models

WIRE_SCHEMAS = [
    "AGENT_OUTPUT_SCHEMA",
    "AGGREGATOR_OUTPUT_SCHEMA",
    "AUDIT_OUTPUT_SCHEMA",
    "INTEGRATION_OUTPUT_SCHEMA",
    "POST_EVALUATION_OUTPUT_SCHEMA",
    "ROLE_BATCH_OUTPUT_SCHEMA",
    "ROLE_OUTPUT_SCHEMA",
]
_GRAMMAR_EXPANSIONS = ("maxLength", "minLength", "maxItems", "minItems")


def _walk(node, path):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _GRAMMAR_EXPANSIONS:
                yield (*path, key)
            if key == "type" and isinstance(value, list):
                yield (*path, "type-list")
            yield from _walk(value, (*path, key))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _walk(item, (*path, str(index)))


def test_wire_schemas_have_no_grammar_expanding_constraints():
    for name in WIRE_SCHEMAS:
        violations = list(_walk(getattr(models, name), (name,)))
        assert not violations, violations


def test_wire_schemas_are_json_serializable():
    for name in WIRE_SCHEMAS:
        blob = json.dumps(getattr(models, name))
        assert blob


def test_integration_candidate_accepted_is_strict_boolean():
    schema = models.INTEGRATION_OUTPUT_SCHEMA
    assert schema["properties"]["candidate_accepted"] == {"type": "boolean"}
