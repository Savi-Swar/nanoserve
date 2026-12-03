"""Constrained decoding through the real service on the 0.5B model: every
output parses as JSON and validates against its schema, for prompts that
would otherwise produce prose.

Guarded (loads Qwen2.5-0.5B on CPU):
    RUN_SLOW=1 python -m pytest tests/test_constrained_decoding.py -q
"""

import json
import os

import jsonschema
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (loads the model)"
)

MODEL = "Qwen/Qwen2.5-0.5B"

CASES = [
    (
        "Describe a person as JSON.",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 30},
                "age": {"type": "integer"},
                "member": {"type": "boolean"},
            },
        },
    ),
    (
        "The weather today.",
        {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 20},
                "temperature_c": {"type": "number"},
                "conditions": {"enum": ["sunny", "cloudy", "rain", "snow"]},
                "hourly": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 4,
                },
            },
        },
    ),
    (
        "List three colors.",
        {
            "type": "array",
            "items": {"type": "string", "maxLength": 12},
            "minItems": 1,
            "maxItems": 3,
        },
    ),
    (
        "Write a poem about the sea.",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string", "maxLength": 40},
                "lines": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 60},
                    "minItems": 1,
                    "maxItems": 2,
                },
                "rating": {"type": "number"},
                "meta": {
                    "type": "object",
                    "properties": {
                        "public": {"type": "boolean"},
                        "id": {"type": "integer"},
                    },
                },
            },
        },
    ),
]


@pytest.fixture(scope="module")
def svc():
    import torch

    from server.model import ModelRunner
    from server.service import InferenceService

    torch.set_num_threads(2)
    m = ModelRunner(MODEL, device="cpu")
    m.warmup()
    s = InferenceService(m, engine="paged", max_batch=4, num_blocks=256)
    yield s
    s.stop()


@pytest.mark.parametrize("prompt,schema", CASES)
def test_output_validates_against_the_schema(svc, prompt, schema):
    out = svc.generate(prompt, max_tokens=96, schema=schema)
    assert out["status"] == "done", out
    doc = json.loads(out["text"])
    jsonschema.validate(doc, schema)
    assert out["finish_reason"] == "stop", out  # EOS forced after the document
    assert svc.engine.state.alloc.num_free == 256


def test_unconstrained_output_is_not_json(svc):
    out = svc.generate("Write a poem about the sea.", max_tokens=24)
    with pytest.raises(ValueError):
        json.loads(out["text"])


def test_streaming_constrained_output_concatenates_to_valid_json(svc):
    prompt, schema = CASES[0]
    rid, st = svc.begin_stream(prompt, max_tokens=64, schema=schema)
    text = "".join(svc.stream_tokens(rid, st))
    jsonschema.validate(json.loads(text), schema)


def test_schema_masks_are_shared_across_requests(svc):
    prompt, schema = CASES[2]
    svc.generate(prompt, max_tokens=48, schema=schema)
    m1 = svc.masker_for(schema)
    svc.generate(prompt, max_tokens=48, schema=dict(schema))
    assert svc.masker_for(schema) is m1
    assert len(m1._cache) > 0
