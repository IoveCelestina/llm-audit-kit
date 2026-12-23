"""Scoring and incident evidence contracts for live relay comparisons."""

import json

import httpx
import pytest

from model_benchmark import cases
from model_benchmark import grade_worker
from model_benchmark import grading
from model_benchmark import settings
from model_benchmark import transport
from model_benchmark.unit_test import test_workbench


@pytest.mark.parametrize("city, verdict", [("alternate", "pass"), ("elsewhere", "fail")])
async def test_tool_argument_alternative_must_be_declared(city, verdict):
    case = {
        "grader": "roundtrip",
        "expected": {"name": "lookup", "arguments": {"city": "primary"}},
        "alternatives": [{"name": "lookup", "arguments": {"city": "alternate"}}],
    }
    reply = transport.Response(complete=True, calls=[{"name": "lookup", "arguments": json.dumps({"city": city})}])
    assert (await grading.grade(case, reply))["status"] == verdict


def test_generated_array_preserves_nested_json_types():
    result = grade_worker.grade_code("function solve(x){return [true, false]}", [{"input": {}, "expected": [1, 0]}])
    assert result["passed"] == 0


@pytest.mark.parametrize(
    "answer,has_call",
    [
        ("wrong", False),
        ("X{code}", False),
        ("{code}9", False),
        ("{code} 或 abcdef0123456789abcdef01", False),
        ("校验码：{code}", True),
    ],
)
async def test_tool_result_echo_rejects_missing_modified_or_ambiguous_codes(answer, has_call):
    code = "0123456789abcdef01234567"
    response = transport.Response(complete=True, text=answer.format(code=code), calls=[{}] if has_call else [])
    result = await grading.grade({"grader": "tool_result_echo", "expected": code}, response)
    assert result["status"] == "fail"


@pytest.mark.parametrize(
    "stream,status,body",
    [(False, 200, '{"bad":"tail"'), (True, 200, 'data: {"broken":"tail"\n\n'), (False, 502, "x" * 16000 + "tail")],
)
async def test_parser_and_http_errors_keep_received_body(stream, status, body):
    endpoint = httpx.MockTransport(lambda request: httpx.Response(status, content=body.encode()))
    case = cases.task(identity="fixture", category="protocol", title="fixture", prompt="fixture", stream=stream)
    async with httpx.AsyncClient(transport=endpoint) as client:
        reply = await transport.request(
            client=client, target=test_workbench.target(), case=case, config=settings.Settings()
        )
    assert reply.error
    assert reply.raw_body == body
