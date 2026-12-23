"""Regression checks for protocol selection, evidence loss and misleading verdicts."""

import asyncio
import json
from unittest import mock

import httpx
import pytest

from model_benchmark import cases
from model_benchmark import community
from model_benchmark import grading
from model_benchmark import reporting
from model_benchmark import runner
from model_benchmark import server
from model_benchmark import settings
from model_benchmark import transport
from model_benchmark.unit_test import test_workbench


@pytest.mark.parametrize(
    "changes",
    [
        {"parameters": {"n": 2}},
        {"parameters": {"previous_response_id": "prior-session"}},
        {"parameters": {"text": []}},
        {"parameters": {"max_tokens": 10, "max_output_tokens": 20}},
        {"base_url": "https://fixture.invalid:bad/v1"},
        {"base_url": "https://fixture.invalid/v1/messages"},
    ],
)
def test_invalid_configuration_is_rejected_before_requests(changes):
    target = {**test_workbench.target().model_dump(), **changes}
    with pytest.raises(ValueError):
        settings.validate_settings({"targets": [target]})


def test_meow_selects_the_matching_wire_and_validates_model():
    packs = [
        {"family": "gpt", "protocol": wire, "models": [{"id": "synthetic-reference"}]} for wire in ["responses", "chat"]
    ]
    target = test_workbench.target().model_copy(update={"meow_claimed_model": "synthetic-reference"})
    assert community.select_meow_package(packs, target)["protocol"] == "chat"
    target.meow_claimed_model = "not-in-reference"
    with pytest.raises(ValueError, match="候选"):
        community.select_meow_package(packs, target)


async def test_failed_preflight_sends_no_model_requests(tmp_path, monkeypatch):
    preflight = mock.AsyncMock(side_effect=ValueError("invalid reference"))
    request = mock.AsyncMock()
    monkeypatch.setattr(community, "preflight", preflight)
    monkeypatch.setattr(transport, "request", request)
    run = runner.Run(settings.Settings(targets=[test_workbench.target()]), tmp_path)
    await run.run()
    assert run.record["status"] == "failed"
    request.assert_not_awaited()
    assert (run.directory / "report.html").exists()


async def test_observation_failures_never_enter_quality_scores():
    case = cases.task(identity="observation", category="legacy", title="observation", prompt="hello")
    grade = await grading.grade(case, transport.Response(error="HTTP 401"))
    assert grade == {"status": "error", "score": None, "detail": "HTTP 401"}
    rows = [{"target": "A", "category": "legacy", "stream": True, "grade": grade, "response": {}}]
    summary = reporting.summarize(rows)[0]
    assert summary["availability"] == 0
    assert summary["success"] is None


@pytest.mark.parametrize("answer,passed", [(' {"count":true} ', False), ('{"count":1.0}', True)])
async def test_json_grading_distinguishes_boolean_from_number(answer, passed):
    case = {"grader": "json", "expected": {"count": 1}}
    response = transport.Response(text=answer, complete=True)
    assert (await grading.grade(case, response))["score"] == int(passed)
    response.calls = [{"name": "unexpected"}]
    assert (await grading.grade(case, response))["score"] == 0


def test_followup_latency_includes_both_requests():
    row = {
        "response": {"total_seconds": 2.0, "first_text_seconds": None, "first_tool_seconds": 0.5},
        "followup": {"total_seconds": 3.0, "first_text_seconds": 1.0},
    }
    assert reporting.row_timing(row) == {
        "total_seconds": 5.0,
        "first_text_seconds": 3.0,
        "first_tool_seconds": 0.5,
    }


def test_final_response_tool_arguments_override_partial_deltas():
    result = transport.Response()
    collector = transport.Collector("responses", result)
    item = {"type": "function_call", "id": "item-1", "call_id": "call-1", "name": "lookup", "arguments": ""}
    collector.event({"type": "response.output_item.added", "item": item}, 0.1)
    collector.event({"type": "response.function_call_arguments.delta", "item_id": "item-1", "delta": "{"}, 0.2)
    item["arguments"] = '{"query":"value"}'
    collector.event({"type": "response.completed", "response": {"status": "completed", "output": [item]}}, 0.3)
    assert collector.tool_parts["item-1"]["arguments"] == item["arguments"]
    with pytest.raises(ValueError, match="终止事件"):
        collector.event({"type": "response.output_text.delta", "delta": "extra"}, 0.4)


def test_single_tool_continuation_without_index_or_id():
    collector = transport.Collector("chat", transport.Response())
    collector.event(
        {"choices": [{"delta": {"tool_calls": [{"id": "call-A", "function": {"name": "lookup", "arguments": "{"}}]}}]},
        0.1,
    )
    collector.event({"choices": [{"delta": {"tool_calls": [{"function": {"arguments": "}"}}]}}]}, 0.2)
    assert list(collector.tool_parts.values()) == [{"id": "call-A", "name": "lookup", "arguments": "{}"}]


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
async def test_http_errors_retain_status_and_are_not_complete(protocol):
    upstream = mock.AsyncMock(return_value=httpx.Response(401, text="invalid key"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        result = await transport.request(
            client=client,
            target=test_workbench.target(protocol),
            case=cases.task(identity="fixture", category="protocol", title="fixture", prompt="hello"),
            config=settings.Settings(),
        )
    assert result.http_status == 401
    assert result.error == "invalid key"
    assert not result.complete


async def test_chat_data_after_done_is_recorded_as_protocol_error():
    endpoint = test_workbench.Endpoint(
        [
            {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]},
            "[DONE]",
            {"choices": [{"delta": {"content": "unexpected"}}]},
        ]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint.handle)) as client:
        response = await transport.request(
            client=client,
            target=test_workbench.target(),
            case=cases.task(identity="fixture", category="protocol", title="fixture", prompt="hello"),
            config=settings.Settings(),
        )
    assert response.error
    assert len(response.raw) == 2
    assert (await grading.grade({"grader": "exact", "expected": "answer"}, response))["status"] == "error"


@pytest.mark.parametrize(
    "tool,data,status",
    [
        ("meow", {"progress": {"valid_samples": 0, "planned": 2, "errors": 2, "logical_completed": 2}}, "insufficient"),
        ("meow", {"progress": {"valid_samples": 1, "planned": 2, "errors": 1, "logical_completed": 2}}, "partial"),
        ("quickcheck", {"runtime": {"attempts": 10, "successRate": 0}}, "insufficient"),
        ("veridrop", {"run_error": "HTTP 401"}, "upstream_error"),
        ("veridrop", {"results": [{"status": "fail"}]}, "findings"),
        ("veridrop", {"results": [{"status": "error"}, {"status": "skip"}]}, "insufficient"),
        ("veridrop", {"probes": [], "summary": {"ok_count": 0, "probe_count": 3, "passed_count": 0}}, "insufficient"),
        ("veridrop", {"probes": [{}], "summary": {"ok_count": 1, "probe_count": 1, "passed_count": 0}}, "findings"),
    ],
)
def test_upstream_exit_success_does_not_mean_valid_evidence(tool, data, status):
    result = {"tool": tool, "data": data, "status": "completed"}
    community.summarize_outcome(result)
    assert result["status"] == status


class WaitingStream(httpx.AsyncByteStream):
    def __init__(self):
        self.received = asyncio.Event()

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        self.received.set()
        await asyncio.Event().wait()


class WaitingEndpoint:
    def __init__(self):
        self.stream = WaitingStream()
        self.count = 0

    async def handle(self, request):
        del request
        self.count += 1
        return httpx.Response(200, stream=self.stream)


async def test_cancellation_retains_partial_response_and_stops_next_request(tmp_path, monkeypatch):
    case = cases.task(identity="fixture", category="legacy", title="fixture", prompt="hello")
    monkeypatch.setattr(cases, "build_cases", lambda config: [case])
    endpoint = WaitingEndpoint()
    config = settings.Settings(targets=[test_workbench.target()], suites=["legacy"], repetitions=2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint.handle)) as client:
        run = runner.Run(config=config, root=tmp_path, client=client)
        task = asyncio.create_task(run.run())
        await endpoint.stream.received.wait()
        task.cancel()
        await task
    assert endpoint.count == 1
    assert run.record["status"] == "cancelled"
    row = run.record["rows"][0]
    assert row["response"]["text"] == "partial"
    assert row["grade"]["status"] == "cancelled"
    assert row["grade"]["score"] is None
    assert len((run.directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()) == 1


class WaitingRequest:
    def __init__(self, app, config):
        self.app = app
        self.config = config
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def json(self):
        self.entered.set()
        await self.release.wait()
        return {"config": self.config}


async def test_simultaneous_start_requests_cannot_launch_two_runs(tmp_path, monkeypatch):
    app = server.build_app(tmp_path)
    run = mock.AsyncMock()
    monkeypatch.setattr(runner.Run, "run", run)
    request = WaitingRequest(app, settings.Settings(targets=[test_workbench.target()]).model_dump())
    first = asyncio.create_task(server.start(request))
    await request.entered.wait()
    duplicate = await server.start(request)
    assert duplicate.status_code == 409
    request.release.set()
    assert "id" in await first
    await app.state.workbench.task
    run.assert_awaited_once()
    saved = json.loads((tmp_path / "local" / "config.json").read_text(encoding="utf-8"))
    assert saved["targets"][0]["api_key"] == ""
