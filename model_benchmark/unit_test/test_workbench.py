"""Stable wire, grading, isolation and paired-evidence contracts; no business model lists."""

import asyncio
import json
import typing

import httpx
import pytest

from model_benchmark import cases
from model_benchmark import grading
from model_benchmark import reporting
from model_benchmark import runner
from model_benchmark import server
from model_benchmark import settings
from model_benchmark import transport


def target(protocol: typing.Literal["chat", "responses", "anthropic"] = "chat") -> settings.Target:
    return settings.Target(
        label="fixture",
        base_url="https://fixture.invalid/v1",
        model="fixture-model",
        api_key="fixture-secret-do-not-export",
        protocol=protocol,
    )


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
def test_native_tool_continuation(protocol):
    case = cases.task(
        identity="tool", category="protocol", title="tool", prompt="question", tools=[cases.WEATHER], required=True
    )
    body = transport.payload(target(protocol), case, 2048)
    assert body["model"] == "fixture-model"
    assert body["stream"] is True
    assert body["tools"]
    continuation = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-A", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"a"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-A", "content": "unique-result"},
    ]
    case["messages"] = continuation
    converted = transport.payload(target(protocol), case, 2048)
    assert "unique-result" in json.dumps(converted)
    assert "call-A" in json.dumps(converted)


class Stream(httpx.AsyncByteStream):
    def __init__(self, events: list[dict | str]):
        self.events = events

    async def __aiter__(self):
        for event in self.events:
            value = event if isinstance(event, str) else json.dumps(event)
            yield ("data: " + value + "\n\n").encode()


class Endpoint:
    def __init__(self, events: list[dict | str]):
        self.events = events
        self.requests: list[dict] = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, stream=Stream(self.events))


async def test_stream_requires_terminal_and_separates_reasoning():
    upstream = Endpoint(
        [
            {"choices": [{"delta": {"reasoning_content": "internal"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 6}},
            "[DONE]",
        ]
    )
    config = settings.Settings(timeout_seconds=10)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream.handle)) as client:
        response = await transport.request(
            client=client,
            target=target(),
            case=cases.task(identity="x", category="legacy", title="x", prompt="hello"),
            config=config,
        )
        assert response.complete
        assert response.reasoning == "internal"
        assert response.text == "answer"
        assert response.first_text_seconds >= response.first_event_seconds
        assert response.usage["completion_tokens"] == 6
        upstream.events.pop()
        response = await transport.request(
            client=client,
            target=target(),
            case=cases.task(identity="x", category="legacy", title="x", prompt="hello"),
            config=config,
        )
        assert not response.complete
        assert response.error


def test_tool_fragments_without_index_keep_distinct_ids():
    response = transport.Response()
    collector = transport.Collector("chat", response)
    collector.event(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"id": "a", "function": {"name": "one", "arguments": "{}"}},
                            {"id": "b", "function": {"name": "two", "arguments": "{}"}},
                        ]
                    }
                }
            ]
        },
        0.1,
    )
    assert len(collector.tool_parts) == 2
    assert response.first_tool_seconds == 0.1
    assert response.first_text_seconds is None


def test_native_reasoning_survives_tool_continuation():
    response = transport.Response()
    collector = transport.Collector("anthropic", response)
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"thinking": "reasoning"}},
        {"type": "content_block_delta", "index": 0, "delta": {"signature": "signed-token"}},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "call-one", "name": "lookup", "input": {}},
        },
        {"type": "content_block_delta", "index": 1, "delta": {"partial_json": '{"key":"value"}'}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    ]
    for event in events:
        collector.event(event, 0.1)
    converted = transport.anthropic_messages([{"role": "assistant", "native_output": response.native_output}])
    assert converted[0]["content"] == [
        {"type": "thinking", "thinking": "reasoning", "signature": "signed-token"},
        {"type": "tool_use", "id": "call-one", "name": "lookup", "input": {"key": "value"}},
    ]
    output = [
        {"type": "reasoning", "id": "reason-1", "encrypted_content": "opaque", "summary": []},
        {"type": "function_call", "id": "tool-1", "call_id": "call-1", "name": "lookup", "arguments": "{}"},
    ]
    converted = transport.responses_messages([{"role": "assistant", "native_output": output}])
    assert converted == output


def test_explicit_token_parameter_and_schema_contract():
    channel = target().model_copy(update={"parameters": {"max_completion_tokens": 4096}})
    case = cases.task(identity="fixture", category="protocol", title="fixture", prompt="question")
    body = transport.payload(channel, case, 1024)
    assert body["max_completion_tokens"] == 4096
    assert "max_tokens" not in body


@pytest.mark.parametrize(
    "protocol,events,expected",
    [
        (
            "responses",
            [
                {"type": "response.output_text.delta", "delta": "hello"},
                {"type": "response.completed", "response": {"status": "completed", "usage": {"output_tokens": 2}}},
            ],
            True,
        ),
        ("responses", [{"type": "response.incomplete", "response": {"status": "incomplete"}}], False),
        (
            "anthropic",
            [
                {"type": "content_block_delta", "index": 0, "delta": {"text": "hello"}},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
                {"type": "message_stop"},
            ],
            True,
        ),
    ],
)
async def test_native_stream_terminals(protocol, events, expected):
    upstream = Endpoint(events)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream.handle)) as client:
        response = await transport.request(
            client=client,
            target=target(protocol),
            case=cases.task(identity="x", category="legacy", title="x", prompt="hello"),
            config=settings.Settings(),
        )
    assert response.complete is expected


async def test_code_grader_isolated_hidden_tests():
    tests = [{"input": {"x": 4}, "expected": 8}, {"input": {"x": -3}, "expected": -6}]
    correct = await grading.grade_generated_code("function solve(x){return x.x*2}", tests)
    assert correct["status"] == "pass"
    wrong = await grading.grade_generated_code("function solve(x){return 8}", tests)
    assert wrong["status"] == "fail"
    unavailable = await grading.grade_generated_code("function solve(){return typeof fetch + typeof process}", tests)
    assert unavailable["detail"]["first_failure"]["actual"] == "undefinedundefined"
    looping = await grading.grade_generated_code("function solve(){while(true){}}", tests[:1])
    assert looping["status"] == "fail"


def test_config_rejects_overrides_and_redacts_recursively():
    config = settings.Settings(targets=[target()]).model_dump()
    config["targets"][0]["parameters"] = {"messages": []}
    with pytest.raises(ValueError):
        settings.validate_settings(config)
    assert settings.redact({"nested": ["Bearer ABC-secret"]}, ["ABC-secret"]) == {"nested": ["Bearer [REDACTED]"]}


def test_pairing_clusters_repeats_and_retains_failures():
    rows = []
    for label, scores in [("A", [1, 1, 0]), ("B", [0, 0, 0])]:
        for repeat, score in enumerate(scores):
            rows.append(
                {
                    "target": label,
                    "case_id": "one",
                    "repeat": repeat,
                    "grade": {"score": score, "status": "pass" if score else "error"},
                }
            )
    targets = [
        {"label": label, "group": "same", "model": "synthetic", "protocol": "chat", "parameters": {}}
        for label in ["A", "B"]
    ]
    result = reporting.paired_comparisons(rows, targets, 1)[0]
    assert result["cases"] == 1
    assert result["pairs"] == 3
    assert result["delta"] == pytest.approx(-2 / 3)
    assert result["interval"] is None


async def test_local_server_rejects_cross_origin_and_hides_keys(tmp_path):
    app = server.build_app(tmp_path)
    app.state.workbench.config = settings.Settings(targets=[target()])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:18731") as client:
        result = await client.get("/api/config")
        assert target().api_key not in result.text
        blocked = await client.post(
            "/api/start", headers={"Origin": "https://evil.invalid", "X-Workbench": "1"}, json={}
        )
        assert blocked.status_code == 403
        blocked = await client.get("/api/config", headers={"Host": "evil.invalid"})
        assert blocked.status_code == 403


async def test_end_to_end_redaction_and_escaped_html(tmp_path, monkeypatch):
    custom = cases.task(
        identity="fixture",
        category="legacy",
        title="<script>bad()</script>",
        prompt="fixture",
        grader="exact",
        expected="ok",
    )
    monkeypatch.setattr(cases, "build_cases", lambda config: [custom])
    upstream = Endpoint(
        [
            {
                "choices": [
                    {"delta": {"content": "<script>bad()</script> " + target().api_key}, "finish_reason": "stop"}
                ]
            },
            "[DONE]",
        ]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream.handle)) as client:
        run = runner.Run(settings.Settings(targets=[target()], suites=["legacy"], repetitions=2), tmp_path, client)
        await run.run()
    assert run.record["status"] == "completed"
    assert len(run.record["rows"]) == 2
    text = (run.directory / "report.html").read_text(encoding="utf-8")
    assert target().api_key not in text
    assert "<script>bad()</script>" not in text
    assert "&lt;script&gt;" in text
    assert len((run.directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()) == 2


async def waiting_endpoint(request):
    del request
    await asyncio.Event().wait()


async def test_stop_saves_partial_report(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cases,
        "build_cases",
        lambda config: [cases.task(identity="fixture", category="legacy", title="fixture", prompt="question")],
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(waiting_endpoint)) as client:
        run = runner.Run(settings.Settings(targets=[target()], suites=["legacy"]), tmp_path, client)
        task = asyncio.create_task(run.run())
        await asyncio.sleep(0.05)
        task.cancel()
        await task
    assert run.record["status"] == "cancelled"
    assert (run.directory / "report.html").exists()
