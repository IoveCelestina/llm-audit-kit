"""Protect capability skips, retrieval semantics and durable upstream evidence."""

import asyncio
import contextlib
import copy
import json
import pathlib
import sqlite3
from unittest import mock

import httpx
import pytest

from model_benchmark import cases
from model_benchmark import community
from model_benchmark import grading
from model_benchmark import reporting
from model_benchmark import runner
from model_benchmark import settings
from model_benchmark import transport
from model_benchmark.unit_test import test_workbench


class NativeToolEndpoint:
    def __init__(self, reject_forced):
        self.reject_forced = reject_forced
        self.requests = []

    async def handle(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.reject_forced and body.get("tool_choice", {}).get("type") == "any":
            return httpx.Response(400, json={"error": "forced tool choice unsupported"})
        last = body["messages"][-1]
        if isinstance(last["content"], list):
            verification = json.loads(last["content"][0]["content"])["verification"]
            content = [{"type": "text", "text": f"工具返回的校验码是：{verification}。"}]
            reason = "end_turn"
        else:
            content = [
                {"type": "thinking", "thinking": "fixture", "signature": "signed-fixture"},
                {"type": "tool_use", "id": "call-fixture", "name": "get_weather", "input": {"city": "北京"}},
            ]
            reason = "tool_use"
        return httpx.Response(200, json={"type": "message", "content": content, "stop_reason": reason})


@pytest.mark.parametrize("restriction", ["manual", "model", "supported"])
async def test_unsupported_force_is_skipped_but_native_roundtrip_still_runs(tmp_path, monkeypatch, restriction):
    # Synthetic catalog: this test protects the mechanism, not today's model list.
    monkeypatch.setattr(transport, "ANTHROPIC_UNFORCED_MODELS", {"fixture-restricted-1-2"})
    target = test_workbench.target("anthropic")
    if restriction == "manual":
        target.parameters = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    elif restriction == "model":
        target.model = "provider/fixture-restricted-1.2-20260101"
    closure = copy.deepcopy(next(case for case in cases.core_cases() if case["grader"] == "roundtrip"))
    closure["stream"] = False
    forced = cases.task(
        identity="force-fixture",
        category="protocol",
        title="force",
        prompt="query",
        stream=False,
        required=True,
        tools=[cases.WEATHER],
        grader="tool",
        expected={"name": "get_weather", "arguments": {"city": "北京"}},
    )
    monkeypatch.setattr(cases, "build_cases", lambda config: [forced, closure])
    upstream = NativeToolEndpoint(reject_forced=restriction != "supported")
    config = settings.Settings(targets=[target], suites=["protocol"], repetitions=1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream.handle)) as client:
        run = runner.Run(config=config, root=tmp_path, client=client)
        await run.run()
    assert run.record["status"] == "completed"
    forced_row = next(row for row in run.record["rows"] if row["case_id"] == forced["id"])
    assert forced_row["grade"]["status"] == ("pass" if restriction == "supported" else "skip")
    if restriction != "supported":
        assert forced_row["grade"]["score"] is None
        assert forced_row["grade"]["detail"]
    else:
        assert forced_row["response"]["request"]["tool_choice"] == {"type": "any"}
    closure_row = next(row for row in run.record["rows"] if row["case_id"] == closure["id"])
    assert closure_row["grade"]["status"] == "pass"
    assert "tool_choice" not in closure_row["response"]["request"]
    assert "tool_choice" not in closure_row["followup"]["request"]
    if restriction == "manual":
        assert closure_row["followup"]["request"]["thinking"] == target.parameters["thinking"]
    assert closure_row["followup"]["request"]["messages"][-2]["content"][0]["signature"] == "signed-fixture"
    assert len(upstream.requests) == (3 if restriction == "supported" else 2)
    assert reporting.summarize(run.record["rows"])[0]["success"] == 1


@pytest.mark.parametrize(
    "model,restricted",
    [
        ("fixture-restricted-1-2", True),
        ("provider/fixture-restricted-1.2-20260101", True),
        ("fixture-restricted-1-20", False),
        ("fixture-unrestricted", False),
    ],
)
def test_model_capability_match_respects_family_boundaries(monkeypatch, model, restricted):
    monkeypatch.setattr(transport, "ANTHROPIC_UNFORCED_MODELS", {"fixture-restricted-1-2"})
    target = test_workbench.target("anthropic").model_copy(update={"model": model})
    assert bool(transport.skip_reason(target, {"required": True})) is restricted
    assert transport.skip_reason(target, {}) == ""


def test_thinking_configuration_must_be_an_object_before_capability_check():
    target = test_workbench.target("anthropic").model_dump()
    target["parameters"] = {"thinking": "enabled"}
    with pytest.raises(ValueError, match="thinking"):
        settings.validate_settings({"targets": [target]})


@pytest.mark.parametrize("answer", [{"key": 12}, {"key": "12"}, {"key": 12.0}])
async def test_retrieval_accepts_equivalent_numeric_values(answer):
    case = {"grader": "retrieval", "expected": {"key": "12"}}
    result = await grading.grade(case, transport.Response(text=json.dumps(answer), complete=True))
    assert result["status"] == "pass"


@pytest.mark.parametrize("answer", [{"key": True}, {"key": 2}, {}, {"key": 1, "extra": 1}, [1]])
async def test_retrieval_rejects_wrong_values_boolean_and_wrong_shape(answer):
    case = {"grader": "retrieval", "expected": {"key": "1"}}
    result = await grading.grade(case, transport.Response(text=json.dumps(answer), complete=True))
    assert result["status"] == "fail"


async def test_context_generator_uses_semantic_grading_without_weakening_strict_json():
    retrieval = next(
        case
        for case in cases.context_cases(settings.Settings(context_tokens=[512]))
        if isinstance(case["expected"], dict)
    )
    response = transport.Response(
        text=json.dumps({key: int(value) for key, value in retrieval["expected"].items()}), complete=True
    )
    assert (await grading.grade(retrieval, response))["status"] == "pass"
    response.calls = [{"name": "unexpected"}]
    assert (await grading.grade(retrieval, response))["status"] == "fail"
    strict = {"grader": "json", "expected": {"key": "12"}}
    assert (await grading.grade(strict, transport.Response(text='{"key":12}', complete=True)))["status"] == "fail"


def write_evidence_database(path: pathlib.Path, secret: str) -> None:
    # The pinned upstream writes requests/SSE to a separate table, not its report JSON.
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.executescript("""
            CREATE TABLE attempts (attempt_id INTEGER PRIMARY KEY, session_id TEXT, job_id TEXT,
                                   attempt_no INTEGER, status TEXT);
            CREATE TABLE retained_exchanges (attempt_id INTEGER PRIMARY KEY, body_json TEXT);
            INSERT INTO attempts VALUES (1, 'session-fixture', 'job-fixture', 1, 'ok');
            INSERT INTO attempts VALUES (2, 'session-fixture', 'job-pending', 1, 'running');
        """)
        exchange = {"request": {"model": "fixture-model"}, "response_utf8": "data: answer " + secret + "\n\n"}
        connection.execute("INSERT INTO retained_exchanges VALUES (?,?)", (1, json.dumps(exchange)))
        connection.commit()


class MeowProcess:
    def __init__(self, cancelled=False):
        self.cancelled = cancelled

    async def run(self, command, directory, environment, input_data):
        del command, environment
        write_evidence_database(directory / "result.sqlite3", input_data["target"]["api_key"])
        if self.cancelled:
            raise asyncio.CancelledError
        (directory / "result.json").write_text(
            json.dumps(
                {
                    "progress": {
                        "valid_samples": 1,
                        "planned": 1,
                        "errors": 0,
                        "logical_completed": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        return 0, "fixture finished"


def configure_meow_process(monkeypatch, tmp_path, process):
    monkeypatch.setattr(community, "prepare", mock.AsyncMock(return_value=tmp_path))
    monkeypatch.setattr(
        community,
        "meow_packages",
        lambda directory: [
            {
                "family": "gpt",
                "protocol": "chat",
                "models": [{"id": "fixture-reference"}],
                "path": "fixture-package",
            }
        ],
    )
    monkeypatch.setattr(community, "external_process", process.run)
    return test_workbench.target().model_copy(update={"meow_claimed_model": "fixture-reference"})


@pytest.mark.parametrize("cancelled", [False, True])
async def test_meow_evidence_survives_success_and_cancellation(tmp_path, monkeypatch, cancelled):
    target = configure_meow_process(monkeypatch, tmp_path, MeowProcess(cancelled))
    outcome = await community.execute(name="meow", target=target, config=settings.Settings(), output=tmp_path)
    assert outcome["status"] == ("cancelled" if cancelled else "completed")
    evidence = outcome["evidence"]
    assert evidence["coverage"] == {"attempts": 2, "retained": 1}
    assert evidence["records"][0]["exchange"]["response_utf8"] == "data: answer [REDACTED]\n\n"
    exported = list(tmp_path.rglob("evidence.json"))
    assert len(exported) == 1
    assert json.loads(exported[0].read_text(encoding="utf-8")) == evidence
    assert not list(tmp_path.rglob("*.sqlite3*"))
    record = runner.Run(settings.Settings(targets=[target]), tmp_path).record
    record["community"] = [outcome]
    reporting.write_report(tmp_path / "report", record)
    assert "response_utf8" in (tmp_path / "report" / "report.html").read_text(encoding="utf-8")
    assert target.api_key not in json.dumps(outcome)


class FailingEvidenceWriter:
    def __init__(self):
        self.original = pathlib.Path.write_text

    def write(self, path, data, **options):
        if path.name == "evidence.json":
            raise OSError("disk full")
        return self.original(path, data, **options)


@pytest.mark.parametrize("cancelled", [False, True])
async def test_meow_export_failure_keeps_database_for_recovery(tmp_path, monkeypatch, cancelled):
    target = configure_meow_process(monkeypatch, tmp_path, MeowProcess(cancelled))
    writer = FailingEvidenceWriter()
    with mock.patch.object(pathlib.Path, "write_text", autospec=True, side_effect=writer.write):
        outcome = await community.execute(name="meow", target=target, config=settings.Settings(), output=tmp_path)
    assert outcome["status"] == ("cancelled" if cancelled else "error")
    assert "disk full" in outcome["error"]
    assert len(list(tmp_path.rglob("result.sqlite3"))) == 1
