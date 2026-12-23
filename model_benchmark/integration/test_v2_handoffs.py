"""Offline handoffs between planner, transport, scheduling, storage and standalone HTML."""

import asyncio
import json
from unittest import mock

import httpx
import pytest

from model_benchmark import effort
from model_benchmark import runner
from model_benchmark import settings
from model_benchmark import transport
from model_benchmark.unit_test import test_workbench


@pytest.mark.parametrize("change", [{"request_limit": 13}, {"output_limit": 13999}])
async def test_budget_stops_before_any_request(tmp_path, change):
    target = test_workbench.target().model_copy(
        update={
            "parameters": {"max_completion_tokens": 1000},
            "effort": "compare",
            "probe": "digits",
        }
    )
    config = settings.Settings.model_validate(
        {
            "targets": [target],
            "suites": ["swap"],
            "swap_pairs": 7,
            **change,
        }
    )
    record = mock.Mock(return_value=httpx.Response(500))

    async with httpx.AsyncClient(transport=httpx.MockTransport(record)) as client:
        run = runner.Run(config, tmp_path, client)
        await run.run()
    assert run.record["status"] == "failed"
    assert "超过预算" in run.record["error"]
    record.assert_not_called()


@pytest.mark.parametrize("mode", ["control", "timeout", "truncated", "unsupported", "wrong", "split"])
async def test_bad_or_missing_arm_cannot_manufacture_evidence(tmp_path, mode):
    target = test_workbench.target().model_copy(
        update={
            "effort": "control" if mode == "control" else "compare",
            "probe": "digits",
        }
    )
    config = settings.Settings(targets=[target], suites=["swap"], swap_pairs=8)
    model = EffortModel(config, mode)
    calls = model.calls
    async with httpx.AsyncClient(transport=httpx.MockTransport(model.respond)) as client:
        run = runner.Run(config, tmp_path, client)
        await run.run()
    check_outcome(run, mode, calls)
    for path in run.directory.iterdir():
        assert target.api_key not in path.read_text(encoding="utf-8")


class EffortModel:
    def __init__(self, config, mode):
        self.answers = {}
        self.mode = mode
        self.calls = []
        for i in range(8):
            case = effort.question(config.seed, "formal", i, family="digits", difficulty=2)
            self.answers[case["messages"][0]["content"]] = json.dumps(case["expected"])

    def respond(self, request):
        mode = self.mode
        body = json.loads(request.content)
        self.calls.append(body)
        low = body["reasoning_effort"] == "low"
        if low and mode == "timeout":
            raise httpx.ReadTimeout("fixture-secret-do-not-export")
        if mode == "unsupported":
            return httpx.Response(400, text="unsupported reasoning_effort")
        reason = "length" if low and mode == "truncated" else "stop"
        answer = self.answers[body["messages"][0]["content"]]
        if mode == "wrong" or (low and mode == "split"):
            answer = "prefix " + answer
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}, "finish_reason": reason}]})


def check_outcome(run, mode, calls):
    item = run.record["audits"][0]
    assert run.record["meter"]["requests"] == len(calls)
    if mode == "unsupported":
        assert len(calls) == 1 and item["status"] == "unsupported"
    elif mode in ("timeout", "truncated"):
        assert item["status"] == "insufficient" and item["wins"] == 0 and item["failed"]["low"] > 0
    elif mode == "split":
        assert item["status"] == "advantage" and len(calls) == 14
    else:
        assert item["ties"] == 8 and item["evidence"] == 1
        if mode == "control":
            assert {body["reasoning_effort"] for body in calls} == {"low"}


async def score_arm(target, case, identity):
    del identity
    answer = json.dumps(case["expected"]) if target.parameters["reasoning_effort"] == "high" else "invalid"
    return transport.Response(complete=True, text=answer)


async def test_pilot_wins_never_enter_sequential_evidence():
    target = test_workbench.target().model_copy(update={"effort": "compare", "probe": "auto"})
    result = {}
    await effort.audit_effort(target, settings.Settings(swap_pairs=9), score_arm, audit=result)
    pilot = {p["id"] for p in result["pilot"]}
    assert pilot and all(p["id"] not in pilot for p in result["pairs"])
    assert result["pairs"][0]["evidence"] == 1.5 and result["wins"] == 7
    assert len(result["pairs"]) == 7


class Delayed:
    def __init__(self):
        self.started = asyncio.Event()

    async def wait(self, request):
        del request
        self.started.set()
        await asyncio.Event().wait()


async def test_cancellation_in_pair_preserves_one_attempt_without_a_win(tmp_path):
    model = Delayed()

    target = test_workbench.target().model_copy(update={"effort": "compare", "probe": "digits"})
    config = settings.Settings(targets=[target], suites=["swap"])
    async with httpx.AsyncClient(transport=httpx.MockTransport(model.wait)) as client:
        run = runner.Run(config, tmp_path, client)
        job = asyncio.create_task(run.run())
        await asyncio.wait_for(model.started.wait(), timeout=5)
        job.cancel()
        await job
    assert run.record["status"] == "cancelled"
    audit = run.record["audits"][0]
    assert audit["count"] == 1 and audit["wins"] == 0
    assert json.loads((run.directory / "evidence.jsonl").read_bytes())["response"]["cancelled"]
    assert (run.directory / "report.html").is_file()
