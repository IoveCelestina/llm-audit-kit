"""One cancellable, serial, shuffled experiment; every attempt is retained."""

import asyncio
import copy
import dataclasses
import datetime
import hashlib
import json
import pathlib
import random
import typing
import uuid

import httpx

from model_benchmark import audits
from model_benchmark import cases
from model_benchmark import community
from model_benchmark import effort
from model_benchmark import grading
from model_benchmark import journal
from model_benchmark import planning
from model_benchmark import reporting
from model_benchmark import settings
from model_benchmark import transport


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def build_cases(config: settings.Settings) -> list[dict]:
    selected = cases.build_cases(config)
    if "reasoning" in config.suites:
        selected.extend(effort.ability_cases(config.seed))
    return selected


def estimate(config: settings.Settings, root: pathlib.Path = settings.ROOT / "reports") -> dict:
    selected = build_cases(config)
    budgets = []
    if "modeltrace" in config.suites:
        budgets.append(f"ModelTrace：{3 * len(config.targets)} 次请求")
    if "meow" in config.suites:
        directory = settings.ROOT / ".tools" / f"meow-{community.TOOLS['meow'][1]}"
        if (directory / ".installed.json").exists():
            packages = community.meow_packages(directory)
            for target in config.targets:
                package = community.select_meow_package(packages, target)
                count = sum(package["tiers"][config.meow_tier]["counts"].values())
                budgets.append(f"meow · {target.label}：{count} 个计划样本")
        else:
            budgets.append("meow：请先准备社区工具与基准，再计算样本量")
    return {
        **planning.build(config, selected, root),
        "community_budgets": budgets,
    }


class Run:
    def __init__(self, config: settings.Settings, root: pathlib.Path, client: httpx.AsyncClient | None = None):
        self.config = config
        self.identity = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        self.directory = root / self.identity
        self.secrets = [target.api_key for target in config.targets]
        self.client = client
        self.progress: dict[str, typing.Any] = {
            "id": self.identity,
            "status": "prepared",
            "completed": 0,
            "total": 0,
            "current": "",
            "error": "",
        }
        self.record: dict[str, typing.Any] = {
            "schema_version": 2,
            "id": self.identity,
            "started_at": now(),
            "finished_at": None,
            "status": "running",
            "config": settings.public_settings(config),
            "rows": [],
            "attempts": [],
            "audits": [],
            "plan": {},
            "community": [],
            "source": "用户配置的真实 API；程序未认证响应所声明的模型身份",
            "suite_version": planning.VERSION,
            "error": "",
        }
        self.ledger = journal.Journal(self.directory, config, record=self.record, progress=self.progress)

    async def run(self) -> None:
        self.progress["status"] = "running"
        self.directory.mkdir(parents=True)
        try:
            self.progress["current"] = "检查社区工具、协议和基准配置（尚未调用模型）"
            selected = build_cases(self.config)
            plan = planning.build(self.config, selected, self.directory.parent)
            self.record["plan"] = plan
            planning.check(plan)
            self.record["community_plan"] = await community.preflight(self.config)
            frozen = json.dumps(selected, ensure_ascii=False)
            (self.directory / "cases.json").write_text(frozen, encoding="utf-8")
            self.record["case_bundle_sha256"] = hashlib.sha256(frozen.encode()).hexdigest()
            self.record["cases"] = [
                {
                    **{key: value for key, value in case.items() if key != "tests"},
                    "test_count": len(case.get("tests", [])),
                }
                for case in selected
            ]
            jobs = [(case, repeat) for repeat in range(self.config.repetitions) for case in selected]
            rng = random.Random(self.config.seed)
            rng.shuffle(jobs)
            self.progress["total"] = plan["request_ceiling"]
            reporting.atomic_write(
                self.directory / "plan.json",
                json.dumps(settings.redact(self.record, self.secrets), ensure_ascii=False),
            )
            if self.client is None:
                async with httpx.AsyncClient(
                    proxy=self.config.proxy or None,
                    trust_env=False,
                    follow_redirects=False,
                    timeout=self.config.timeout_seconds,
                ) as client:
                    await self.execute(jobs, rng, client)
            else:
                await self.execute(jobs, rng, self.client)
            await self.run_community()
            execution_errors = any(row["grade"]["status"] == "error" for row in self.record["rows"]) or any(
                item["status"] in {"error", "upstream_error", "insufficient", "partial"}
                for item in self.record["community"]
            )
            execution_errors |= any(item["status"] in {"error", "partial"} for item in self.record["audits"])
            execution_errors |= any(attempt["error"] for attempt in self.record["attempts"])
            self.record["status"] = "completed_with_errors" if execution_errors else "completed"
        except asyncio.CancelledError:
            self.record["status"] = "cancelled"
        except Exception as exc:
            self.record["status"] = "failed"
            self.record["error"] = settings.redact(f"{type(exc).__name__}: {exc}", self.secrets)
        finally:
            self.record["finished_at"] = now()
            self.progress["status"] = self.record["status"]
            self.progress["error"] = self.record["error"]
            self.ledger.checkpoint(force=True)
            reporting.write_report(self.directory, settings.redact(self.record, self.secrets))

    async def execute(self, jobs: list, rng: random.Random, client: httpx.AsyncClient) -> None:
        await self.run_jobs(jobs, rng, client)
        await audits.Audits(self.ledger, client).run()

    async def run_jobs(self, jobs: list, rng: random.Random, client: httpx.AsyncClient) -> None:
        for case, repeat in jobs:
            current_case = copy.deepcopy(case)
            current_case["roundtrip_nonce"] = hashlib.sha256(
                f"{self.config.seed}:{case['id']}:{repeat}".encode()
            ).hexdigest()[:24]
            targets = list(self.config.targets)
            rng.shuffle(targets)
            for target in targets:
                self.progress["current"] = f"{target.label} · {case['title']} · 第 {repeat + 1} 次"
                reason = transport.skip_reason(target, current_case)
                if reason:
                    row: dict[str, typing.Any] = {
                        "grade": {"status": "skip", "score": None, "detail": reason},
                        "response": {},
                    }
                else:
                    response = await self.ledger.request(
                        client, target, current_case, identity=f"{case['id']}/{repeat + 1}"
                    )
                    try:
                        grade = await grading.grade(current_case, response)
                    except asyncio.CancelledError:
                        response.cancelled = True
                        response.error = "判分已取消；模型响应已保留"
                        grade = await grading.grade(current_case, response)
                    row = {"response": dataclasses.asdict(response), "grade": grade}
                    if case["grader"] == "roundtrip" and grade["status"] == "pass":
                        await self.roundtrip(
                            client=client, target=target, case=current_case, response=response, row=row
                        )
                row.update(
                    target=target.label,
                    group=target.group,
                    case_id=case["id"],
                    category=case["category"],
                    title=case["title"],
                    repeat=repeat,
                    timestamp=now(),
                    stream=case["stream"],
                    prompt_sha256=hashlib.sha256(json.dumps(case["messages"], ensure_ascii=False).encode()).hexdigest(),
                )
                self.record["rows"].append(self.ledger.append("requests.jsonl", row))
                if row["grade"]["status"] == "cancelled":
                    raise asyncio.CancelledError

    async def roundtrip(
        self, client: httpx.AsyncClient, target: settings.Target, case: dict, response: transport.Response, row: dict
    ) -> None:
        nonce = case["roundtrip_nonce"]
        continuation = copy.deepcopy(case)
        continuation["grader"] = "tool_result_echo"
        continuation["expected"] = nonce
        continuation["messages"].extend(
            [
                {
                    "role": "assistant",
                    "content": response.text,
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {"name": call["name"], "arguments": call["arguments"]},
                        }
                        for call in response.calls
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": response.calls[0]["id"],
                    "content": json.dumps({"city": "北京", "weather": "sunny", "verification": nonce}),
                },
            ]
        )
        assistant = continuation["messages"][-2]
        if target.protocol != "chat":
            assistant["native_output"] = response.native_output
        elif response.reasoning:
            assistant["reasoning_content"] = response.reasoning
        final = await self.ledger.request(client, target, continuation, identity=f"{case['id']}/{nonce}/followup")
        row["followup"] = dataclasses.asdict(final)
        row["grade"] = await grading.grade(continuation, final)

    async def run_community(self) -> None:
        for suite in self.config.suites:
            if suite not in community.TOOLS:
                continue
            for target in self.config.targets:
                self.progress["current"] = f"{target.label} · {settings.SUITES[suite]}（准备依赖或执行）"
                result = await community.execute(name=suite, target=target, config=self.config, output=self.directory)
                self.record["community"].append(settings.redact(result, self.secrets))
                self.ledger.append("community.jsonl", result)
                if result["status"] == "cancelled":
                    raise asyncio.CancelledError
