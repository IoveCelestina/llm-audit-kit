"""One request ledger for legacy jobs, native probes and paired trials."""

import dataclasses
import datetime
import json
import pathlib
import time

import httpx

from model_benchmark import planning
from model_benchmark import reporting
from model_benchmark import settings
from model_benchmark import transport


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Journal:
    def __init__(self, directory: pathlib.Path, config: settings.Settings, record: dict, progress: dict):
        self.directory = directory
        self.config = config
        self.record = record
        self.progress = progress
        self.secrets = [target.api_key for target in config.targets]
        self.last_update = 0.0
        self.meter = {"requests": 0, "reserved": 0, "reported": 0, "with_usage": 0}
        self.record["meter"] = self.meter
        self.progress["meter"] = self.meter

    def append(self, filename: str, row: dict) -> dict:
        safe = settings.redact(row, self.secrets)
        with (self.directory / filename).open("a", encoding="utf-8") as output:
            output.write(json.dumps(safe, ensure_ascii=False) + "\n")
        return safe

    def checkpoint(self, force: bool = False) -> None:
        if not force and time.monotonic() - self.last_update < 2:
            return
        self.last_update = time.monotonic()
        summary = {"progress": self.progress, "audits": self.record["audits"]}
        reporting.atomic_write(
            self.directory / "progress.json", json.dumps(settings.redact(summary, self.secrets), ensure_ascii=False)
        )

    async def request(
        self, client: httpx.AsyncClient, target: settings.Target, case: dict, identity: str
    ) -> transport.Response:
        body = transport.payload(target, case, self.config.max_output_tokens)
        return await self.send(client, target, body, suite=case["category"], identity=identity)

    async def send(
        self, client: httpx.AsyncClient, target: settings.Target, body: dict | None, suite: str, identity: str
    ) -> transport.Response:
        cap = 0 if body is None else planning.limit(body, self.config.max_output_tokens)
        plan = self.record["plan"]
        if self.meter["requests"] >= min(self.config.request_limit, plan["request_ceiling"]):
            raise ValueError("达到请求预算，已停止")
        if self.meter["reserved"] + cap > min(self.config.output_limit, plan["output_ceiling"]):
            raise ValueError("达到输出 token 预算，已停止")
        self.meter["requests"] += 1
        self.meter["reserved"] += cap
        self.progress["current"] = f"{target.label} · {settings.SUITES.get(suite, suite)} · {identity}"
        started = now()
        response = await transport.send(client, target, body, config=self.config)
        used = response.usage.get("output_tokens", response.usage.get("completion_tokens"))
        if isinstance(used, int):
            self.meter["reported"] += used
            self.meter["with_usage"] += 1
        item = {
            "run": self.record["id"],
            "number": self.meter["requests"],
            "timestamp": started,
            "target": target.label,
            "protocol": target.protocol,
            "suite": suite,
            "sample": identity,
            "model": target.model,
            "max_output": cap,
            "output": used,
            "echo": response.response_model,
            "status": response.http_status,
            "complete": response.complete,
            "error": response.error[:500],
            "seconds": round(response.total_seconds, 3),
        }
        self.append("evidence.jsonl", {**item, "response": dataclasses.asdict(response)})
        self.record["attempts"].append(settings.redact(item, self.secrets))
        self.progress["completed"] = self.meter["requests"]
        self.checkpoint()
        return response
