"""Offline acceptance with local reference packs, real upstream scorers and synthetic answers only."""

import argparse
import asyncio
import json
import pathlib
import random
import threading
import typing
from http import server
from unittest import mock

import httpx

from model_benchmark import audits
from model_benchmark import effort
from model_benchmark import packs
from model_benchmark import runner
from model_benchmark import settings
from model_benchmark.integration import offline_acceptance

KEY = "offline-no-credential-test-161803"
SEED = 7243


def covered_claim() -> str:
    return min(set.intersection(*(set(packs.candidates(name)) for name in ("numeric", "pamela", "dubias"))))


class Samples:
    def __init__(self):
        self.rng = random.Random(SEED)
        self.original = offline_acceptance.fixture_answer
        self.answers = {}
        for index in range(7):
            case = effort.question(SEED, "formal", index, family="digits", difficulty=2)
            self.answers[case["messages"][0]["content"]] = json.dumps(case["expected"])
        coins = {"zh": "正面", "en": "heads", "ru": "орел", "ar": "صورة"}
        self.short = {}
        for cell in packs.prompts():
            name = cell["task_id"]
            self.short[cell["user"]] = (
                coins[cell["lang"]] if name == "coin-flip" else "7" if name.startswith("num") else "a"
            )

    def answer(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "batch.invalid"
        message = {"content": self.respond(json.loads(request.content))}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})

    def respond(self, payload: dict) -> str:
        prompt = (payload["input"] if "input" in payload else payload["messages"])[-1].get("content")
        if not isinstance(prompt, str):
            return self.original(payload)
        if prompt in self.answers:
            level = (
                payload.get("reasoning_effort")
                or payload.get("reasoning", {}).get("effort")
                or payload.get("output_config", {}).get("effort")
            )
            return self.answers[prompt] if level == "high" else "[]"
        if prompt in self.short:
            return self.short[prompt]
        if prompt == audits.RANDOM_PROMPT:
            return str(self.rng.randint(1, 355))
        if "355" in prompt:
            return " ".join(str(self.rng.randint(1, 355)) for _ in range(315))
        return self.original(payload)


async def execute(root: pathlib.Path, config: settings.Settings, client: httpx.AsyncClient | None = None) -> runner.Run:
    run = runner.Run(config, root, client)
    run.record["source"] = "离线验收 · 合成响应，仅验证流程、样本覆盖和统计规则"
    await run.run()
    print(run.directory, run.record["status"], run.record["meter"], flush=True)
    for item in run.record["audits"]:
        print(item["target"], item["suite"], item["status"], item["count"], item["detail"], flush=True)
    assert run.record["status"] == "completed", run.record["error"]
    attempts = (run.directory / "evidence.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(attempts) == run.record["meter"]["requests"] <= run.record["plan"]["request_ceiling"]
    assert run.record["meter"]["reserved"] <= run.record["plan"]["output_ceiling"]
    for path in run.directory.iterdir():
        assert KEY not in path.read_text(encoding="utf-8")
    return run


async def batches(root: pathlib.Path, samples: Samples) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(samples.answer), trust_env=False) as client:
        for mode in ("collect", "compare", "public"):
            target = settings.Target.model_validate(
                {
                    "label": mode,
                    "model": "test-only",
                    "claim": covered_claim() if mode == "public" else "fixture-v2",
                    "baseline": mode,
                    "api_key": KEY,
                    "base_url": "https://batch.invalid/v1",
                }
            )
            config = settings.Settings(targets=[target], seed=SEED, suites=["numeric", "pamela"], numeric_samples=40)
            run = await execute(root, config, client)
            numeric, pamela = run.record["audits"]
            assert numeric["valid"] == 40 and pamela["valid"] == 400
            if mode == "collect":
                assert numeric["status"] == pamela["status"] == "collected"
            else:
                assert "forgery" in numeric["analysis"] and pamela["covered"] == 40
                if mode == "compare":
                    assert pamela["rank"] == 1 and pamela["reference_source"]["run"] != run.identity


async def main(root: pathlib.Path) -> None:
    for name in packs.FILES:
        if not packs.installed(name):
            raise ValueError(f"请先准备 {name} 的固定资源，离线验收不会下载文件")
    samples = Samples()
    await batches(root, samples)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), offline_acceptance.FixtureHandler) as fixture:
        thread = threading.Thread(target=fixture.serve_forever, daemon=True)
        thread.start()
        try:
            targets = [
                settings.Target(
                    label="模拟 · " + protocol,
                    protocol=typing.cast(typing.Literal["chat", "responses", "anthropic"], protocol),
                    base_url=f"http://127.0.0.1:{fixture.server_port}/v1",
                    api_key=KEY,
                    model="offline-fixture",
                    claim=covered_claim(),
                    effort="compare",
                    probe="digits",
                )
                for protocol in ("chat", "responses", "anthropic")
            ]
            config = settings.Settings(
                targets=targets,
                seed=SEED,
                suites=[*settings.DEEP, "messages"],
                repetitions=1,
                numeric_samples=40,
                swap_pairs=8,
                timeout_seconds=10,
            )
            with mock.patch.object(offline_acceptance, "fixture_answer", samples.respond):
                run = await execute(root, config)
            for item in run.record["audits"]:
                if item["suite"] == "swap":
                    assert item["count"] == 14 and item["status"] == "advantage"
                if item["suite"] == "dubias":
                    assert item["valid"] == 3
                if item["suite"] == "relay":
                    assert item["count"] == len(item["probes"]) == 8
        finally:
            fixture.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, required=True)
    asyncio.run(main(parser.parse_args().output))
