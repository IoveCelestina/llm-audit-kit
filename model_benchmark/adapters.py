"""Credential-free workers for the pinned Tencent modules and strict local Dubias analysis."""

import asyncio
import contextlib
import functools
import json
import os
import sys
import typing

import lmfpd

from model_benchmark import packs
from model_benchmark import planning
from model_benchmark import settings
from model_benchmark import transport

API_TYPES = {"chat": "openai", "responses": "openai-responses", "anthropic": "anthropic"}
WireSender = typing.Callable[[dict | None, str], typing.Awaitable[transport.Response]]


@functools.lru_cache(maxsize=1)
def detector() -> lmfpd.Detector:
    return lmfpd.load(source=str(packs.DATA))


def dubias(outputs: list, candidate: str) -> dict:
    engine = detector()
    analysis = engine.analyze(outputs, strict=True)
    ranking = analysis["results"]
    rank = next((i for i, row in enumerate(ranking, 1) if row["model"] == candidate), None)
    decision = analysis["decision"]
    if decision == "scored":
        detail = f"申报型号排名 {rank}" if rank else "未收录申报型号，仅展示库内排序"
        if not candidate:
            decision = "unlisted"
        elif candidate == "gpt-6-astra":
            detail += " · Astra 与 6.1 Sol 共用候选"
    else:
        detail = "数字序列形态异常" if decision == "not_model" else "三条挑战未全部有效"
    return {
        "status": decision,
        "detail": detail,
        "first": ranking[0]["display_name"] if ranking else "",
        "valid": analysis["used_outputs"],
        "rank": rank,
        "top": ranking[:2],
        "build": engine.built_at,
        "candidates": len(set(packs.candidates("dubias").values())),
        "analysis": {k: v for k, v in analysis.items() if k != "results"},
    }


@contextlib.asynccontextmanager
async def worker(suite: str) -> typing.AsyncIterator[asyncio.subprocess.Process]:
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "PATH", "TEMP", "TMP") if k in os.environ}
    env.update(PYTHONIOENCODING="utf-8", PYTHONPATH=str(packs.CHECKER.parent), PYTHONNOUSERSITE="1")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-P",
        str(settings.ROOT / f"{suite}_worker.py"),
        cwd=settings.ROOT,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=2**22,
    )
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()


async def score(suite: str, job: dict) -> dict:
    async with worker(suite) as process:
        output, error = await asyncio.wait_for(process.communicate(json.dumps(job).encode()), timeout=120)
        if process.returncode:
            raise ValueError(error.decode(errors="replace")[-1500:])
        return json.loads(output)


def relay_body(target: settings.Target, config: settings.Settings, name: str, data: dict | None) -> dict | None:
    if name == "models" and data is None:
        return None
    if not data or data.get("model") != target.model or name == "models":
        raise ValueError("协议探测尝试替换请求型号或切换请求类型")
    body = {**target.parameters, **data}
    maximum = min(planning.limit(target.parameters, config.max_output_tokens), planning.RELAY_LIMITS[name])
    field = "max_output_tokens" if target.protocol == "responses" else "max_tokens"
    if "max_completion_tokens" in target.parameters:
        body.pop("max_tokens")
        field = "max_completion_tokens"
    body[field] = maximum
    return body


async def relay(target: settings.Target, config: settings.Settings, send: WireSender) -> dict:
    async with worker("relay") as process:
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("无法建立协议检查进程管道")
        packet = {"seed": config.seed, "api": API_TYPES[target.protocol], "model": target.model}
        failures = []
        for name in planning.RELAY_LIMITS:
            process.stdin.write(json.dumps(packet).encode() + b"\n")
            await process.stdin.drain()
            line = await asyncio.wait_for(process.stdout.readline(), timeout=30)
            if not line:
                _, error = await process.communicate()
                raise ValueError(error.decode(errors="replace")[-1500:])
            probe = json.loads(line)
            if probe["probe"] != name:
                raise ValueError("协议探测顺序与冻结计划不符")
            body = relay_body(target, config, name, data=probe["body"])
            result = await send(body, name)
            if result.error:
                failures.append(name)
            packet = {
                "body": result.raw_body,
                "status": result.http_status,
                "error": result.error,
            }
            packet = settings.redact(packet, [t.api_key for t in config.targets])
        output, error = await asyncio.wait_for(process.communicate(json.dumps(packet).encode()), timeout=30)
        if process.returncode:
            raise ValueError(error.decode(errors="replace")[-1500:])
    analysis = json.loads(output)
    valid = sum(probe["ok"] and probe["name"] not in failures for probe in analysis["probes"])
    return {
        **analysis,
        "valid": valid,
        "failures": failures,
        "status": "partial" if failures else "findings" if analysis["findings"] or valid < 8 else "checked",
        "detail": f"{valid}/8 项通过 · {len(analysis['findings'])} 条线索",
    }
