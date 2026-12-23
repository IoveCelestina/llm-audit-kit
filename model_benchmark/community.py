"""Pinned upstream tools run locally; upstream verdicts stay separate from scores."""

import asyncio
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import pathlib
import shutil
import signal
import sqlite3
import sys
import typing
import uuid
import zipfile
from importlib import abc
from importlib import machinery
from importlib import util

import httpx

from model_benchmark import cases
from model_benchmark import settings
from model_benchmark import transport

TOOLS = {
    "modeltrace": ("xqy2006/ModelTrace", "6cd4a8ff0f3f4e49d6d6969dd2fbadfa1569fde2", "MIT"),
    "meow": ("chen-006/meow-llm-detector", "dc608d5c097abf96575d5b34f49952ddbd27c281", "PolyForm Noncommercial"),
    "veridrop": ("canarybyte/veridrop", "e87ed92ae37250f87a6503b321c0bc7109618008", "AGPL-3.0"),
    "quickcheck": ("som1ng/API-QuickCheck", "560575331ea75ab46fb0e64219f4fe757cdb46d4", "MIT"),
}

# Maintainer baselines shipped with the pinned meow commit. The v4.5.3
# bootstrap directory is historical and does not contain the current models.
MEOW_BASELINES = {
    ("gpt", "responses"): "meow-gpt-other-cap98-efficient--4.5.4-predictive.20261003.1.meow.json",
    ("claude", "anthropic"): "meow-claude-other-cap98-efficient--4.5.4-predictive.20260924.1.meow.json",
    ("gpt", "chat"): "meow-gpt-chat-compatible--4.5.4-chat.20261003.1.meow.json",
    ("claude", "chat"): "meow-claude-chat-compatible--4.5.4-chat.20260924.1.meow.json",
}


async def prepare(name: str, proxy: str = "") -> pathlib.Path:
    repository, revision = TOOLS[name][:2]
    destination = settings.ROOT / ".tools" / f"{name}-{revision}"
    if (destination / ".installed.json").exists():
        return destination
    async with httpx.AsyncClient(proxy=proxy or None, trust_env=False, follow_redirects=True, timeout=120) as client:
        response = await client.get(f"https://codeload.github.com/{repository}/zip/{revision}")
        response.raise_for_status()
    staging = destination.with_name(destination.name + ".partial-" + uuid.uuid4().hex[:8])
    staging.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for entry in archive.infolist():
            relative = pathlib.PurePosixPath(entry.filename)
            if ".." in relative.parts or relative.is_absolute():
                raise ValueError("不安全的上游归档路径")
            if len(relative.parts) < 2 or entry.is_dir():
                continue
            output = staging.joinpath(*relative.parts[1:])
            if not output.resolve().is_relative_to(staging.resolve()):
                raise ValueError("上游归档路径越界")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.read(entry))
    receipt = {
        "repository": repository,
        "commit": revision,
        "archive_sha256": hashlib.sha256(response.content).hexdigest(),
    }
    (staging / ".installed.json").write_text(json.dumps(receipt), encoding="utf-8")
    staging.rename(destination)
    return destination


def load_fingerprint(directory: pathlib.Path):
    spec = typing.cast(
        machinery.ModuleSpec,
        util.spec_from_file_location("modeltrace_fingerprint", directory / "fingerprint.py"),
    )
    module = util.module_from_spec(spec)
    typing.cast(abc.Loader, spec.loader).exec_module(module)
    return module


def meow_packages(directory: pathlib.Path) -> list[dict]:
    packages = []
    for (family, protocol), filename in MEOW_BASELINES.items():
        path = directory / "benchmarks" / "official" / filename
        value = json.loads(path.read_text(encoding="utf-8"))
        packages.append(
            {
                "path": str(path),
                "family": family,
                "protocol": protocol,
                "mode": value["mode"],
                "models": [model for model in value["models"] if not model.get("reference_only")],
                "id": value["id"],
                "version": value["version"],
                "tiers": value["tiers"],
            }
        )
    return packages


def select_meow_package(packages: list[dict], target: settings.Target) -> dict:
    for package in packages:
        if package["family"] == target.meow_family and package["protocol"] == target.protocol:
            if target.meow_claimed_model not in {model["id"] for model in package["models"]}:
                raise ValueError(f"{target.label}：meow 申报模型不在当前基准中，请从对应候选中选择")
            return package
    raise ValueError(f"{target.label}：meow 没有此基准族与接口协议的组合，请核对协议")


async def preflight(config: settings.Settings) -> list[dict]:
    plans = []
    for name in config.suites:
        if name not in TOOLS:
            continue
        directory = await prepare(name, config.proxy)
        if name == "quickcheck":
            if shutil.which("node") is None:
                raise ValueError("API-QuickCheck 需要本机安装 Node.js 18+")
            if config.proxy:
                raise ValueError("此版 API-QuickCheck CLI 不支持工作台的 HTTP 代理，请取消该套件或清空代理")
            for target in config.targets:
                if target.protocol != "responses" and not settings.api_base(target).endswith("/v1"):
                    raise ValueError(f"{target.label}：此版 API-QuickCheck 的 Chat/Messages 只支持 /v1 前缀")
        if name == "veridrop":
            if shutil.which("uv") is None:
                raise ValueError("Veridrop 需要本机安装 uv")
            for target in config.targets:
                if not settings.api_base(target).endswith("/v1"):
                    raise ValueError(f"{target.label}：此版 Veridrop 只支持 /v1 前缀")
        if name == "meow":
            packages = meow_packages(directory)
            for target in config.targets:
                package = select_meow_package(packages, target)
                plans.append(
                    {
                        "tool": name,
                        "target": target.label,
                        "mode": package["mode"],
                        "benchmark": package["version"],
                        "requests": sum(package["tiers"][config.meow_tier]["counts"].values()),
                    }
                )
    return plans


async def modeltrace(target: settings.Target, config: settings.Settings, directory: pathlib.Path) -> dict:
    fingerprint = load_fingerprint(directory)
    bank_path = directory / "data" / "unified_bank.json"
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    outputs = []
    exchanges = []
    challenges = fingerprint.generate_challenges(3)
    async with httpx.AsyncClient(proxy=config.proxy or None, trust_env=False, timeout=config.timeout_seconds) as client:
        for challenge in challenges:
            case = cases.task(
                identity=challenge["id"], category="modeltrace", title="整数指纹", prompt=challenge["prompt"]
            )
            response = await transport.request(client=client, target=target, case=case, config=config)
            exchanges.append(dataclasses.asdict(response))
            if response.complete and not response.error:
                outputs.append({**challenge, "text": response.text})
            if response.cancelled:
                break
    result = {
        "exchanges": exchanges,
        "challenges": challenges,
        "bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
        "note": "候选库内相对归因；概率不是身份认证。目标不在基准库时也可能指向已有候选。",
    }
    try:
        result["analysis"] = fingerprint.analyze_global_outputs(outputs, bank)
    except ValueError as exc:
        result["analysis_error"] = str(exc)
    return result


def process_environment(target: settings.Target, config: settings.Settings) -> dict[str, str]:
    allowed = ["SystemRoot", "WINDIR", "PATH", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HOME"]
    environment = {key: os.environ[key] for key in allowed if key in os.environ}
    environment.update(PYTHONIOENCODING="utf-8", UV_CACHE_DIR=str(settings.ROOT / ".tools" / "uv-cache"))
    environment.update(
        ANTHROPIC_API_KEY=target.api_key,
        OPENAI_API_KEY=target.api_key,
        APIQC_API_KEY=target.api_key,
        OPENROUTER_API_KEY=target.api_key,
    )
    if config.proxy:
        environment.update(HTTPS_PROXY=config.proxy, HTTP_PROXY=config.proxy)
    return environment


async def terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if sys.platform == "win32":
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/PID",
            str(process.pid),
            "/T",
            "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    else:
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()


async def external_process(
    command: list[str], directory: pathlib.Path, environment: dict, input_data: dict | None = None
) -> tuple[int, str]:
    options: dict[str, typing.Any] = {"start_new_session": True} if sys.platform != "win32" else {}
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=directory,
        env=environment,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        **options,
    )
    try:
        output, _ = await asyncio.wait_for(
            process.communicate(json.dumps(input_data).encode() if input_data is not None else None),
            timeout=7200,
        )
    except (asyncio.CancelledError, TimeoutError):
        await terminate(process)
        raise
    return typing.cast(int, process.returncode), output.decode("utf-8", errors="replace")


async def execute(name: str, target: settings.Target, config: settings.Settings, output: pathlib.Path) -> dict:
    repository, revision, license_name = TOOLS[name]
    target_id = hashlib.sha256(target.label.encode()).hexdigest()[:12]
    work = output / "community" / f"{name}-{target_id}"
    result: dict[str, typing.Any] = {
        "tool": name,
        "target": target.label,
        "status": "completed",
        "commit": revision,
        "source": f"https://github.com/{repository}/tree/{revision}",
        "license": license_name,
        "note": "独立上游套件，参数和评分口径独立，不计入内置 A/B 正确率；结论不能证明模型身份。",
    }
    try:
        directory = await prepare(name, config.proxy)
        if name == "modeltrace":
            result["data"] = await modeltrace(target, config, directory)
            if any(item["cancelled"] for item in result["data"]["exchanges"]):
                result["status"] = "cancelled"
            elif "analysis_error" in result["data"]:
                result["status"] = "insufficient"
                result["error"] = result["data"]["analysis_error"]
            elif result["data"]["analysis"]["used_outputs"] < 3:
                result["status"] = "partial"
            return result
        work.mkdir(parents=True)
        report_path = work / "result.json"
        input_data = None
        if name == "meow":
            package = select_meow_package(meow_packages(directory), target)
            input_data = {
                "target": {**target.model_dump(), "base_url": settings.api_base(target)},
                "package": package["path"],
                "tier": config.meow_tier,
                "output": str(report_path),
                "timeout": config.timeout_seconds,
            }
            command = [sys.executable, str(settings.ROOT / "community_worker.py"), str(directory)]
        elif name == "quickcheck":
            result["note"] += " 此版 CLI 使用上游固定请求超时，不受工作台的单请求超时设置控制。"
            node = shutil.which("node")
            if node is None:
                raise RuntimeError("API-QuickCheck 需要 Node.js 18+，未找到 node")
            command = [
                node,
                str(directory / "bin" / "apiqc.js"),
                "audit",
                "--model",
                target.model,
                "--base-url",
                settings.api_base(target),
                "--provider",
                {"chat": "openrouter", "responses": "openai", "anthropic": "anthropic"}[target.protocol],
                "--profile",
                "balanced",
                "--out",
                str(report_path),
            ]
        else:
            uv = shutil.which("uv")
            if uv is None:
                raise RuntimeError("Veridrop 需要 uv 安装独立环境，未找到 uv")
            command = [
                uv,
                "run",
                "--project",
                str(directory),
                "--no-dev",
                "--locked",
                "python",
                str(settings.ROOT / "veridrop_worker.py"),
            ]
            result[
                "note"
            ] += " 本地适配器将上游终端表格改为 JSON 输出，规避结构化问题列表的打印异常；检测与评分未改动。"
            if target.protocol == "responses":
                result["note"] += " Responses 使用上游 baseline 命令采样，接口由用户指定，不能视为官方身份认证。"
                command.extend(["openai", "baseline", "--wire-api", "responses", "--probe-set", "full"])
            else:
                command.extend(
                    [
                        "detect",
                        "--protocol",
                        "anthropic" if target.protocol == "anthropic" else "openai",
                        "--mode",
                        "standard",
                        "--max-concurrent",
                        "1",
                    ]
                )
            command.extend(
                [
                    "--base-url",
                    settings.api_base(target),
                    "--model",
                    target.model,
                    "--timeout",
                    str(config.timeout_seconds),
                    "--output",
                    str(report_path),
                ]
            )
        code, log = await external_process(
            command=command, directory=work, environment=process_environment(target, config), input_data=input_data
        )
        safe_log = settings.redact(log, [target.api_key])
        (work / "execution.log").write_text(safe_log, encoding="utf-8")
        result["exit_code"] = code
        if report_path.exists():
            data = settings.redact(json.loads(report_path.read_text(encoding="utf-8")), [target.api_key])
            report_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            result["data"] = data
            summarize_outcome(result)
        else:
            raise RuntimeError("上游工具没有生成报告：" + safe_log[-4000:])
        if code:
            result["status"] = "upstream_error"
            result["error"] = safe_log[-4000:]
    except asyncio.CancelledError:
        result["status"] = "cancelled"
        result["error"] = "执行已停止；上游尚未写出的结果无法恢复"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = settings.redact(f"{type(exc).__name__}: {exc}", [target.api_key])
    finally:
        if name == "meow":
            retain_meow_evidence(result=result, work=work, secrets=[target.api_key])
    return result


def export_meow_evidence(work: pathlib.Path, secrets: list[str]) -> dict:
    database = work / "result.sqlite3"
    with contextlib.closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        records = []
        for row in connection.execute(
            "SELECT a.attempt_id,a.session_id,a.job_id,a.attempt_no,a.status,r.body_json "
            "FROM attempts a JOIN retained_exchanges r ON r.attempt_id=a.attempt_id ORDER BY a.attempt_id"
        ):
            record = dict(row)
            record["exchange"] = json.loads(record.pop("body_json"))
            records.append(record)
        count = connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    evidence = settings.redact({"coverage": {"attempts": count, "retained": len(records)}, "records": records}, secrets)
    (work / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


def retain_meow_evidence(result: dict, work: pathlib.Path, secrets: list[str]) -> None:
    if not (work / "result.sqlite3").exists():
        return
    try:
        result["evidence"] = export_meow_evidence(work, secrets)
        for suffix in ["", "-wal", "-shm"]:
            (work / ("result.sqlite3" + suffix)).unlink(missing_ok=True)
    except (OSError, sqlite3.Error, ValueError) as exc:
        # Never discard the only copy when export fails; preserve cancellation semantics.
        if result["status"] != "cancelled":
            result["status"] = "error"
        result["error"] = settings.redact(f"meow 证据导出或清理失败，未清理的数据库保留供恢复：{exc}", secrets)


def summarize_outcome(result: dict) -> None:
    data = result["data"]
    if result["tool"] == "meow":
        progress = data["progress"]
        result["summary"] = f"有效样本 {progress['valid_samples']}/{progress['planned']}，请求错误 {progress['errors']}"
        if not progress["valid_samples"]:
            result["status"] = "insufficient"
        elif progress["errors"] or progress["valid_samples"] < progress["planned"]:
            result["status"] = "partial"
    elif result["tool"] == "veridrop":
        if data.get("run_error"):
            result["status"] = "upstream_error"
            result["error"] = data["run_error"]
        elif "probes" in data:
            summary = data["summary"]
            result["summary"] = (
                f"采样成功 {summary['ok_count']}/{summary['probe_count']}，"
                f"通过上游结构校验 {summary['passed_count']}"
            )
            if not summary["ok_count"]:
                result["status"] = "insufficient"
            elif summary["ok_count"] < summary["probe_count"]:
                result["status"] = "partial"
            elif summary["passed_count"] < summary["ok_count"]:
                result["status"] = "findings"
        else:
            result["summary"] = data.get("summary", "请查看逐项证据")
            outcomes = {item["status"] for item in data["results"]}
            if not outcomes.intersection({"pass", "fail"}):
                result["status"] = "insufficient"
            elif "error" in outcomes:
                result["status"] = "partial"
            elif "fail" in outcomes:
                result["status"] = "findings"
    elif result["tool"] == "quickcheck":
        runtime = data["runtime"]
        result["summary"] = f"上游记录 {runtime['attempts']} 次请求，成功返回比例 {runtime['successRate']:.1%}"
        if not runtime["attempts"] or not runtime["successRate"]:
            result["status"] = "insufficient"
        elif any(item["status"] == "fail" for item in data["protocol"]):
            result["status"] = "findings"
