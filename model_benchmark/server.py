"""Loopback-only workbench. No live request is sent until Start is clicked."""

import argparse
import asyncio
import json
import pathlib
import re
import webbrowser
from urllib import parse

import fastapi
import pydantic
import uvicorn
from fastapi import responses
from fastapi import staticfiles

from model_benchmark import community
from model_benchmark import offline_review
from model_benchmark import packs
from model_benchmark import planning
from model_benchmark import runner
from model_benchmark import settings


class Workbench:
    def __init__(self, root: pathlib.Path):
        self.root = root
        self.config_path = root / "local" / "config.json"
        self.config = settings.Settings(suites=list(settings.SCREEN))
        if self.config_path.exists():
            self.config = settings.validate_settings(json.loads(self.config_path.read_text(encoding="utf-8")))
        self.active: runner.Run | None = None
        self.task: asyncio.Task | None = None
        self.preparing = False
        self.starting = False

    def merge(self, value: dict) -> settings.Settings:
        config = settings.validate_settings(value)
        for target in config.targets:
            if not target.api_key:
                for previous in self.config.targets:
                    if (target.label, target.base_url) == (previous.label, previous.base_url):
                        target.api_key = previous.api_key
        return config

    def save(self, config: settings.Settings, save_keys: bool) -> None:
        self.config = config
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        output = config.model_dump() if save_keys else settings.public_settings(config)
        temporary = self.config_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.config_path)


def build_app(root: pathlib.Path = settings.ROOT) -> fastapi.FastAPI:
    app = fastapi.FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.workbench = Workbench(root)
    app.middleware("http")(local_requests_only)
    app.add_api_route("/", index)
    app.add_api_route("/api/config", get_config)
    app.add_api_route("/api/config", save_config, methods=["POST"])
    app.add_api_route("/api/estimate", estimate, methods=["POST"])
    app.add_api_route("/api/start", start, methods=["POST"])
    app.add_api_route("/api/stop", stop, methods=["POST"])
    app.add_api_route("/api/status", status)
    app.add_api_route("/api/reports", reports)
    app.add_api_route("/api/reports/{identity}/{operation}", review_report, methods=["POST"])
    app.add_api_route("/api/community/prepare", prepare_community, methods=["POST"])
    app.add_api_route("/api/community/catalog", community_catalog)
    app.add_api_route("/reports/{identity}/{filename}", report_file)
    app.mount("/static", staticfiles.StaticFiles(directory=settings.ROOT / "web"), name="static")
    return app


async def local_requests_only(request: fastapi.Request, call_next):
    host = request.headers.get("host", "")
    if not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", host):
        return responses.JSONResponse({"error": "仅允许本机访问"}, status_code=403)
    if request.method == "POST":
        origin = request.headers.get("origin")
        if (origin and parse.urlsplit(origin).netloc != host) or request.headers.get("x-workbench") != "1":
            return responses.JSONResponse({"error": "请从本机评测页面操作"}, status_code=403)
        if int(request.headers.get("content-length", "0")) > 100000:
            return responses.JSONResponse({"error": "配置过大"}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
    return response


async def index():
    return responses.FileResponse(settings.ROOT / "web" / "index.html")


async def get_config(request: fastapi.Request):
    state = request.app.state.workbench
    return {
        "config": settings.public_settings(state.config),
        "presets": settings.PRESETS,
        "efforts": settings.EFFORTS,
        "suites": settings.SUITES,
        "key_configured": [target.label for target in state.config.targets if target.api_key],
    }


async def save_config(request: fastapi.Request):
    state = request.app.state.workbench
    try:
        body = await request.json()
        config = state.merge(body["config"])
        state.save(config, body.get("save_keys") is True)
        return {"ok": True}
    except (ValueError, KeyError, TypeError, pydantic.ValidationError) as exc:
        return responses.JSONResponse({"error": str(exc)}, status_code=400)


async def estimate(request: fastapi.Request):
    state = request.app.state.workbench
    try:
        body = await request.json()
        config = state.merge(body["config"])
        return await asyncio.to_thread(runner.estimate, config, state.root / "reports")
    except (ValueError, KeyError, TypeError, pydantic.ValidationError) as exc:
        return responses.JSONResponse({"error": str(exc)}, status_code=400)


async def start(request: fastapi.Request):
    state = request.app.state.workbench
    if state.starting or (state.task and not state.task.done()):
        return responses.JSONResponse({"error": "已有评测正在运行"}, status_code=409)
    if state.preparing:
        return responses.JSONResponse({"error": "社区工具仍在准备，请稍后运行"}, status_code=409)
    state.starting = True
    try:
        body = await request.json()
        config = settings.validate_settings(state.merge(body["config"]).model_dump(), require_keys=True)
        plan = await asyncio.to_thread(runner.estimate, config, state.root / "reports")
        planning.check(plan)
        state.save(config, body.get("save_keys") is True)
        state.active = runner.Run(config, state.root / "reports")
        state.task = asyncio.create_task(state.active.run())
        return {"id": state.active.identity}
    except (ValueError, KeyError, TypeError, pydantic.ValidationError) as exc:
        return responses.JSONResponse({"error": str(exc)}, status_code=400)
    finally:
        state.starting = False


async def stop(request: fastapi.Request):
    state = request.app.state.workbench
    if state.task and not state.task.done():
        state.task.cancel()
        await state.task
    return {"ok": True}


async def status(request: fastapi.Request):
    active = request.app.state.workbench.active
    return active.progress if active else {"status": "idle", "completed": 0, "total": 0, "current": ""}


async def reports(request: fastapi.Request):
    state = request.app.state.workbench
    directory = state.root / "reports"
    paths = {p.parent for pattern in ("*/report.html", "*/plan.json") for p in directory.glob(pattern)}
    result = []
    for path in sorted(paths, reverse=True):
        ready = (path / "report.html").is_file()
        if not ready and state.active and state.active.identity == path.name and not state.task.done():
            continue
        result.append({"id": path.name, "url": f"/reports/{path.name}/report.html" if ready else ""})
    return result


async def review_report(request: fastapi.Request, identity: str, operation: str):
    state = request.app.state.workbench
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", identity) or operation not in {"recover", "rescore"}:
        raise fastapi.HTTPException(404)
    if state.starting or state.preparing or (state.task and not state.task.done()):
        return responses.JSONResponse({"error": "有任务正在进行"}, status_code=409)
    state.preparing = True
    root = state.root / "reports"
    try:
        if operation == "recover":
            result = await asyncio.to_thread(offline_review.recover, root / identity)
        else:
            result = await asyncio.to_thread(offline_review.rescore, root / identity, root)
        return {"id": result}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return responses.JSONResponse({"error": str(exc)}, status_code=400)
    finally:
        state.preparing = False


async def report_file(request: fastapi.Request, identity: str, filename: str):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", identity) or filename not in {
        "report.html",
        "results.json",
        "requests.jsonl",
        "cases.json",
        "evidence.jsonl",
        "audits.jsonl",
        "progress.json",
        "challenges.json",
        "plan.json",
        "snapshot.json",
    }:
        raise fastapi.HTTPException(404)
    path = request.app.state.workbench.root / "reports" / identity / filename
    if not path.is_file():
        raise fastapi.HTTPException(404)
    return responses.FileResponse(path)


async def prepare_community(request: fastapi.Request):
    state = request.app.state.workbench
    if state.starting or state.preparing or (state.task and not state.task.done()):
        return responses.JSONResponse({"error": "有任务正在进行"}, status_code=409)
    state.preparing = True
    try:
        body = await request.json()
        proxy_config = settings.validate_settings({"proxy": body.get("proxy", "")})
        for name in body.get("tools", []):
            if name in packs.FILES:
                await packs.prepare(name, proxy_config.proxy)
                continue
            if name not in community.TOOLS:
                raise ValueError("未知工具")
            await community.prepare(name, proxy_config.proxy)
        return {"ok": True}
    except Exception as exc:
        return responses.JSONResponse({"error": str(exc)}, status_code=400)
    finally:
        state.preparing = False


async def community_catalog() -> dict:
    result: dict = {"tools": [], "meow": [], "candidates": {}}
    for name in packs.FILES:
        installed = await asyncio.to_thread(packs.installed, name)
        result["tools"].append({**packs.metadata(name), "installed": installed})
        if installed and name != "relay":
            candidates = await asyncio.to_thread(packs.candidates, name)
            result["candidates"][name] = sorted(set(candidates.values()))
    for name, (repo, revision, license_name) in community.TOOLS.items():
        directory = settings.ROOT / ".tools" / f"{name}-{revision}"
        installed = (directory / ".installed.json").exists()
        result["tools"].append(
            {
                "name": name,
                "installed": installed,
                "source": f"https://github.com/{repo}",
                "commit": revision,
                "license": license_name,
            }
        )
        if name == "meow" and installed:
            for package in community.meow_packages(directory):
                result["meow"].append(
                    {key: package[key] for key in ["mode", "family", "protocol", "models", "tiers", "version"]}
                )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18731)
    parser.add_argument("--open", action="store_true")
    arguments = parser.parse_args()
    if arguments.open:
        webbrowser.open(f"http://127.0.0.1:{arguments.port}")
    uvicorn.run(build_app(), host="127.0.0.1", port=arguments.port)


if __name__ == "__main__":
    main()
