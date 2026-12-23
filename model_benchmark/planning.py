"""Preflight, caps and comparable reference batches shared by the CLI runner and HTTP preview."""

import dataclasses
import hashlib
import json
import pathlib

from model_benchmark import community
from model_benchmark import effort
from model_benchmark import packs
from model_benchmark import settings
from model_benchmark import transport

AUDITS = ("dubias", "relay", "messages", "swap", "numeric", "pamela")
RELAY_LIMITS = {
    "models": 0,
    "liveness": 512,
    "identity": 512,
    "glitch_fingerprint": 1536,
    "token_delta": 5,
    "echo_rewrite": 512,
    "stream_integrity": 512,
    "context_canary": 512,
}
VERSION = "2.0.0"


def limit(parameters: dict, default: int) -> int:
    for key in settings.TOKEN_FIELDS:
        if key in parameters:
            return parameters[key]
    return default


def sampling_target(
    target: settings.Target, config: settings.Settings, suite: str, *, candidate: str = ""
) -> settings.Target:
    params = {key: val for key, val in target.parameters.items() if key not in settings.TOKEN_FIELDS}
    cap = limit(target.parameters, config.max_output_tokens)
    if suite == "pamela":
        params.update(temperature=1.0, reasoning={"enabled": False}, usage={"include": True})
        cap = min(16, cap)
    if suite == "numeric":
        if target.protocol == "chat":
            params["temperature"] = 1.0
        if target.baseline == "public" and candidate and packs.numeric_profiles()[candidate]:
            params["thinking"] = {"type": "disabled"}
            cap = min(100, cap)
        else:
            cap = min(2048, cap)
    field = "max_output_tokens" if target.protocol == "responses" else "max_tokens"
    if target.protocol == "chat" and "max_completion_tokens" in target.parameters:
        field = "max_completion_tokens"
    params[field] = cap
    return target.model_copy(update={"parameters": params})


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reference_key(target: settings.Target, suite: str, config: settings.Settings) -> str:
    sampler = sampling_target(target, config, suite)
    return digest([VERSION, packs.TENCENT, suite, packs.claim(target), sampler.protocol, sampler.parameters])


def latest_reference(root: pathlib.Path, key: str) -> pathlib.Path | None:
    return next(iter(sorted((root / "references" / key).glob("*.json"), reverse=True)), None)


@dataclasses.dataclass
class Item:
    target: str
    suite: str
    requests: int = 0
    tokens: int = 0
    candidate: str = ""
    skip: str = ""
    reference: str = ""
    condition: str = ""

    def omit(self, reason: str) -> None:
        self.skip = reason
        self.requests = 0
        self.tokens = 0


def audit_item(config: settings.Settings, target: settings.Target, suite: str, ready: bool, root: pathlib.Path) -> Item:
    item = Item(target.label, suite)
    cap = limit(target.parameters, config.max_output_tokens)
    if suite == "relay":
        item.requests = len(RELAY_LIMITS)
        item.tokens = sum(min(cap, maximum) for maximum in RELAY_LIMITS.values())
    elif suite == "messages":
        if target.protocol != "anthropic":
            item.omit("仅适用于 Messages 协议")
        else:
            item.requests, item.tokens = 2, 2 * cap
    elif suite == "swap":
        if target.effort == "off":
            item.omit("渠道未启用档位对照")
        else:
            item.requests = effort.pair_budget(target, config) * 2
            item.tokens = cap * item.requests
            high = target.low if target.effort == "control" else target.high
            mode = "校准 9 对" if target.probe == "auto" else f"{target.probe} L{target.difficulty}"
            item.condition = f"{target.low} / {high} · {mode} · 正式最多 {config.swap_pairs} 对"
    elif suite == "dubias":
        item.requests, item.tokens = 3, 3 * cap
        if ready:
            item.candidate = packs.candidates(suite).get(packs.claim(target), "")
    else:
        item.requests = config.numeric_samples if suite == "numeric" else 40 * config.pamela_repetitions
        if (suite == "pamela" or target.baseline == "public") and target.protocol != "chat":
            item.omit("公开分布按 Chat 采集，当前协议不匹配" if suite == "numeric" else "PAMELA 仅支持 Chat")
        elif "seed" in target.parameters:
            item.omit("分布采样需要独立回答，请移除扩展参数中的固定 seed")
        elif suite == "pamela" and any(
            field in target.parameters for field in ("thinking", "reasoning_effort", "max_completion_tokens")
        ):
            item.omit("PAMELA 要求关闭推理且使用 max_tokens，请移除冲突参数")
        elif target.baseline == "compare":
            key = reference_key(target, suite, config)
            reference = latest_reference(root, key)
            if reference is None:
                item.omit("缺少同型号、协议、参数和版本的独立参考批次")
            else:
                item.reference = reference.name
                item.candidate = packs.claim(target)
        elif target.baseline == "collect":
            item.candidate = packs.claim(target)
            item.condition = "采集可信参考 · " + item.candidate
        elif ready:
            item.candidate = packs.candidates(suite).get(packs.claim(target), "")
            if not item.candidate:
                item.omit("未收录该版本或缺少完整参考单元")
            elif any(k in target.parameters for k in ("top_p", "top_k", "reasoning_effort", "thinking", "reasoning")):
                item.omit("公开分布需固定采样参数，请移除扩展采样与推理设置，或改用同条件本地基线")
        if not item.skip:
            sampler = sampling_target(target, config, suite, candidate=item.candidate)
            maximum = limit(sampler.parameters, cap)
            item.tokens = item.requests * maximum
            if target.baseline == "public" and item.candidate:
                disabled = " · 关闭推理" if suite == "pamela" or "thinking" in sampler.parameters else ""
                item.condition = f"{item.candidate} · 温度 1 · 上限 {maximum}{disabled}"
    return item


def build(config: settings.Settings, selected: list[dict], root: pathlib.Path) -> dict:
    ready = {suite: packs.installed(suite) for suite in config.suites if suite in packs.FILES}
    items = []
    for target in config.targets:
        counts: dict[str, int] = {}
        for case in selected:
            suite = "legacy" if case["category"] == "vision" else case["category"]
            counts.setdefault(suite, 0)
            if not transport.skip_reason(target, case):
                counts[suite] += (2 if case["grader"] == "roundtrip" else 1) * config.repetitions
        for name, count in counts.items():
            items.append(
                Item(target.label, name, count, tokens=count * limit(target.parameters, config.max_output_tokens))
            )
        for name in AUDITS:
            if name in config.suites:
                items.append(audit_item(config, target, name, ready=ready.get(name, True), root=root))
    requests = sum(item.requests for item in items)
    tokens = sum(item.tokens for item in items)
    problems = []
    if requests > config.request_limit:
        problems.append(f"需要最多 {requests:,} 次请求，超过预算 {config.request_limit:,}")
    if tokens > config.output_limit:
        problems.append(f"输出上限合计 {tokens:,} token，超过预算 {config.output_limit:,}")
    for suite, available in ready.items():
        if not available and any(item.requests for item in items if item.suite == suite):
            problems.append(f"请先准备并校验 {settings.SUITES[suite]} 的固定资源")
    return {
        "items": [dataclasses.asdict(item) for item in items],
        "case_count": len(selected),
        "request_ceiling": requests,
        "output_ceiling": tokens,
        "problems": problems,
        "packs": [packs.metadata(suite) for suite in ready if ready[suite]],
        "community": [suite for suite in config.suites if suite in community.TOOLS],
        "note": "按串行无重试计算，包含校准与工具第二轮。旧社区工具单独执行，不计入上述预算。",
    }


def check(plan: dict) -> None:
    if plan["problems"]:
        raise ValueError(" · ".join(plan["problems"]))
