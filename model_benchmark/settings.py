"""Validated user configuration. Secrets never enter exported settings."""

import pathlib
import typing
from urllib import parse

import pydantic

ROOT = pathlib.Path(__file__).resolve().parent
SUITES = {
    "dubias": "Dubias 数字指纹",
    "relay": "腾讯 C · 协议检查",
    "messages": "Messages 结构与连续性",
    "reasoning": "动态推理题",
    "swap": "SWAP 档位对照",
    "numeric": "腾讯 A · 单数字分布",
    "pamela": "腾讯 D · PAMELA",
    "legacy": "历史文本与图片",
    "protocol": "工具与协议",
    "code": "代码生成与修复",
    "context": "长上下文",
    "modeltrace": "ModelTrace 指纹",
    "meow": "meow 分布指纹",
    "veridrop": "Veridrop",
    "quickcheck": "API-QuickCheck",
}
ENDPOINTS = {"chat": "/chat/completions", "responses": "/responses", "anthropic": "/messages"}
SCREEN = ["dubias", "relay"]
STANDARD = [*SCREEN, "protocol", "reasoning", "swap"]
DEEP = [*STANDARD, "numeric", "pamela"]
PRESETS = {"screen": SCREEN, "standard": STANDARD, "deep": DEEP}
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
TOKEN_FIELDS = {"max_tokens", "max_completion_tokens", "max_output_tokens"}


class Target(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", hide_input_in_errors=True)
    label: str = pydantic.Field(min_length=1, max_length=100)
    group: str = pydantic.Field(default="同模型对照", min_length=1, max_length=100)
    base_url: str
    protocol: typing.Literal["chat", "responses", "anthropic"] = "chat"
    model: str = pydantic.Field(min_length=1, max_length=200)
    claim: str = pydantic.Field(default="", max_length=200)
    baseline: typing.Literal["public", "collect", "compare"] = "public"
    effort: typing.Literal["off", "compare", "control"] = "off"
    low: str = "low"
    high: str = "high"
    probe: typing.Literal["auto", "digits", "nim", "permutation"] = "auto"
    difficulty: int = pydantic.Field(default=2, ge=1, le=3)
    api_key: str = pydantic.Field(default="", max_length=2000, repr=False)
    parameters: dict[str, typing.Any] = pydantic.Field(default_factory=dict)
    vision: bool = True
    meow_family: typing.Literal["gpt", "claude"] = "gpt"
    meow_claimed_model: str = ""


class Settings(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", hide_input_in_errors=True)
    targets: list[Target] = pydantic.Field(default_factory=list, max_length=16)
    suites: list[str] = pydantic.Field(default_factory=lambda: ["legacy", "protocol", "code", "context"])
    repetitions: int = pydantic.Field(default=3, ge=1, le=20)
    seed: int = pydantic.Field(default=20261030, ge=0, le=2147483647)
    timeout_seconds: int = pydantic.Field(default=180, ge=10, le=1800)
    max_output_tokens: int = pydantic.Field(default=8192, ge=256, le=131072)
    request_limit: int = pydantic.Field(default=2000, ge=1, le=50000)
    output_limit: int = pydantic.Field(default=5000000, ge=1, le=2000000000)
    swap_pairs: int = pydantic.Field(default=40, ge=7, le=200)
    numeric_samples: int = pydantic.Field(default=100, ge=40, le=500)
    pamela_repetitions: int = pydantic.Field(default=10, ge=10, le=30)
    context_tokens: list[int] = pydantic.Field(default_factory=lambda: [4096, 16384, 65536])
    proxy: str = ""
    meow_noncommercial: bool = False
    meow_tier: typing.Literal["low", "medium", "high"] = "high"


def validate_settings(value: dict, require_keys: bool = False) -> Settings:
    config = Settings.model_validate(value)
    if not config.suites or set(config.suites) - SUITES.keys():
        raise ValueError("请选择有效测试套件")
    if len(config.suites) != len(set(config.suites)):
        raise ValueError("测试套件不能重复")
    if not config.context_tokens or any(
        not isinstance(n, int) or not 512 <= n <= 200000 for n in config.context_tokens
    ):
        raise ValueError("上下文长度必须为 512～200000 token 的整数")
    if len(set(config.context_tokens)) != len(config.context_tokens):
        raise ValueError("上下文长度不能重复")
    if len(config.context_tokens) > 6:
        raise ValueError("最多配置 6 个上下文长度")
    labels = [target.label for target in config.targets]
    if len(labels) != len(set(labels)):
        raise ValueError("渠道名称不能重复；推理档位请使用不同名称")
    if require_keys and not config.targets:
        raise ValueError("请至少配置一个渠道")
    reserved = {
        "model",
        "messages",
        "input",
        "stream",
        "tools",
        "tool_choice",
        "system",
        "response_format",
        "instructions",
        "previous_response_id",
        "conversation",
        "background",
        "truncation",
        "best_of",
        "max_new_tokens",
    }
    for target in config.targets:
        if not target.label.strip() or not target.model.strip():
            raise ValueError("渠道名称和请求型号不能为空")
        if target.baseline != "public" and not target.claim.strip():
            raise ValueError(f"{target.label}：采集或使用本地基线必须指定精确的申报型号")
        if target.low not in EFFORTS or target.high not in EFFORTS:
            raise ValueError(f"{target.label}：推理档位无效")
        if target.effort == "compare" and EFFORTS.index(target.high) <= EFFORTS.index(target.low):
            raise ValueError(f"{target.label}：高档必须高于低档，同档盲测请使用对照模式")
        if "swap" in config.suites and target.effort != "off":
            thinking = target.parameters.get("thinking", {})
            if target.protocol != "chat" and "reasoning_effort" in target.parameters:
                raise ValueError(f"{target.label}：reasoning_effort 仅适用于 Chat 档位对照")
            if target.protocol != "responses" and "reasoning" in target.parameters:
                raise ValueError(f"{target.label}：请移除与档位对照冲突的 reasoning 扩展参数")
            if isinstance(thinking, dict) and thinking.get("type") == "disabled":
                raise ValueError(f"{target.label}：启用档位对照时不能关闭 thinking")
            if target.protocol == "anthropic" and thinking and thinking != {"type": "adaptive"}:
                raise ValueError(f"{target.label}：Messages 档位对照需要 adaptive thinking")
            if target.protocol == "responses" and not isinstance(target.parameters.get("reasoning", {}), dict):
                raise ValueError(f"{target.label}：Responses 的 reasoning 必须为 JSON 对象")
        parsed = parse.urlsplit(target.base_url)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError(f"{target.label}：Base URL 必须为不含凭据的 HTTP(S) 地址")
        if parsed.query or parsed.fragment:
            raise ValueError(f"{target.label}：Base URL 不能包含查询参数或片段")
        if parsed.port == 0 or any(ord(character) < 33 for character in target.base_url) or "\\" in target.base_url:
            raise ValueError(f"{target.label}：Base URL 端口或字符无效")
        for protocol, suffix in ENDPOINTS.items():
            if target.base_url.rstrip("/").endswith(suffix) and protocol != target.protocol:
                raise ValueError(f"{target.label}：地址中的接口路径与所选协议不一致")
        if reserved.intersection(target.parameters):
            raise ValueError(f"{target.label}：扩展参数不能覆盖题目、工具、流式设置或引入历史会话/自动截断")
        if target.parameters.get("n", 1) != 1:
            raise ValueError(f"{target.label}：每次请求只允许生成一个候选（n=1）")
        token_fields = TOKEN_FIELDS & target.parameters.keys()
        supported = (
            {"max_tokens", "max_completion_tokens"}
            if target.protocol == "chat"
            else {"max_output_tokens" if target.protocol == "responses" else "max_tokens"}
        )
        if len(token_fields) > 1 or token_fields - supported:
            raise ValueError(f"{target.label}：输出上限参数冲突或不适用于当前协议")
        for field in token_fields:
            amount = target.parameters[field]
            if not isinstance(amount, int) or isinstance(amount, bool) or not 1 <= amount <= 131072:
                raise ValueError(f"{target.label}：{field} 必须为 1～131072 的整数")
        for field in ["text", "output_config", "stream_options", "thinking"]:
            if field in target.parameters and not isinstance(target.parameters[field], dict):
                raise ValueError(f"{target.label}：{field} 必须为 JSON 对象")
        if require_keys and not target.api_key.strip():
            raise ValueError(f"{target.label}：请填写 API Key")
        if require_keys and "meow" in config.suites and not target.meow_claimed_model:
            raise ValueError(f"{target.label}：meow 需要选择基准中的申报模型")
    if require_keys and "meow" in config.suites and not config.meow_noncommercial:
        raise ValueError("meow 使用 PolyForm Noncommercial 许可；请确认用途符合该许可后启用")
    if config.proxy:
        parsed = parse.urlsplit(config.proxy)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("代理地址必须为不含凭据的 HTTP(S) 地址")
    return config


def api_base(target: Target) -> str:
    base = target.base_url.rstrip("/")
    suffix = ENDPOINTS[target.protocol]
    if base.endswith(suffix):
        base = base[: -len(suffix)]
    if not parse.urlsplit(base).path:
        base += "/v1"
    return base


def public_settings(config: Settings) -> dict:
    result = config.model_dump()
    for target in result["targets"]:
        target["api_key"] = ""
    return result


def redact(value: typing.Any, secrets: list[str]) -> typing.Any:
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {redact(key, secrets): redact(item, secrets) for key, item in value.items()}
    return value
