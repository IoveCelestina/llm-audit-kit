"""Native wire protocols, complete SSE evidence and visible-text latency."""

import asyncio
import copy
import dataclasses
import json
import time
import typing

import httpx

from model_benchmark import settings

# Anthropic's native forced-tool restrictions, checked against its tool-use docs.
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
ANTHROPIC_UNFORCED_MODELS = {
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-mythos-5-1",
}


def skip_reason(target: settings.Target, case: dict) -> str:
    if case.get("vision") and not target.vision:
        return "渠道配置声明不支持图片"
    if not case.get("required") or target.protocol != "anthropic":
        return ""
    if target.parameters.get("thinking", {}).get("type") == "enabled":
        return "手动 extended thinking 不支持强制工具选择；该题跳过，不计入评分"
    model = target.model.rsplit("/", 1)[-1].lower().replace(".", "-")
    if any(model == name or model.startswith(name + "-") for name in ANTHROPIC_UNFORCED_MODELS):
        return "该模型不支持原生强制工具选择；该题跳过，不计入评分"
    return ""


@dataclasses.dataclass
class Response:
    text: str = ""
    reasoning: str = ""
    calls: list[dict] = dataclasses.field(default_factory=list)
    raw: list[dict] = dataclasses.field(default_factory=list)
    raw_body: str = ""
    usage: dict = dataclasses.field(default_factory=dict)
    first_event_seconds: float | None = None
    first_text_seconds: float | None = None
    first_tool_seconds: float | None = None
    total_seconds: float = 0
    finish_reason: str = ""
    response_model: str = ""
    request_id: str = ""
    response_id: str = ""
    http_status: int | None = None
    complete: bool = False
    cancelled: bool = False
    error: str = ""
    request: dict = dataclasses.field(default_factory=dict)
    native_output: list[dict] = dataclasses.field(default_factory=list)


def endpoint(target: settings.Target) -> str:
    return settings.api_base(target) + settings.ENDPOINTS[target.protocol]


def payload(target: settings.Target, case: dict, max_tokens: int) -> dict:
    messages = case["messages"]
    body: dict[str, typing.Any] = {"model": target.model, "stream": case["stream"]}
    if target.protocol == "chat":
        token_field = "max_completion_tokens" if "max_completion_tokens" in target.parameters else "max_tokens"
        body.update(messages=messages)
        body[token_field] = max_tokens
        if case["stream"]:
            body["stream_options"] = {"include_usage": True}
        if case.get("tools"):
            body["tools"] = [{"type": "function", "function": tool} for tool in case["tools"]]
    elif target.protocol == "responses":
        body["max_output_tokens"] = max_tokens
        body["input"] = responses_messages(messages)
        if case.get("tools"):
            body["tools"] = [{"type": "function", **tool} for tool in case["tools"]]
    else:
        body["max_tokens"] = max_tokens
        body["system"] = "\n".join(message["content"] for message in messages if message["role"] == "system")
        body["messages"] = anthropic_messages(messages)
        if case.get("tools"):
            body["tools"] = [
                {"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}
                for tool in case["tools"]
            ]
    body.update(target.parameters)
    if case.get("required"):
        body["tool_choice"] = {"type": "any"} if target.protocol == "anthropic" else "required"
    if case.get("schema"):
        schema = {"name": "answer", "strict": True, "schema": case["schema"]}
        if target.protocol == "chat":
            body["response_format"] = {"type": "json_schema", "json_schema": schema}
        elif target.protocol == "responses":
            body["text"] = {**body.get("text", {}), "format": {"type": "json_schema", **schema}}
        else:
            body["output_config"] = {
                **body.get("output_config", {}),
                "format": {"type": "json_schema", "schema": case["schema"]},
            }
    return body


def responses_messages(messages: list[dict]) -> list[dict]:
    result = []
    for message in messages:
        if "native_output" in message:
            result.extend(message["native_output"])
        elif message["role"] == "tool":
            result.append(
                {"type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"]}
            )
        elif message.get("tool_calls"):
            result.extend(
                {"type": "function_call", "call_id": call["id"], **call["function"]} for call in message["tool_calls"]
            )
        elif isinstance(message["content"], list):
            content = []
            for part in message["content"]:
                if part["type"] == "text":
                    content.append({"type": "input_text", "text": part["text"]})
                else:
                    content.append({"type": "input_image", "image_url": part["image_url"]["url"]})
            result.append({"role": message["role"], "content": content})
        else:
            result.append(message)
    return result


def anthropic_messages(messages: list[dict]) -> list[dict]:
    result = []
    for message in messages:
        if message["role"] == "system":
            continue
        if "native_output" in message:
            result.append({"role": "assistant", "content": message["native_output"]})
        elif message["role"] == "tool":
            result.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": message["content"]}
                    ],
                }
            )
        elif message.get("tool_calls"):
            blocks = [
                {
                    "type": "tool_use",
                    "id": call["id"],
                    "name": call["function"]["name"],
                    "input": json.loads(call["function"]["arguments"]),
                }
                for call in message["tool_calls"]
            ]
            result.append({"role": "assistant", "content": blocks})
        elif isinstance(message["content"], list):
            blocks = []
            for part in message["content"]:
                if part["type"] == "text":
                    blocks.append(part)
                else:
                    header, data = part["image_url"]["url"].split(",", 1)
                    blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "data": data, "media_type": header[5:].split(";")[0]},
                        }
                    )
            result.append({"role": message["role"], "content": blocks})
        else:
            result.append(message)
    return result


class Collector:
    def __init__(self, protocol: str, response: Response):
        self.protocol = protocol
        self.response = response
        self.tool_parts: dict[str, dict] = {}
        self.native_blocks: dict[str, dict] = {}
        self.ended = False

    def event(self, data: dict, elapsed: float) -> None:
        result = self.response
        result.raw.append(data)
        if self.ended:
            raise ValueError("终止事件之后仍收到数据")
        if result.first_event_seconds is None:
            result.first_event_seconds = elapsed
        if data.get("error"):
            raise ValueError(json.dumps(data["error"], ensure_ascii=False))
        if self.protocol == "chat":
            result.response_model = data.get("model", result.response_model)
            result.response_id = data.get("id", result.response_id)
            if data.get("usage"):
                result.usage.update(data["usage"])
            choices = data.get("choices", [])
            if len(choices) > 1:
                raise ValueError("接口返回了多个候选，不能合并评分")
            for choice in choices:
                delta = choice.get("delta", choice.get("message", {}))
                self.text(delta.get("content") or "", elapsed)
                result.reasoning += delta.get("reasoning_content") or ""
                for index, call in enumerate(delta.get("tool_calls", [])):
                    identity = str(call.get("index", call.get("id", index)))
                    if "index" not in call and "id" not in call and len(self.tool_parts) == 1:
                        identity = next(iter(self.tool_parts))
                    self.tool(
                        identity=identity, call_id=call.get("id", ""), delta=call.get("function", {}), elapsed=elapsed
                    )
                if choice.get("finish_reason"):
                    result.finish_reason = choice["finish_reason"]
        elif self.protocol == "responses":
            self.responses_event(data, elapsed)
        else:
            self.anthropic_event(data, elapsed)

    def text(self, content: str, elapsed: float) -> None:
        if content:
            if self.response.first_text_seconds is None:
                self.response.first_text_seconds = elapsed
            self.response.text += content

    def tool(self, identity: str, call_id: str, delta: dict, elapsed: float) -> None:
        if self.response.first_tool_seconds is None:
            self.response.first_tool_seconds = elapsed
        part = self.tool_parts.setdefault(identity, {"id": call_id, "name": "", "arguments": ""})
        if call_id:
            part["id"] = call_id
        part["name"] += delta.get("name", "")
        part["arguments"] += delta.get("arguments", "")

    def responses_event(self, data: dict, elapsed: float) -> None:
        kind = data.get("type", "")
        if kind == "response.output_text.delta":
            self.text(data["delta"], elapsed)
        elif kind == "response.reasoning_summary_text.delta":
            self.response.reasoning += data["delta"]
        elif kind == "response.output_item.added" and data["item"]["type"] == "function_call":
            item = data["item"]
            self.tool(identity=item["id"], call_id=item["call_id"], delta={"name": item["name"]}, elapsed=elapsed)
        elif kind == "response.function_call_arguments.delta":
            self.tool(identity=data["item_id"], call_id="", delta={"arguments": data["delta"]}, elapsed=elapsed)
        elif (
            kind in {"response.completed", "response.incomplete", "response.failed"} or data.get("object") == "response"
        ):
            final = data.get("response", data)
            self.response.native_output = final.get("output", [])
            self.ended = True
            self.response.complete = final["status"] == "completed"
            self.response.finish_reason = final["status"]
            self.response.usage = final.get("usage") or {}
            self.response.response_model = final.get("model", "")
            self.response.response_id = final.get("id", "")
            if final.get("error"):
                self.response.error = json.dumps(final["error"], ensure_ascii=False)
            if not self.response.text:
                for item in final.get("output", []):
                    for content in item.get("content", []):
                        if content.get("type") == "output_text":
                            self.text(content["text"], elapsed)
            final_calls = [item for item in final.get("output", []) if item["type"] == "function_call"]
            if final_calls:
                self.tool_parts.clear()
                for item in final_calls:
                    self.tool(identity=item["id"], call_id=item["call_id"], delta=item, elapsed=elapsed)

    def anthropic_event(self, data: dict, elapsed: float) -> None:
        kind = data.get("type", "")
        if kind in {"message_start", "message"}:
            message = data.get("message", data)
            self.response.usage.update(message.get("usage", {}))
            self.response.response_model = message.get("model", "")
            self.response.response_id = message.get("id", "")
            if kind == "message":
                self.response.native_output = message.get("content", [])
                for index, content in enumerate(message.get("content", [])):
                    self.anthropic_block(str(index), content, elapsed)
                self.response.finish_reason = message.get("stop_reason", "")
                self.response.complete = bool(self.response.finish_reason)
        elif kind == "content_block_start":
            self.native_blocks[str(data["index"])] = copy.deepcopy(data["content_block"])
            self.anthropic_block(str(data["index"]), data["content_block"], elapsed)
        elif kind == "content_block_delta":
            delta = data["delta"]
            block = self.native_blocks.get(str(data["index"]))
            if block is not None:
                for field in ["text", "thinking", "signature"]:
                    if field in delta:
                        block[field] = block.get(field, "") + delta[field]
            self.text(delta.get("text", ""), elapsed)
            self.response.reasoning += delta.get("thinking", "")
            if "partial_json" in delta:
                self.tool(
                    identity=str(data["index"]), call_id="", delta={"arguments": delta["partial_json"]}, elapsed=elapsed
                )
        elif kind == "message_delta":
            self.response.finish_reason = data["delta"].get("stop_reason", "")
            self.response.usage.update(data.get("usage", {}))
        elif kind == "message_stop":
            self.ended = True
            self.response.complete = bool(self.response.finish_reason)
            for identity, block in self.native_blocks.items():
                if block["type"] == "tool_use":
                    block["input"] = json.loads(self.tool_parts[identity]["arguments"] or "{}")
            self.response.native_output = list(self.native_blocks.values())

    def anthropic_block(self, identity: str, block: dict, elapsed: float) -> None:
        if block["type"] == "text":
            self.text(block.get("text", ""), elapsed)
        elif block["type"] == "thinking":
            self.response.reasoning += block.get("thinking", "")
        elif block["type"] == "tool_use":
            arguments = json.dumps(block["input"]) if block.get("input") else ""
            self.tool(
                identity=identity,
                call_id=block["id"],
                delta={"name": block["name"], "arguments": arguments},
                elapsed=elapsed,
            )


async def request(
    client: httpx.AsyncClient, target: settings.Target, case: dict, config: settings.Settings
) -> Response:
    return await send(client, target, payload(target, case, config.max_output_tokens), config=config)


async def send(
    client: httpx.AsyncClient, target: settings.Target, body_data: dict | None, config: settings.Settings
) -> Response:
    list_models = body_data is None
    address = settings.api_base(target) + "/models" if list_models else endpoint(target)
    result = Response(request={"method": "GET", "path": "/models"} if body_data is None else body_data)
    collector = Collector(target.protocol, result)
    headers = {"Authorization": f"Bearer {target.api_key}"}
    if target.protocol == "anthropic":
        headers = {"x-api-key": target.api_key, "anthropic-version": "2023-06-01"}
    started = time.perf_counter()
    received = bytearray()
    try:
        async with asyncio.timeout(config.timeout_seconds):
            async with client.stream(
                "GET" if list_models else "POST", address, json=body_data, headers=headers
            ) as response:
                result.http_status = response.status_code
                result.request_id = response.headers.get("x-request-id", "")
                body = httpx.Response(
                    response.status_code, content=capture_body(response, received), default_encoding="utf-8"
                )
                if not response.is_success:
                    message = (await body.aread()).decode("utf-8", errors="replace")[:16000]
                    result.error = message or f"HTTP {response.status_code}"
                elif list_models:
                    result.raw.append(json.loads(await body.aread()))
                    result.complete = True
                elif not result.request["stream"]:
                    collector.event(json.loads(await body.aread()), time.perf_counter() - started)
                    if target.protocol == "chat":
                        result.complete = bool(result.finish_reason)
                else:
                    await collect_stream(body, collector, started)
    except asyncio.CancelledError:
        result.cancelled = True
        result.complete = False
        result.error = "请求已取消，保留已收到的响应片段"
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError, KeyError, TypeError, AttributeError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    result.total_seconds = time.perf_counter() - started
    result.raw_body = received.decode("utf-8", errors="backslashreplace")
    result.calls = list(collector.tool_parts.values())
    if result.finish_reason in {"length", "max_tokens", "incomplete", "failed"}:
        result.complete = False
    if not result.complete and not result.error:
        result.error = f"响应未完成或被截断：{result.finish_reason or '缺少终止事件'}"
    return result


async def capture_body(response: httpx.Response, received: bytearray) -> typing.AsyncIterator[bytes]:
    async for chunk in response.aiter_bytes():
        received.extend(chunk)
        yield chunk


async def collect_stream(response: httpx.Response, collector: Collector, started: float) -> None:
    lines: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            lines.append(line[5:].lstrip())
        elif not line and lines:
            consume_event("\n".join(lines), collector, started)
            lines.clear()
    if lines:
        consume_event("\n".join(lines), collector, started)


def consume_event(value: str, collector: Collector, started: float) -> None:
    if value == "[DONE]":
        if collector.protocol == "chat":
            if collector.ended:
                raise ValueError("重复的流式终止事件")
            collector.ended = True
            collector.response.complete = bool(collector.response.finish_reason)
        return
    collector.event(json.loads(value), time.perf_counter() - started)
