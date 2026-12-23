"""Exercise local adapters with synthetic responses, never a paid endpoint."""

import argparse
import asyncio
import json
import random
import threading
import typing
from http import server as http_server

from model_benchmark import community
from model_benchmark import reporting
from model_benchmark import runner
from model_benchmark import settings


class FixtureHandler(http_server.BaseHTTPRequestHandler):
    def log_message(self, format_string, *args):
        del format_string, args

    def do_GET(self):
        self.send_json({"object": "list", "data": [{"id": "offline-fixture", "object": "model"}]})

    def send_json(self, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = fixture_answer(payload)
        usage = {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}
        model = payload.get("model", "offline-fixture")
        events = []
        invoke_tool = bool(
            payload.get("tools") and "北京" in json.dumps(payload, ensure_ascii=False) and not tool_result(payload)
        )
        if self.path.endswith("/responses"):
            final = {
                "id": "resp_fixture",
                "object": "response",
                "status": "completed",
                "model": model,
                "output": [
                    {
                        "id": "msg_fixture",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 40, "output_tokens": 20, "total_tokens": 60},
            }
            events = [
                {"type": "response.output_text.delta", "delta": text},
                {"type": "response.completed", "response": final},
            ]
            if invoke_tool:
                call = {
                    "type": "function_call",
                    "id": "fc_fixture",
                    "call_id": "call_fixture",
                    "name": "get_weather",
                    "arguments": '{"city":"北京"}',
                    "status": "completed",
                }
                final["output"] = [call]
                events = [
                    {"type": "response.output_item.added", "output_index": 0, "item": {**call, "arguments": ""}},
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": call["id"],
                        "output_index": 0,
                        "delta": call["arguments"],
                    },
                    {"type": "response.completed", "response": final},
                ]
        elif self.path.endswith("/messages"):
            final = {
                "id": "msg_fixture",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 40, "output_tokens": 20},
            }
            events = [
                {"type": "message_start", "message": {**final, "content": []}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}},
                {"type": "message_stop"},
            ]
            if invoke_tool:
                block = {"type": "tool_use", "id": "call_fixture", "name": "get_weather", "input": {"city": "北京"}}
                final["content"] = [block]
                final["stop_reason"] = "tool_use"
                events = [
                    {"type": "message_start", "message": {**final, "content": [], "stop_reason": None}},
                    {"type": "content_block_start", "index": 0, "content_block": {**block, "input": {}}},
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])},
                    },
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
                    {"type": "message_stop"},
                ]
        else:
            message: dict[str, typing.Any] = {"role": "assistant", "content": text}
            finish = "stop"
            if invoke_tool:
                message["content"] = ""
                message["tool_calls"] = [
                    {
                        "index": 0,
                        "id": "call_fixture",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"北京"}'},
                    }
                ]
                finish = "tool_calls"
            final = {
                "id": "chat_fixture",
                "model": model,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage,
            }
            events = [
                {
                    "id": "chat_fixture",
                    "model": model,
                    "choices": [{"index": 0, "delta": message, "finish_reason": finish}],
                },
                {"choices": [], "usage": usage},
            ]
        if not payload.get("stream"):
            self.send_json(final)
            return
        body = "".join(
            ("event: " + event["type"] + "\n" if "type" in event else "") + "data: " + json.dumps(event) + "\n\n"
            for event in events
        )
        if self.path.endswith("/chat/completions"):
            body += "data: [DONE]\n\n"
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def tool_result(payload: dict) -> str:
    messages = payload.get("messages", payload.get("input", []))
    if not isinstance(messages, list) or not messages:
        return ""
    last = messages[-1]
    if last.get("role") == "tool":
        return json.loads(last["content"])["verification"]
    if last.get("type") == "function_call_output":
        return json.loads(last["output"])["verification"]
    if isinstance(last.get("content"), list):
        for block in last["content"]:
            if block.get("type") == "tool_result":
                return json.loads(block["content"])["verification"]
    return ""


def fixture_answer(payload: dict) -> str:
    text = json.dumps(payload, ensure_ascii=False)
    verification = tool_result(payload)
    if verification:
        return verification
    if "1 到 355" in text:
        rng = random.Random(7)
        return ", ".join(str(rng.randrange(1, 356)) for _ in range(315))
    if "JavaScript" in text:
        return "function solve(x) { return 0; }"
    if "SYSTEM_OK" in text:
        return "SYSTEM_OK"
    if "12乘以13" in text:
        return "156"
    if "王明负责" in text:
        return '{"owner":"王明","count":7}'
    if "shapes" in text:
        return '{"shapes":["red square","blue circle","green triangle"]}'
    return "1"


async def run_acceptance(include_community: bool) -> None:
    fixture = http_server.ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = threading.Thread(target=fixture.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{fixture.server_port}/v1"
    meow_directory = settings.ROOT / ".tools" / f"meow-{community.TOOLS['meow'][1]}"
    packages = community.meow_packages(meow_directory) if include_community else []
    targets = []
    for family, protocol in [("gpt", "chat"), ("gpt", "responses"), ("claude", "anthropic"), ("claude", "chat")]:
        package = next((item for item in packages if (item["family"], item["protocol"]) == (family, protocol)), None)
        targets.append(
            settings.Target(
                label=f"离线桩 {family} {protocol}",
                base_url=address,
                model="offline-fixture",
                api_key="offline-dummy-key",
                protocol=typing.cast(typing.Literal["chat", "responses", "anthropic"], protocol),
                meow_family=typing.cast(typing.Literal["gpt", "claude"], family),
                meow_claimed_model=package["models"][0]["id"] if package else "",
            )
        )
    config = settings.Settings(
        targets=targets,
        repetitions=1,
        context_tokens=[512],
        timeout_seconds=10,
        meow_tier="low",
    )
    experiment = runner.Run(config, settings.ROOT / "reports")
    experiment.record["source"] = "离线自检：本机固定桩响应，非真实模型结果；分数与耗时仅用于验证报告流程"
    try:
        await experiment.run()
        print("report", experiment.directory / "report.html", experiment.record["status"], flush=True)
        if experiment.record["status"] != "completed":
            raise RuntimeError(experiment.record["error"])
        for target in targets:
            closures = [row for row in experiment.record["rows"] if row["target"] == target.label and "followup" in row]
            assert closures and all(row["grade"]["status"] == "pass" for row in closures), target.protocol
        if include_community:
            for name in community.TOOLS:
                for target in targets:
                    outcome = await community.execute(
                        name=name, target=target, config=config, output=experiment.directory
                    )
                    print(name, target.label, outcome["status"], outcome.get("error", "")[:1200], flush=True)
                    safe = settings.redact(outcome, [target.api_key])
                    experiment.record["community"].append(safe)
                    reporting.write_report(experiment.directory, experiment.record)
                    assert outcome["status"] in {"completed", "findings"}, (name, target.label, outcome.get("error"))
                    if name == "meow":
                        progress = outcome["data"]["progress"]
                        assert progress["valid_samples"] == progress["planned"] and progress["errors"] == 0
                        evidence = outcome["evidence"]
                        assert evidence["coverage"]["retained"] == progress["http_attempts"]
                        assert all(
                            item["exchange"]["request"] and item["exchange"]["response_utf8"]
                            for item in evidence["records"]
                        )
                        assert target.api_key not in json.dumps(evidence)
                    elif name == "modeltrace":
                        assert outcome["data"]["analysis"]["used_outputs"] == 3
    except BaseException:
        experiment.record["status"] = "failed"
        reporting.write_report(experiment.directory, experiment.record)
        raise
    finally:
        fixture.shutdown()
        fixture.server_close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--community", action="store_true")
    arguments = parser.parse_args()
    asyncio.run(run_acceptance(arguments.community))


if __name__ == "__main__":
    main()
