"""Programmatic scoring; observational prompts are never marked correct."""

import asyncio
import json
import os
import re
import sys

from model_benchmark import json_values
from model_benchmark import settings
from model_benchmark import transport


def unfence(text: str) -> str:
    match = re.fullmatch(r"\s*```[^\n]*\n(.*?)\n```\s*", text, re.DOTALL)
    return match.group(1) if match else text.strip()


async def grade(case: dict, response: transport.Response) -> dict:
    kind = case["grader"]
    if response.cancelled:
        return {"status": "cancelled", "score": None, "detail": response.error}
    if response.error or not response.complete:
        return {"status": "error", "score": None if kind == "observe" else 0, "detail": response.error}
    if kind == "observe":
        return {"status": "observed", "score": None, "detail": "仅记录性能与原始回答，不据模型自述判断身份"}
    if kind == "code":
        return await grade_generated_code(response.text, case["tests"])
    if kind in {"tool", "roundtrip"}:
        try:
            calls = [{"name": call["name"], "arguments": json.loads(call["arguments"])} for call in response.calls]
            candidates = [case["expected"], *case.get("alternatives", [])]
            correct = any(json_values.equal(calls, [expected]) for expected in candidates)
        except (ValueError, TypeError):
            correct = False
    elif kind == "tool_result_echo":
        # The user asks for the code verbatim, but does not forbid surrounding prose.
        codes = re.findall(r"(?<![a-zA-Z0-9_])[0-9a-fA-F]{24}(?![a-zA-Z0-9_])", response.text)
        correct = set(codes) == {case["expected"]} and not response.calls
    elif kind in {"json", "retrieval"}:
        try:
            # Structured output includes its format contract: fenced JSON is not accepted.
            actual = json.loads(response.text)
            compare = retrieval_equal if kind == "retrieval" else json_values.equal
            correct = compare(actual, case["expected"]) and not response.calls
        except (ValueError, TypeError):
            correct = False
    else:
        correct = response.text.strip() == case["expected"] and not response.calls
    return {"status": "pass" if correct else "fail", "score": int(correct), "detail": {"expected": case["expected"]}}


def retrieval_equal(actual, expected: dict[str, str]) -> bool:
    # Retrieval measures the recorded numeric value, not JSON string-vs-number style.
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        return False
    return all(
        (
            actual[key] == value
            if isinstance(actual[key], str)
            else type(actual[key]) in {int, float} and actual[key] == int(value)
        )
        for key, value in expected.items()
    )


async def grade_generated_code(text: str, tests: list[dict]) -> dict:
    environment = {key: os.environ[key] for key in ["SystemRoot", "WINDIR", "PATH", "TEMP", "TMP"] if key in os.environ}
    environment["PYTHONIOENCODING"] = "utf-8"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "model_benchmark.grade_worker",
        cwd=settings.ROOT.parent,
        env=environment,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, error = await asyncio.wait_for(
            process.communicate(json.dumps({"code": unfence(text), "tests": tests}).encode()),
            timeout=20,
        )
    except TimeoutError:
        process.kill()
        await process.communicate()
        return {"status": "fail", "score": 0, "detail": "代码判分进程超过 20 秒总时限"}
    except asyncio.CancelledError:
        process.kill()
        await process.communicate()
        raise
    if process.returncode:
        return {"status": "error", "score": 0, "detail": error.decode(errors="replace")[:2000]}
    result = json.loads(output)
    return {
        "status": "pass" if result["passed"] == result["total"] else "fail",
        "score": int(result["passed"] == result["total"]),
        "detail": result,
    }
