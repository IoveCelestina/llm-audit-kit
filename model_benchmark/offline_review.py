"""Rebuild a partial report or rescore archived integer responses. No HTTP operations."""

import json
import pathlib
import typing

from model_benchmark import adapters
from model_benchmark import journal
from model_benchmark import packs
from model_benchmark import reporting
from model_benchmark import runner
from model_benchmark import settings


def records(path: pathlib.Path) -> typing.Iterator[dict]:
    if not path.is_file():
        return
    with path.open("rb") as source:
        for line in source:
            # Append-only journals end each committed entry with LF. A crash can leave a partial final line.
            if line.endswith(b"\n"):
                yield json.loads(line)


def recover(directory: pathlib.Path) -> str:
    if (directory / "report.html").exists() or (directory / "results.json").exists():
        raise ValueError("已有结果，不能覆盖")
    record = json.loads((directory / "plan.json").read_bytes())
    challenges = directory / "challenges.json"
    if challenges.exists():
        record["challenges"] = json.loads(challenges.read_bytes())
    record.update(status="cancelled", finished_at=journal.now(), error="进程中断后离线恢复，仅包含已落盘证据")
    record["rows"] = list(records(directory / "requests.jsonl"))
    record["audits"] = list(records(directory / "audits.jsonl"))
    record["community"] = list(records(directory / "community.jsonl"))
    meter = record["meter"]
    for attempt in records(directory / "evidence.jsonl"):
        attempt.pop("response")
        record["attempts"].append(attempt)
        meter["requests"] += 1
        meter["reserved"] += attempt["max_output"]
        if isinstance(attempt["output"], int):
            meter["reported"] += attempt["output"]
            meter["with_usage"] += 1
    reporting.write_report(directory, record)
    return directory.name


def archived_samples(directory: pathlib.Path, source: dict) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    if source.get("challenges"):
        expected = {item["id"]: item["expected_count"] for item in source["challenges"]}
        for attempt in records(directory / "evidence.jsonl"):
            if attempt["suite"] == "dubias":
                response = attempt["response"]
                text = response["text"] if response["complete"] and not response["error"] else ""
                groups.setdefault(attempt["target"], []).append(
                    {"text": text, "expected_count": expected[attempt["sample"]]}
                )
    else:
        for entry in source.get("community", []):
            if entry["tool"] != "modeltrace" or not entry.get("data"):
                continue
            data = entry["data"]
            groups[entry["target"]] = [
                {
                    "text": exchange["text"] if exchange["complete"] and not exchange["error"] else "",
                    "expected_count": challenge["expected_count"],
                }
                for challenge, exchange in zip(data["challenges"], data["exchanges"])
            ]
    if not groups:
        raise ValueError("该批次没有可回放的 Dubias 或 ModelTrace 数字挑战")
    return groups


def rescore(directory: pathlib.Path, destination: pathlib.Path) -> str:
    if not packs.installed("dubias"):
        raise ValueError("请先准备 Dubias 固定资源")
    source = json.loads((directory / "results.json").read_bytes())
    groups = archived_samples(directory, source)
    targets = [
        settings.Target.model_validate(
            {key: row[key] for key in ("label", "model", "protocol", "base_url", "claim") if key in row}
        )
        for row in source["config"]["targets"]
        if row["label"] in groups
    ]
    run = runner.Run(settings.Settings(targets=targets, suites=["dubias"], repetitions=1), destination)
    origin = "Dubias" if source.get("challenges") else "旧版 ModelTrace"
    run.record.update(
        source=f"离线重算 · {directory.name} · {origin} 原始回答 · 同一批证据，不可重复计为独立验证",
        replay_of=directory.name,
        plan={"packs": [packs.metadata("dubias")], "request_ceiling": 0},
    )
    for target in targets:
        claim = packs.claim(target)
        candidate = packs.candidates("dubias").get(claim, "")
        outputs = groups[target.label]
        if len(outputs) == 3:
            result = adapters.dubias(outputs, candidate)
        else:
            result = {"status": "insufficient", "detail": f"归档样本为 {len(outputs)} 条，严格评估需要 3 条"}
        run.record["audits"].append(
            {
                "suite": "dubias",
                "target": target.label,
                "claim": claim,
                "candidate": candidate,
                "count": 0,
                "requests": 0,
                **result,
            }
        )
    run.record.update(finished_at=journal.now(), status="completed")
    run.directory.mkdir(parents=True)
    reporting.write_report(run.directory, run.record)
    return run.identity
