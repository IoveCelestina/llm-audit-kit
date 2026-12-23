"""Standalone HTML and paired, case-clustered descriptive statistics."""

import collections
import itertools
import json
import pathlib
import random
import statistics
import time

import jinja2

from model_benchmark import planning
from model_benchmark import settings


def row_timing(row: dict) -> dict:
    first = row["response"]
    last = row.get("followup", {})
    first_text = first.get("first_text_seconds")
    if first_text is None and last.get("first_text_seconds") is not None:
        first_text = first["total_seconds"] + last["first_text_seconds"]
    return {
        "total_seconds": first.get("total_seconds", 0) + last.get("total_seconds", 0),
        "first_text_seconds": first_text,
        "first_tool_seconds": first.get("first_tool_seconds"),
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list] = collections.defaultdict(list)
    for row in rows:
        groups[(row["target"], row["category"], row["stream"])].append(row)
    summaries = []
    for (target, category, stream), values in groups.items():
        scored = [row for row in values if row["grade"]["score"] is not None and row["grade"]["status"] != "skip"]
        returned = [row for row in scored if row["grade"]["status"] != "error"]
        attempts = [row for row in values if row["grade"]["status"] not in {"skip", "cancelled"}]
        complete = [
            row
            for row in attempts
            if row["response"].get("complete")
            and not row["response"].get("error")
            and ("followup" not in row or (row["followup"]["complete"] and not row["followup"]["error"]))
        ]
        times = [
            row_timing(row)["first_text_seconds"] for row in values if row_timing(row)["first_text_seconds"] is not None
        ]
        tool_times = [
            row["response"]["first_tool_seconds"]
            for row in values
            if row.get("response", {}).get("first_tool_seconds") is not None
        ]
        summaries.append(
            {
                "target": target,
                "category": category,
                "stream": stream,
                "count": len(values),
                "scored": len(scored),
                "returned": len(returned),
                "success": sum(row["grade"]["score"] for row in scored) / len(scored) if scored else None,
                "quality": sum(row["grade"]["score"] for row in returned) / len(returned) if returned else None,
                "availability": len(complete) / len(attempts) if attempts else None,
                "errors": sum(row["grade"]["status"] == "error" for row in values),
                "skipped": sum(row["grade"]["status"] == "skip" for row in values),
                "cancelled": sum(row["grade"]["status"] == "cancelled" for row in values),
                "ttft": statistics.mean(times) if times else None,
                "tool_ttft": statistics.mean(tool_times) if tool_times else None,
            }
        )
    return summaries


def paired_comparisons(rows: list[dict], targets: list[dict], seed: int) -> list[dict]:
    result = []
    for left, right in itertools.combinations(targets, 2):
        if left["group"] != right["group"]:
            continue
        by_target: dict[str, dict] = {left["label"]: {}, right["label"]: {}}
        for row in rows:
            if row["target"] in by_target and row["grade"]["score"] is not None and row["grade"]["status"] != "skip":
                by_target[row["target"]][(row["case_id"], row["repeat"])] = row["grade"]["score"]
        a, b = by_target.values()
        shared = sorted(a.keys() & b.keys())
        clusters: dict[str, list] = collections.defaultdict(list)
        for identity in shared:
            clusters[identity[0]].append(b[identity] - a[identity])
        differences = [statistics.mean(group) for group in clusters.values()]
        interval = None
        if len(differences) >= 2:
            rng = random.Random(seed)
            draws = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
            interval = [draws[49], draws[1949]]
        result.append(
            {
                "left": left["label"],
                "right": right["label"],
                "pairs": len(shared),
                "cases": len(differences),
                "delta": statistics.mean(differences) if differences else None,
                "interval": interval,
                "config_equal": all(left[key] == right[key] for key in ["protocol", "model", "parameters"]),
                "note": "以题目为单位重采样，各题内重复先平均；含请求失败，不代表模型身份或完全等价。",
            }
        )
    return result


def atomic_write(path: pathlib.Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    # Windows antivirus scans and FileResponse readers can briefly prevent replacement.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


def snapshot(record: dict) -> list[dict]:
    config = record["config"]
    entries = []
    for target in config["targets"]:
        label = target["label"]
        setup = [record["suite_version"], target, config["max_output_tokens"], config["timeout_seconds"]]
        for audit in record.get("audits", []):
            if audit["target"] != label or audit["status"] in {"skipped", "cancelled", "error", "collected"}:
                continue
            suite = audit["suite"]
            package = next((p for p in record["plan"]["packs"] if p["name"] == suite), None)
            conditions = [*setup, suite, package, audit["requests"], audit["reference"], audit.get("parameters")]
            if suite == "swap":
                conditions.extend([audit.get("family"), audit.get("difficulty"), config["seed"]])
            result = audit["detail"]
            if audit.get("first"):
                result = f"{audit['first']} · {result}"
            if "evidence" in audit:
                result += f" · E {audit['evidence']:.3f}"
            entries.append({"key": planning.digest(conditions), "target": label, "suite": suite, "result": result})
        for row in record["summaries"]:
            if row["target"] != label or row["success"] is None:
                continue
            category = row["category"]
            key = planning.digest(
                [*setup, category, row["stream"], config["repetitions"], record["case_bundle_sha256"]]
            )
            mode = "流式" if row["stream"] else "非流式"
            entries.append({"key": key, "target": label, "suite": category, "result": f"{mode} · {row['success']:.1%}"})
    return entries


def history(directory: pathlib.Path, record: dict) -> list[dict]:
    if (
        record["status"] not in {"completed", "completed_with_errors"}
        or not record.get("plan")
        or "replay_of" in record
    ):
        return []
    entries = snapshot(record)
    prior = []
    current = {item["key"]: item for item in entries}
    for path in sorted(directory.parent.glob("*/snapshot.json"), reverse=True):
        if not current or path.parent == directory:
            continue
        try:
            batch = json.loads(path.read_bytes())
        except (ValueError, OSError) as exc:
            record.setdefault("history_warnings", []).append(f"{path.parent.name} · {exc}")
            continue
        if batch["time"] >= record["started_at"]:
            continue
        for item in batch["entries"]:
            match = current.pop(item["key"], None)
            if match:
                prior.append({**match, "previous": item["result"], "date": batch["time"], "run": path.parent.name})
    batch = {"time": record["started_at"], "entries": entries}
    atomic_write(directory / "snapshot.json", json.dumps(batch, ensure_ascii=False))
    return prior


def write_report(directory: pathlib.Path, record: dict) -> None:
    for row in record["rows"]:
        row["timing"] = row_timing(row)
    record["summaries"] = summarize(record["rows"])
    record["comparisons"] = paired_comparisons(record["rows"], record["config"]["targets"], record["config"]["seed"])
    directory.mkdir(parents=True, exist_ok=True)
    record["history"] = history(directory, record)
    serialized = json.dumps(record, ensure_ascii=False, indent=2)
    atomic_write(directory / "results.json", serialized)
    environment = jinja2.Environment(loader=jinja2.FileSystemLoader(settings.ROOT / "web"), autoescape=True)
    html = environment.get_template("report.html").render(
        record=record,
        suites=settings.SUITES,
        css=(settings.ROOT / "web" / "report.module.css").read_text(encoding="utf-8"),
        script=(settings.ROOT / "web" / "report.js").read_text(encoding="utf-8"),
    )
    atomic_write(directory / "report.html", html)
