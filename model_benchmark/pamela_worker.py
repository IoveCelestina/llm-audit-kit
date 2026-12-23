"""Tencent PAMELA normalization and JSD ranking over the same complete task × language grid."""

import collections
import json
import sys

from api_checker.algorithms import pamela


def score(job: dict) -> dict:
    counters: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in job["answers"]:
        key = row["task_id"], row["lang"]
        normalized = pamela.normalize(row)
        if normalized["answer_class"] == "valid":
            counters[key][str(normalized["normalized"])] += 1
    grid = [
        {"task_id": task, "lang": lang, "valid": counters[(task, lang)].total()}
        for task in pamela.STUDY_A_TASKS
        for lang in pamela.ALL_LANGS
    ]
    covered = sum(row["valid"] >= pamela.MIN_N for row in grid)
    result = {
        "valid": sum(row["valid"] for row in grid),
        "cells": grid,
        "covered": covered,
        "required": len(grid),
    }
    if covered != len(grid):
        return {**result, "status": "insufficient", "detail": f"仅 {covered}/{len(grid)} 单元达到 10 个有效回答"}
    cells = {k: {x: n / counts.total() for x, n in counts.items()} for k, counts in counters.items()}
    if job["mode"] == "collect":
        batch = [{"task_id": k[0], "lang": k[1], "dist": dist} for k, dist in cells.items()]
        return {**result, "status": "collected", "detail": "已保存独立参考批次", "baseline": batch}
    reference = pamela.load_reference(pamela.DEFAULT_REFERENCE)
    if job["mode"] == "compare":
        claim = job["claim"]
        for row in job["reference"]:
            reference["by_cell"][row["task_id"], row["lang"]][claim] = row["dist"]
        reference["models"] = [m for m in reference["models"] if m != job["public"]] + [claim]
    ranked = [{"model": model, "jsd": jsd} for model, jsd, count in pamela.rank(reference, cells) if count == len(grid)]
    rank = next(i for i, candidate in enumerate(ranked, 1) if candidate["model"] == job["claim"])
    return {
        **result,
        "status": "ranked",
        "detail": f"申报型号排名 {rank}/{len(ranked)}，平均 JSD 越低越接近",
        "first": ranked[0]["model"],
        "rank": rank,
        "candidates": len(ranked),
        "top": ranked[:5],
        "claimed_jsd": ranked[rank - 1]["jsd"],
    }


if __name__ == "__main__":
    print(json.dumps(score(json.load(sys.stdin)), allow_nan=False))
