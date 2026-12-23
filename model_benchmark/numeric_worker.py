"""Tencent A scoring, isolated from the web process and all API credentials."""

import json
import sys

import numpy
from api_checker.algorithms import bayes_score
from api_checker.algorithms import common


def score(job: dict) -> dict:
    values = [n for text in job["texts"] if (n := common.extract_number(text)) is not None]
    result = {"valid": len(values), "distinct": len(set(values))}
    if len(values) < common.MIN_SAMPLES:
        return {**result, "status": "insufficient", "detail": "有效独立回答不足 40 次"}
    if job["mode"] == "collect":
        return {**result, "status": "collected", "detail": "已保存独立参考批次", "baseline": values}
    baselines = common.load_baselines(common.BUNDLED_BASELINES_PATH)
    claim = job["claim"]
    if job["mode"] == "compare":
        # Replace an existing public candidate of the same name, never score it twice.
        public = job["public"]
        baselines = [b for b in baselines if b["name"] != public]
        baselines.append({"name": claim, "model": claim, "rawData": job["reference"]})
    analysis = bayes_score.evaluate(values, baselines, claimed_name=claim, rng=numpy.random.default_rng(job["seed"]))
    decision = analysis["forgery"]
    return {
        **result,
        "status": decision["status"],
        "detail": decision["status_cn"],
        "first": analysis["best_model_name"],
        "analysis": analysis,
        "candidates": len(baselines),
    }


if __name__ == "__main__":
    print(json.dumps(score(json.load(sys.stdin)), default=lambda item: item.item(), allow_nan=False))
