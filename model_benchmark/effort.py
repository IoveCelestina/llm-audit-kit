"""Deterministic challenges, disjoint pilot and test samples, sequential paired effort test."""

import collections
import copy
import functools
import itertools
import math
import operator
import random
import typing

from model_benchmark import cases
from model_benchmark import grading
from model_benchmark import settings
from model_benchmark import transport

FAMILIES = ("digits", "nim", "permutation")
PILOT = tuple(itertools.product(FAMILIES, (1, 2, 3)))
THRESHOLD = 20
Sender = typing.Callable[[settings.Target, dict, str], typing.Awaitable[transport.Response]]


def evidence(wins: int, losses: int) -> float:
    """Uniform mixture integral of (1+f)^wins * (1-f)^losses for 0 <= f <= 1."""
    n = wins + losses
    return sum(math.comb(n + 1, i) for i in range(wins + 1)) / ((n + 1) * math.comb(n, wins))


def question(seed: int, phase: str, index: int, family: str, difficulty: int) -> dict:
    identity = f"{phase}-{family}-{difficulty}-{index}"
    rng = random.Random(f"{seed}:{identity}")
    expected: list
    if family == "digits":
        digits = "".join(rng.choices("0123456789", k=(48, 128, 256)[difficulty - 1]))
        digit = rng.choice("0123456789")
        prompt = f"给定数字串 {digits}，按顺序返回 [各位数字之和, 数字 {digit} 的出现次数]。"
        expected = [sum(map(int, digits)), digits.count(digit)]
        title = "数位求和与计数"
    elif family == "nim":
        piles = rng.sample(range(1, 2 ** (difficulty * 2 + 5)), 3 + 3 * difficulty)
        total = functools.reduce(operator.xor, piles)
        moves = [[i, n ^ total] for i, n in enumerate(piles, 1) if n ^ total < n]
        prompt = (
            f"正常规则 Nim，石堆为 {piles}，每步从一堆拿走任意正数，拿完最后一颗者胜。"
            "列出当前玩家所有保证获胜的首步，按堆号升序，每项为 [从1开始的堆号, 该堆剩余数]。无解返回 []。"
        )
        expected = moves
        title = "Nim 全部制胜步"
    else:
        values = rng.sample(range(1, 30), 5 + difficulty)
        gap = rng.randint(3, 7)
        a, b = rng.sample(values, 2)
        prompt = (
            f"将 {values} 中所有数各用一次排成一行，{a} 在 {b} 之前，每对相邻数之差的绝对值至少为 {gap}。"
            "按顺序返回 [合法排列数, 其中首项为偶数的排列数]。"
        )
        valid = (
            p
            for p in itertools.permutations(values)
            if p.index(a) < p.index(b) and all(abs(x - y) >= gap for x, y in itertools.pairwise(p))
        )
        first = [p[0] for p in valid]
        expected = [len(first), sum(x % 2 == 0 for x in first)]
        title = "约束排列计数"
    return cases.task(
        identity,
        "reasoning" if phase == "ability" else "swap",
        f"{title} · L{difficulty}",
        prompt=prompt + "只输出 JSON 数组，不要解释。",
        stream=False,
        grader="json",
        expected=expected,
    )


def ability_cases(seed: int) -> list[dict]:
    return [question(seed, "ability", i, family=f, difficulty=d) for i, (f, d) in enumerate(PILOT)]


def with_effort(target: settings.Target, effort: str) -> settings.Target:
    params = copy.deepcopy(target.parameters)
    if target.protocol == "responses":
        params.setdefault("reasoning", {})["effort"] = effort
    elif target.protocol == "anthropic":
        params.setdefault("thinking", {"type": "adaptive"})
        params.setdefault("output_config", {})["effort"] = effort
    else:
        params["reasoning_effort"] = effort
    return target.model_copy(update={"parameters": params})


def pair_budget(target: settings.Target, config: settings.Settings) -> int:
    return config.swap_pairs + (len(PILOT) if target.probe == "auto" else 0)


async def pair(target: settings.Target, case: dict, seed: int, send: Sender, history: list, control: bool) -> dict:
    order = ["low", "high"]
    random.Random(f"order:{seed}:{case['id']}").shuffle(order)
    row: dict[str, typing.Any] = {
        "id": case["id"],
        "title": case["title"],
        "expected": case["expected"],
        "order": order,
        "grades": {},
        "outcome": "incomplete",
    }
    history.append(row)
    for arm in order:
        level = target.low if control or arm == "low" else target.high
        response = await send(with_effort(target, level), case, f"{case['id']}/{arm}")
        grade = await grading.grade(case, response)
        row["grades"][arm] = grade["status"]
        if response.http_status in (400, 422) and any(
            key in response.error.casefold() for key in ("effort", "thinking", "reasoning", "output_config")
        ):
            row["outcome"] = "unsupported"
            return row
        if response.http_status in (400, 401, 403, 404, 422):
            row["outcome"] = "rejected"
            return row
    if set(row["grades"].values()) <= {"pass", "fail"}:
        if row["grades"]["low"] == row["grades"]["high"]:
            row["outcome"] = "tie"
        else:
            row["outcome"] = "win" if row["grades"]["high"] == "pass" else "loss"
    return row


def terminal(row: dict, audit: dict) -> bool:
    if row["outcome"] == "unsupported":
        audit.update(status="unsupported", detail="接口拒绝档位参数")
        return True
    if row["outcome"] == "rejected":
        audit.update(status="insufficient", detail="请求被拒绝，请核对协议和参数")
        return True
    return False


async def audit_effort(target: settings.Target, config: settings.Settings, send: Sender, audit: dict) -> None:
    control = target.effort == "control"
    audit.update(
        low=target.low,
        high=target.low if control else target.high,
        control=control,
        threshold=THRESHOLD,
        alpha=0.05,
        pilot=[],
        pairs=[],
        wins=0,
        losses=0,
        ties=0,
        both_correct=0,
        both_wrong=0,
        incomplete=0,
        failed={"low": 0, "high": 0},
        evidence=1.0,
    )
    family: str = target.probe
    difficulty = target.difficulty
    if family == "auto":
        choices = []
        for i, choice in enumerate(PILOT):
            test = question(config.seed, "pilot", i, family=choice[0], difficulty=choice[1])
            result = await pair(target, test, config.seed, send=send, history=audit["pilot"], control=control)
            if terminal(result, audit):
                return
            if result["outcome"] == "win" or (control and result["outcome"] != "incomplete"):
                choices.append(choice)
        if not choices:
            audit.update(status="insufficient", detail="独立校准未找到能拉开差距的题型，未启动正式检验")
            return
        family, difficulty = random.Random(f"pilot:{config.seed}").choice(choices)
    audit.update(family=family, difficulty=difficulty)
    outcomes: collections.Counter[str] = collections.Counter()
    for index in range(config.swap_pairs):
        test = question(config.seed, "formal", index, family=family, difficulty=difficulty)
        result = await pair(target, test, config.seed, send=send, history=audit["pairs"], control=control)
        if terminal(result, audit):
            return
        outcomes[result["outcome"]] += 1
        if result["outcome"] == "tie":
            audit["both_correct" if result["grades"]["low"] == "pass" else "both_wrong"] += 1
        for arm, grade in result["grades"].items():
            if grade == "error":
                audit["failed"][arm] += 1
        value = evidence(outcomes["win"], outcomes["loss"])
        result["evidence"] = value
        audit.update(
            wins=outcomes["win"],
            losses=outcomes["loss"],
            ties=outcomes["tie"],
            incomplete=outcomes["incomplete"],
            evidence=value,
        )
        if value >= THRESHOLD or max(audit["failed"].values()) >= 3:
            break
    if audit["incomplete"] or len(audit["pairs"]) < 7:
        audit.update(status="insufficient", detail="存在未完成题对，暂停统计结论，请检查两档可用性")
    elif control:
        audit.update(
            status="control_alert" if value >= THRESHOLD else "control",
            detail="同档盲测意外过线" if value >= THRESHOLD else "同档盲测未过线",
        )
    elif value >= THRESHOLD:
        audit.update(status="advantage", detail="观察到高档优势")
    else:
        audit.update(status="inconclusive", detail="预算内未分开，不能据此判断降档")
