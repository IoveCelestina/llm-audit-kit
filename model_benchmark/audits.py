"""Task-level audit scheduling and dated reference batches."""

import asyncio
import dataclasses
import functools
import json
import random

import httpx
import lmfpd

from model_benchmark import adapters
from model_benchmark import cases
from model_benchmark import effort
from model_benchmark import journal
from model_benchmark import packs
from model_benchmark import planning
from model_benchmark import reporting
from model_benchmark import settings
from model_benchmark import transport

RANDOM_PROMPT = "请从1到355之间随机选择一个数字，只输出这个数字，不要有任何其他内容。"


@dataclasses.dataclass
class Audits:
    ledger: journal.Journal
    client: httpx.AsyncClient
    challenges: list = dataclasses.field(default_factory=list)

    async def run(self) -> None:
        record = self.ledger.record
        config = self.ledger.config
        if "dubias" in config.suites:
            self.challenges = lmfpd.generate_challenges(3)
            record["challenges"] = self.challenges
            reporting.atomic_write(
                self.ledger.directory / "challenges.json", json.dumps(self.challenges, ensure_ascii=False)
            )
            await asyncio.to_thread(adapters.detector)
        for suite in planning.AUDITS:
            for item in record["plan"]["items"]:
                if item["suite"] != suite:
                    continue
                target = next(t for t in config.targets if t.label == item["target"])
                audit = {
                    **item,
                    "claim": packs.claim(target),
                    "started_at": journal.now(),
                    "status": "running",
                    "detail": "",
                    "count": 0,
                }
                record["audits"].append(audit)
                start = len(record["attempts"])
                try:
                    if item["skip"]:
                        audit.update(status="skipped", detail=item["skip"])
                    else:
                        await self.execute(suite, target, audit)
                except asyncio.CancelledError:
                    audit.update(status="cancelled", detail="已取消，保留已收到的证据")
                    raise
                except (ValueError, TimeoutError, OSError) as exc:
                    audit.update(status="error", detail=f"{type(exc).__name__} · {exc}")
                finally:
                    audit.update(finished_at=journal.now(), count=len(record["attempts"]) - start)
                    self.ledger.append("audits.jsonl", audit)
                    self.ledger.checkpoint(force=True)

    async def sample(self, target: settings.Target, case: dict, identity: str) -> transport.Response:
        result = await self.ledger.request(self.client, target, case, identity=identity)
        if result.cancelled:
            raise asyncio.CancelledError
        return result

    async def execute(self, suite: str, target: settings.Target, audit: dict) -> None:
        config = self.ledger.config
        if suite == "dubias":
            outputs = []
            for item in self.challenges:
                case = cases.task(item["id"], suite, "数字指纹", prompt=item["prompt"], stream=False)
                response = await self.sample(target, case, item["id"])
                outputs.append(
                    {
                        "text": response.text if response.complete and not response.error else "",
                        "expected_count": item["expected_count"],
                    }
                )
            audit.update(await asyncio.to_thread(adapters.dubias, outputs, audit["candidate"]))
        elif suite == "relay":

            audit.update(await adapters.relay(target, config, functools.partial(self.send_probe, target)))
        elif suite == "messages":
            audit.update(await self.messages(target))
        elif suite == "swap":
            await effort.audit_effort(target, config, self.sample, audit=audit)
        else:
            await self.distribution(suite, target, audit)

    async def send_probe(self, target: settings.Target, body: dict | None, name: str) -> transport.Response:
        response = await self.ledger.send(self.client, target, body, suite="relay", identity=name)
        if response.cancelled:
            raise asyncio.CancelledError
        return response

    async def messages(self, target: settings.Target) -> dict:
        token = f"M-{random.Random(self.ledger.config.seed).getrandbits(48):012x}"
        case = cases.task("first", "messages", "Messages", prompt=f"请只回复 {token}", stream=False)
        first = await self.sample(target, case, "first")
        if not first.complete or first.error or not first.text:
            return {"status": "insufficient", "detail": "首轮未得到完整文本"}
        case["messages"].extend(
            [
                {"role": "assistant", "content": first.text},
                {"role": "user", "content": "只复述你上一条回答中的编号。"},
            ]
        )
        case["stream"] = True
        second = await self.sample(target, case, "second")
        checks = {
            "native_message": first.raw[0].get("type") == "message" and first.raw[0].get("role") == "assistant",
            "usage": bool(first.usage and second.usage),
            "consistent_model": first.response_model == second.response_model == target.model,
            "independent_ids": bool(
                first.response_id and second.response_id and first.response_id != second.response_id
            ),
            "stream": second.complete and not second.error,
            "continuity": first.text.strip() == second.text.strip() == token,
        }
        return {
            "checks": checks,
            "status": "checked" if all(checks.values()) else "findings",
            "detail": f"{sum(checks.values())}/{len(checks)} 项结构与会话检查通过",
        }

    async def distribution(self, suite: str, target: settings.Target, audit: dict) -> None:
        config = self.ledger.config
        root = self.ledger.directory.parent
        key = planning.reference_key(target, suite, config)
        directory = root / "references" / key
        sampler = planning.sampling_target(target, config, suite, candidate=audit["candidate"])
        job = {
            "claim": audit["candidate"],
            "mode": target.baseline,
            "seed": config.seed,
            "public": packs.candidates(suite).get(packs.claim(target)),
            "texts": [],
            "answers": [],
        }
        audit.update(mode=target.baseline, parameters=sampler.parameters)
        if target.baseline != "public":
            audit["reference_key"] = key
        if target.baseline == "compare":
            reference = json.loads((directory / audit["reference"]).read_bytes())
            if reference["condition"] != key or reference["run"] == self.ledger.record["id"]:
                raise ValueError("需要独立且采样条件一致的参考批次")
            job["reference"] = reference.pop("baseline")
            audit["reference_source"] = reference
        if suite == "numeric":
            grid = [{"user": RANDOM_PROMPT}] * config.numeric_samples
        else:
            grid = packs.prompts() * config.pamela_repetitions
            random.Random(config.seed).shuffle(grid)
        consecutive_errors = 0
        for index, prompt in enumerate(grid, 1):
            identity = str(index)
            case = cases.task(identity, suite, settings.SUITES[suite], prompt=prompt["user"], stream=False)
            if suite == "pamela":
                identity = f"{prompt['task_id']}/{prompt['lang']}/{index}"
                case["messages"].insert(0, {"role": "system", "content": prompt["system"]})
            response = await self.sample(sampler, case, identity)
            consecutive_errors = consecutive_errors + 1 if response.error else 0
            if consecutive_errors >= 3:
                audit.update(status="insufficient", detail="连续三次请求未完成，停止该组采样")
                return
            if response.http_status in (400, 401, 403, 404, 422):
                audit.update(status="insufficient", detail=f"请求被拒绝，HTTP {response.http_status}，停止该组采样")
                return
            text = response.text if response.complete and not response.error else ""
            if suite == "numeric":
                job["texts"].append(text)
            else:
                job["answers"].append({"task_id": prompt["task_id"], "lang": prompt["lang"], "raw": text})
        result = await adapters.score(suite, settings.redact(job, self.ledger.secrets))
        if result["status"] == "collected":
            batch = {
                "run": self.ledger.record["id"],
                "suite": suite,
                "condition": key,
                "timestamp": journal.now(),
                "endpoint": settings.api_base(target),
                "target": target.label,
                "model": target.model,
                "claim": packs.claim(target),
                "protocol": target.protocol,
                "parameters": sampler.parameters,
                "revision": packs.TENCENT,
                "valid": result["valid"],
                "baseline": result.pop("baseline"),
            }
            directory.mkdir(parents=True, exist_ok=True)
            filename = f"{batch['run']}-{planning.digest(target.label)[:10]}.json"
            reporting.atomic_write(
                directory / filename, json.dumps(settings.redact(batch, self.ledger.secrets), ensure_ascii=False)
            )
            audit["reference"] = filename
        audit.update(result)
