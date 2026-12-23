"""Thin subprocess bridge to the pinned, separately downloaded meow package."""

import asyncio
import importlib
import json
import pathlib
import sys
import uuid


async def main() -> None:
    sys.path.insert(0, sys.argv[1])
    detector = importlib.import_module("gpt56_vnext.detector")
    store_module = importlib.import_module("gpt56_vnext.store")
    value = json.load(sys.stdin)
    package = json.loads(pathlib.Path(value["package"]).read_text(encoding="utf-8"))
    target = value["target"]
    output = pathlib.Path(value["output"])
    store = store_module.SQLiteStateStore(output.with_suffix(".sqlite3"))
    config = {
        "base_url": target["base_url"],
        "request_model": target["model"],
        "claimed_model": target["meow_claimed_model"],
        "tier": value["tier"],
        "allow_insecure": target["base_url"].startswith("http://"),
        "runtime": {"workers": 1, "timeout": min(value["timeout"], 600), "retry_budget": 0, "retain_raw": True},
    }
    session = detector.DetectorSession(store, uuid.uuid4().hex, package, config, target["api_key"])
    try:
        report = await session.run()
        output.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    finally:
        await session.runner.transport.close()
        store.close()


if __name__ == "__main__":
    asyncio.run(main())
