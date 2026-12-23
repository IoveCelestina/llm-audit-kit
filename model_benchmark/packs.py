"""Pinned, opt-in public resources. Only the workbench sends model requests."""

import collections
import functools
import hashlib
import json
import pathlib
import tempfile

import httpx

from model_benchmark import settings

DUBIAS = "567fb2bf8c381a30f5871a7311babc1530cb7492"
TENCENT = "102c93d8ff0ccc8879497f3f69f29a2b80b3e739"
DUBIAS_ROOT = settings.ROOT / ".tools" / f"dubias-{DUBIAS}"
TENCENT_ROOT = settings.ROOT / ".tools" / f"tencent-{TENCENT}"
CHECKER = TENCENT_ROOT / "services" / "api_checker"
DATA = DUBIAS_ROOT / "data"
NOTICE = "THIRD_PARTY_NOTICES.md"
COMMON = "algorithms/common.py"
HASHES = {
    "LICENSE": "238afb57e498990742f84b9ce6167b4e256ac06104a9938ce953bc41c14bea51",
    "data/unified_bank.json": "1968cc40427d4f6b437c7630975fe60e58eb010bd53ae15e325bf34eaaae7899",
    "data/shared_detector.bin": "3910a6041914fdcee18b55bbd7e210a1d59164087365d81e934023549a8b0a82",
    NOTICE: "692bdfb500ebb7302534f14045025becfdd4047da09d7109eaa1dfd8f6d27f96",
    COMMON: "9ccf1aca63b0141e7369fb597e0c6d5aba92ce9082dce7ca2465a92e972a2d49",
    "algorithms/relay_audit.py": "3b0f11961c580caa7c86379c349a5d9ccdf66abe35f4f79d0683b80c8c37b148",
    "algorithms/bayes_score.py": "30d6ac8e6e22c0ed58600ceb6a9a8d7e60cc6f8ae630e9432dc3643b9850af5a",
    "baselines.json": "31c2431ff1ed58f26428adff768edb87c37c033458d19fa43bb79c3facc495c0",
    "algorithms/pamela.py": "16d532284122a4fbd1057b43a067e5336048693cf35290fe1da5d9ec3d4e814d",
    "pamela/config/color-lexicon.json": "6564dff8c3fbe64509bfd816bc8cc6f94249cdf4924818e301f74b58fdbac06c",
    "pamela/config/prompts.json": "32f4fc3ab5077438f362bb4d0c06d1ebbe2bb5d2e0809474045dcd60a6b592c1",
    "pamela/config/run.config.json": "b188f9983ddd0046f7f754e9709fc5d700f9a2781d38d94b55742b9c38ac24e3",
    "pamela/reference/distributions.json": "ef2d5b96090d33f2a4d1153517a0ff6043d4aacf3eff3ece64c5212367c96ae9",
}
FILES = {
    "dubias": ["LICENSE", "data/unified_bank.json", "data/shared_detector.bin"],
    "relay": [NOTICE, "algorithms/relay_audit.py"],
    "numeric": [NOTICE, COMMON, "algorithms/bayes_score.py", "baselines.json"],
    "pamela": [NOTICE, COMMON, "algorithms/pamela.py", *[key for key in HASHES if key.startswith("pamela/")]],
}
ALIASES = {
    "deepseek-v4-1-flash-261214": "deepseek-v4.1-flash-1214",
    "deepseek-v4-1-flash-261017": "deepseek-v4.1-flash-1017",
    "claude-opus-5-6": "claude-opus-5.6",
    "claude-sonnet-5-6": "claude-sonnet-5.6",
    "claude-opus-5-5": "claude-opus-5.5",
    "claude-sonnet-5-5": "claude-sonnet-5.5",
}


def metadata(suite: str) -> dict:
    dubias = suite == "dubias"
    license_name = "MIT · lmfpd 0.4.0" if dubias else "Apache-2.0 · API Checker"
    if suite == "pamela":
        license_name += " · PAMELA / Tomas Bruckner · CC BY 4.0 · doi:10.5281/zenodo.21278557"
    return {
        "name": suite,
        "source": "https://github.com/" + ("Ikaleio/dubias" if dubias else "Tencent/AI-Infra-Guard"),
        "commit": DUBIAS if dubias else TENCENT,
        "license": license_name,
        "sha256": {key: HASHES[key] for key in FILES[suite]},
    }


def matches(path: pathlib.Path, key: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[key]


def installed(suite: str) -> bool:
    root = DUBIAS_ROOT if suite == "dubias" else CHECKER
    return all(matches(root / key, key) for key in FILES[suite])


async def prepare(suite: str, proxy: str) -> None:
    info = metadata(suite)
    repository = info["source"].removeprefix("https://github.com/")
    root = DUBIAS_ROOT if suite == "dubias" else CHECKER
    prefix = "" if suite == "dubias" else "services/api_checker/"
    async with httpx.AsyncClient(proxy=proxy or None, trust_env=False, timeout=90) as client:
        for key in FILES[suite]:
            path = root / key
            if matches(path, key):
                continue
            url = f"https://raw.githubusercontent.com/{repository}/{info['commit']}/{prefix}{key}"
            response = await client.get(url)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != HASHES[key]:
                raise ValueError(f"{key} 校验失败，未安装")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                output.write(response.content)
            pathlib.Path(output.name).replace(path)


@functools.cache
def numeric_profiles() -> dict[str, bool]:
    rows = json.loads((CHECKER / "baselines.json").read_bytes())
    return {row["name"]: row["noThink"] for row in rows}


@functools.cache
def candidates(suite: str) -> dict[str, str]:
    if suite == "dubias":
        models = json.loads((DATA / "unified_bank.json").read_bytes())["models"]
        names = {name.casefold(): m["id"] for m in models for name in (m["id"], m["display_name"])}
        names["gpt-6.1-sol"] = "gpt-6-astra"
        return names
    if suite == "numeric":
        rows = json.loads((CHECKER / "baselines.json").read_bytes())
        return {name.casefold(): b["name"] for b in rows for name in (b["model"], b["name"])}
    rows = json.loads((CHECKER / "pamela/reference/distributions.json").read_bytes())["distributions"]
    cells: dict[str, set] = collections.defaultdict(set)
    grid = {(item["task_id"], item["lang"]) for item in prompts()}
    for row in rows:
        cell = row["task_id"], row["lang"]
        if row["n_valid"] >= 10 and cell in grid:
            cells[row["model"]].add(cell)
    complete = [name for name, coverage in cells.items() if coverage == grid]
    short = collections.Counter(name.split("/")[-1] for name in complete)
    names = {name.casefold(): name for name in complete}
    for name in complete:
        model = name.split("/")[-1]
        if short[model] == 1:
            names[model.casefold()] = name
    return names


def claim(target: settings.Target) -> str:
    key = (target.claim or target.model).strip().casefold()
    return ALIASES.get(key, key)


def prompts() -> list[dict]:
    config = json.loads((CHECKER / "pamela/config/prompts.json").read_bytes())
    return [
        {"task_id": task["id"], "lang": lang, "system": system, "user": task["prompts"][lang]}
        for task in config["tasks"]
        if task.get("paper") == 1
        for lang, system in config["system_prompts"].items()
    ]
