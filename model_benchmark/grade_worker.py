"""No host bindings: generated JavaScript runs in a bounded isolated engine."""

import json
import sys

import quickjs

from model_benchmark import json_values


def grade_code(code: str, tests: list[dict]) -> dict:
    passed = 0
    failure = None
    checks: dict[str, dict] = {}
    for test in tests:
        kind = test.get("kind", "functional")
        check = checks.setdefault(kind, {"passed": 0, "total": 0})
        check["total"] += 1
        context = quickjs.Context()
        context.set_memory_limit(64 * 1024 * 1024)
        context.set_max_stack_size(512 * 1024)
        context.set_time_limit(1.0)
        try:
            context.eval(code)
            actual = json.loads(context.eval("JSON.stringify(solve(" + json.dumps(test["input"]) + "))"))
            success = json_values.equal(actual, test["expected"])
            if not success and failure is None:
                failure = {"kind": kind, "input": test["input"], "expected": test["expected"], "actual": actual}
            passed += success
            check["passed"] += success
        except (quickjs.JSException, ValueError, TypeError, MemoryError) as exc:
            if failure is None:
                failure = {"kind": kind, "input": test["input"], "error": str(exc)}
    return {"passed": passed, "total": len(tests), "checks": checks, "first_failure": failure}


def main() -> None:
    value = json.load(sys.stdin)
    print(json.dumps(grade_code(value["code"], value["tests"]), ensure_ascii=True))


if __name__ == "__main__":
    main()
