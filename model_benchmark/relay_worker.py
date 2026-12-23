"""Run pinned Tencent C probes over stdin/stdout. No endpoint or credentials in this process."""

import dataclasses
import io
import json
import random
import sys
import typing
from email import message
from urllib import request as url_request
from urllib import response as url_response

from api_checker.algorithms import relay_audit


class WorkbenchHandler(url_request.BaseHandler):
    """Local URL scheme for the upstream opener. The parent owns the only HTTP connection."""

    def start(self, name: str) -> None:
        self.name = name
        self.sent = False

    def workbench_open(self, request: url_request.Request):
        if self.sent:
            raise ValueError("已记录首次请求，禁止自动重试、切换凭据或替换型号")
        self.sent = True
        body = json.loads(typing.cast(bytes, request.data)) if request.data else None
        print(json.dumps({"probe": self.name, "body": body}), flush=True)
        result = json.loads(sys.stdin.readline())
        if result["status"] is None:
            raise ValueError(result["error"])
        if body and body.get("stream") and result["error"]:
            raise ValueError(result["error"])
        return url_response.addinfourl(
            io.BytesIO(result["body"].encode()), message.Message(), request.full_url, code=result["status"]
        )


def main() -> None:
    request = json.loads(sys.stdin.readline())
    random.seed(request["seed"])
    probes = []
    channel = WorkbenchHandler()
    relay_audit._NO_REDIRECT_OPENER.add_handler(channel)
    for name in relay_audit.PROFILES["full"]:
        channel.start(name)
        probes.append(relay_audit._PROBES[name]("workbench://fixture", "", request["model"], api_type=request["api"]))
    findings = relay_audit.build_findings(probes, request["model"])
    print(
        json.dumps(
            {
                "probes": [dataclasses.asdict(probe) for probe in probes],
                "findings": [dataclasses.asdict(finding) for finding in findings],
            }
        )
    )


if __name__ == "__main__":
    main()
