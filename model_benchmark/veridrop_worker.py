"""Keep pinned Veridrop's detectors; replace its broken terminal-only formatter."""

import importlib


def render_json(renderer, report) -> None:
    # e87ed92's terminal formatter joins structured issue dicts as strings and crashes
    # before writing JSON. Only presentation is replaced; detectors and scores stay upstream.
    del renderer
    print(report.model_dump_json(), flush=True)


def main() -> None:
    report_module = importlib.import_module("relay_detector.report")
    report_module.Report.render_terminal = render_json
    cli = importlib.import_module("relay_detector.cli")
    cli.app()


if __name__ == "__main__":
    main()
