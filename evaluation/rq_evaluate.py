"""Run an additive RQ evaluation on one UTF-8 JSON argument object."""
import argparse
import json
from pathlib import Path

from . import rq_extensions as rq

COMMANDS = {"end-to-end": rq.evaluate_end_to_end, "minimality": rq.evaluate_minimality,
            "feedback": rq.evaluate_feedback,
            "eta-delta": rq.sensitivity, "compare-design": rq.compare_design, "user-study": rq.user_study}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
        result = COMMANDS[args.command](**payload)
        content = json.dumps({"extension_version": rq.EXTENSION_VERSION, "result": result},
                             ensure_ascii=False, allow_nan=False, indent=2)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content + "\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

