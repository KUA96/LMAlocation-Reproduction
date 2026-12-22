"""Run the independent evaluation CLI, with separate reference and prediction files."""

import argparse
import json
from pathlib import Path

from .experiments import compare_runs, compare_stages
from .human import evaluate_ratings, evaluate_study
from .localization import evaluate_localization


def read(path):
    with open(path, encoding="utf-8-sig") as stream:
        return json.load(stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)

    loc = sub.add_parser("localization")
    stages = sub.add_parser("stages")
    for cmd in (loc, stages):
        cmd.add_argument("gold", type=read)
        cmd.add_argument("--eta", type=float, default=0.6)
        cmd.add_argument("--delta", type=float, default=0.5)
    loc.add_argument("predictions", type=read)
    for name in ("A", "B", "C"):
        stages.add_argument(name, type=read)

    runs = sub.add_parser("runs")
    runs.add_argument("manifest", type=read)
    runs.add_argument("--baseline", required=True)
    runs.add_argument("--metric", required=True)
    runs.add_argument("--test", choices=("none", "paired_t", "wilcoxon"), default="none")
    runs.add_argument("--confidence", type=float, default=0.95)

    sub.add_parser("ratings").add_argument("reviews", type=read)
    study = sub.add_parser("study")
    study.add_argument("participants", type=read)
    study.add_argument("tasks", type=read)
    study.add_argument("--design", choices=("independent", "crossover"), required=True)
    study.add_argument("--tests", type=read)
    study.add_argument("--confidence", type=float, default=0.95)

    args = parser.parse_args(argv)
    try:
        if args.command == "localization":
            result = evaluate_localization(args.gold, args.predictions, args.eta, args.delta)
        elif args.command == "stages":
            result = compare_stages(args.gold, {k: getattr(args, k) for k in ("A", "B", "C")},
                                    args.eta, args.delta)
        elif args.command == "runs":
            result = compare_runs(args.manifest, args.baseline, args.metric, args.test, args.confidence)
        elif args.command == "ratings":
            result = evaluate_ratings(args.reviews)
        else:
            result = evaluate_study(args.participants, args.tasks, args.design, args.tests, args.confidence)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

