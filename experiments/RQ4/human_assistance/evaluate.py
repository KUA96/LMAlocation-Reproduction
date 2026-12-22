"""Reconstructed RQ4 scoring using the unchanged Evaluation 2.0.0 core.

From the package root:
  python -B experiments/RQ4/human_assistance/evaluate.py --output rq4-evaluation.json
Inputs default to the packaged workbook and Test154 reference CSV. References
bind by audited case ID and exact requirement text. Optional JSON references
use sample_id, text, gold_type, provenance and gold_spans. RQ4 uses paired
repeated measures and known positive cases. Explicit no responses retain empty
predictions, and only 是 counts toward identification. Ratings are self-reports.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

from prepare_data import CASES, WORKBOOK, load, write_summary

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluation.localization import evaluate_localization

REFERENCE = ROOT / "data/Test154/test.csv"

METRICS = ("正例识别率", "Hit-F1", "Exact Span F1", "Sample EM")
RATINGS = ("歧义发现", "歧义理解", "片段定位", "澄清辅助")


def read_references(reference_file):
    if reference_file.suffix.lower() != ".csv":
        return json.loads(reference_file.read_bytes())
    with reference_file.open(encoding="utf-8-sig", newline="") as stream:
        return [dict(sample_id=r["sample_id"], text=r["text"], gold_type=r["category"],
                     provenance=r["annotation_provenance"], gold_spans=json.loads(r["gold_spans"]))
                for r in csv.DictReader(stream)]


def score(tasks, reference_file):
    cases = dict(zip(CASES, (
        "language_error_001", "pragmatic_014", "semantic_247", "syntactic_033",
        "lexical_020", "semantic_112", "pragmatic_015", "syntax_055",
        "semantic_218", "pragmatic_016", "semantic_287", "semantic_317",
    ), strict=True))
    references = read_references(reference_file)
    by_id = {r["sample_id"]: r for r in references}
    if len(by_id) != len(references):
        raise ValueError("Duplicate sample IDs in frozen gold")
    gold, predictions = [], [[], []]
    for task in tasks:
        ref = by_id.get(cases[task["case"]])
        if ref is None or ref["text"] != task["text"]:
            raise ValueError("Case-to-reference identity or source text mismatch")
        uid = f'{task["participant"]}:{task["case"]}'
        gold.append({**ref, "sample_id": uid})
        for stage, output in zip(task["stages"], predictions):
            output.append(dict(sample_id=uid, predicted_spans=[
                dict(char_start=a, char_end=b, predicted_type=ref["gold_type"])
                for a, b in stage["spans"]]))
    scored = [evaluate_localization(gold, pred, eta=.6, delta=.5) for pred in predictions]
    detail = [{r["sample_id"]: r["counts"] for r in result["samples"]} for result in scored]
    pairs = []
    for ref, task in zip(gold, tasks):
        phases = []
        for stage, counts in zip(task["stages"], detail):
            q = counts[ref["sample_id"]]
            phases.append([(stage["identified"], 1), (2*q["hit"], q["pred"]+q["gold"]),
                           (2*q["exact"], q["pred"]+q["gold"]), (q["sample_exact"], 1)])
        pairs.append(phases)
    return pairs


def summarize(tasks, pairs):
    objective = {}
    for i, label in enumerate(METRICS):
        counts = [[sum(pair[s][i][j] for pair in pairs) for j in (0, 1)] for s in (0, 1)]
        before, after = [a/b for a,b in counts]
        objective[label] = dict(before=before, after=after, delta=after-before, counts=counts)
    subjective = {}
    for i, label in enumerate(RATINGS):
        scores = [task["ratings"][i] for task in tasks]
        subjective[label] = dict(mean=mean(scores), sample_sd=stdev(scores),
                                 frequencies=[scores.count(i) for i in range(1,6)], n=len(scores))
    return dict(task_pairs=len(tasks), table28=objective, table29=subjective)


def inputs(parser):
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--gold", type=Path, default=REFERENCE, help="Frozen Test154 CSV or reference JSON")
    parser.add_argument("--output", type=Path, required=True, help="New aggregate-only JSON file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    args = parser.parse_args()
    tasks = load(args.workbook)
    write_summary(summarize(tasks, score(tasks, args.gold)), args.output)


if __name__ == "__main__":
    main()
