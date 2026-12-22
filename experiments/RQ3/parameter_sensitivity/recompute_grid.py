
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import product

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evaluation.localization import evaluate_localization
from recompute import predictions, rows


def grid():
    assets = rows(ROOT / "experiments/RQ1/overall_comparison/prediction_assets.csv")
    assert Counter(a["method"] for a in assets) == {
        "Rule-only": 1, "BERT-CRF": 3, "RoBERTa-CRF": 3, "SpanBERT": 3, "LLM-only": 3, "LMAlocation": 3,
    }
    assert len({(a["method"], a["run"]) for a in assets}) == 16
    gold = [dict(sample_id=r["sample_id"], text=r["text"], gold_type=r["category"],
                 gold_spans=json.loads(r["gold_spans"]), provenance=r["annotation_provenance"])
            for r in rows(ROOT / "data/Test154/test.csv")]
    assert len(gold) == 154 and sum(len(r["gold_spans"]) for r in gold) == 212
    for asset in assets:
        path = ROOT / asset["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]
        pred = predictions(path)
        texts = {r["sample_id"]: r["text"] for r in gold}
        assert {r["sample_id"] for r in pred} == texts.keys()
        assert all(r.get("text", texts[r["sample_id"]]) == texts[r["sample_id"]] for r in pred)
        for eta, delta in product((.4, .5, .6, .7, .8), (.3, .5, .7)):
            q = evaluate_localization(gold, pred, eta=eta, delta=delta)["micro"]
            hit, exact = q["hit"], q["exact_span"]
            yield {
                "method": asset["method"], "run": asset["run"], "eta": eta, "delta": delta,
                "Hit-F1": hit["f1"], "Exact Span F1": exact["f1"], "Sample EM": q["sample_level_em"],
                "Token-F1": q["token"]["f1"], "Span-IoU": q["span_iou"], "Boundary-F1": q["boundary"]["f1"],
                "Hit-P": hit["precision"], "Hit-R": hit["recall"], "Exact Span P": exact["precision"],
                "Exact Span R": exact["recall"], "coverage": q["prediction_coverage"],
                "Multi-F1": q["structured_multi_span"]["f1"], "type_match_coverage": q["type_match_coverage"],
                "type_accuracy": q["type_accuracy"], "near_boundary_count": q["near_boundary_count"],
                "all_hit": q["all_hit_rate"], "any_hit": q["any_hit_rate"], "hit_tp": hit["tp"],
                "exact_tp": exact["tp"], "predicted": hit["tp"] + hit["fp"], "reference": hit["tp"] + hit["fn"],
            }


def main():
    parser = argparse.ArgumentParser(description="Recompute the formal 15-point parameter grid from RQ1 predictions.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = list(grid())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()

