
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.localization import evaluate_localization
from recompute import predictions, rows


def main():
    parser = argparse.ArgumentParser(description="Score a new RQ2 prediction file against Test154.")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gold = [dict(sample_id=row["sample_id"], text=row["text"], gold_type=row["category"],
                 gold_spans=json.loads(row["gold_spans"]), provenance=row["annotation_provenance"])
            for row in rows(ROOT / "data/Test154/test.csv")]
    result = evaluate_localization(gold, predictions(args.predictions), eta=.6, delta=.5)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

