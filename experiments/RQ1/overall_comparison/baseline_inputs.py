"""Locate using only sample ID, source text and the known ambiguity category."""
import csv
import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
TEST154 = PACKAGE_ROOT / "data/Test154/test.csv"


def inputs(path=TEST154):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        samples = [{"sample_id": row["sample_id"], "text": row["text"],
                    "known_category": row["category"]} for row in csv.DictReader(stream)]
    if not samples or len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Expected a nonempty input with unique sample IDs")
    return samples


def prediction(row, spans, status):
    return {"sample_id": row["sample_id"], "status": status, "predicted_spans": [
        {"char_start": a, "char_end": b, "predicted_type": row["known_category"]} for a, b in spans
    ]}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
