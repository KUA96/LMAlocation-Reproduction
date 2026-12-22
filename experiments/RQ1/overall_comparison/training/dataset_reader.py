"""Interfaces for the frozen dataset. Test references are evaluation-only."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("bert_crf", "roberta_crf", "spanbert")


def _records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _model(model):
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    return ROOT / model


def load_supervised(model, split):
    """Read labeled train/dev only. Sample IDs and original offsets are retained."""
    if split not in ("train", "dev"):
        raise ValueError("Supervised reader accepts only train and dev")
    return _records(_model(model) / f"{split}.jsonl")


def load_test_inputs(model=None):
    """Read the common text/category input, or the corresponding model tokenization."""
    path = ROOT / "test_inputs.jsonl" if model is None else _model(model) / "test.jsonl"
    return _records(path)


def load_final_references(model=None):
    """Use only after model and hyperparameters are locked."""
    path = ROOT / "evaluation_only"
    if model is None:
        return iter(json.loads((path / "test_gold.json").read_text(encoding="utf-8")))
    _model(model)
    return _records(path / f"{model}_test_labels.jsonl")


def restore_span(record, start, end):
    """Restore a 0-based half-open token interval to a raw-text character interval."""
    offsets = record["offset_mapping"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(offsets):
        raise ValueError(f"{record['sample_id']}: invalid token interval")
    if any(record["special_tokens_mask"][start:end]):
        raise ValueError(f"{record['sample_id']}: interval includes special tokens")
    slices = [(a, b) for a, b in offsets[start:end] if a < b]
    if not slices:
        raise ValueError(f"{record['sample_id']}: no non-empty character offsets")
    return min(a for a, _ in slices), max(b for _, b in slices)

