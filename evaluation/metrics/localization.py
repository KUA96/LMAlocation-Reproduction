"""Shared primitives for the versioned localization evaluation protocol."""

import re

from scipy.optimize import linear_sum_assignment

TOKENIZER_VERSION = "unicode-word-apostrophe-punctuation-v1"
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\s]", re.UNICODE)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def scores(tp, predicted, gold):
    return {"precision": ratio(tp, predicted), "recall": ratio(tp, gold),
            "f1": ratio(2 * tp, predicted + gold),
            "tp": tp, "fp": predicted - tp, "fn": gold - tp}


def matching(weights, gold_count, *, maximize_cardinality=True):
    """Match one-to-one by total score, optionally prioritizing cardinality."""
    if not weights or not gold_count:
        return []
    bonus = min(len(weights), gold_count) + 1 if maximize_cardinality else 0
    matrix = [
        [0 if score is None else bonus + score for score in row] + [0] * len(weights)
        for row in weights
    ]
    pred, gold = linear_sum_assignment(matrix, maximize=True)
    return [(int(i), int(j), weights[i][j]) for i, j in zip(pred, gold)
            if j < gold_count and weights[i][j] is not None]


def token_positions(text, spans):
    offsets = [match.span() for match in TOKEN.finditer(text)]
    return [{i for i, (start, end) in enumerate(offsets) if start < s.end and s.start < end}
            for s in spans]

