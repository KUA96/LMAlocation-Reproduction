"""Inference on explicitly identified independent or paired units."""

from math import isfinite, sqrt
from statistics import mean, stdev

from scipy import stats


def number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return value


def describe(values, confidence=0.95):
    values = [number(v) for v in values]
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be in (0, 1)")
    n = len(values)
    avg = mean(values) if n else None
    sd = stdev(values) if n > 1 else None
    margin = stats.t.ppf((1 + confidence) / 2, n - 1) * sd / sqrt(n) if sd is not None else None
    return {"n": n, "mean": avg, "sd": sd,
            "ci": [float(avg - margin), float(avg + margin)] if margin is not None else None,
            "confidence": confidence}


def compare_units(left, right, design, test="none", confidence=0.95):
    a, b = describe(left, confidence), describe(right, confidence)
    if design == "paired":
        if len(left) != len(right) or test not in ("none", "paired_t", "wilcoxon"):
            raise ValueError("Paired analysis requires aligned units and a paired test")
        diffs = [y - x for x, y in zip(left, right)]
        difference = describe(diffs, confidence)
        effect = difference["mean"] / difference["sd"] if difference["sd"] else None
        p = None
        if test == "paired_t" and difference["sd"]:
            p = stats.ttest_1samp(diffs, 0).pvalue
        elif test == "wilcoxon" and diffs:
            p = stats.wilcoxon(diffs).pvalue if any(diffs) else 1.0
        return {"left": a, "right": b, "difference": difference, "effect_name": "cohen_dz",
                "effect": effect, "test": test, "p": float(p) if p is not None else None}
    if design != "independent" or test not in ("none", "welch_t", "mann_whitney"):
        raise ValueError("Independent analysis requires an independent test")
    difference = b["mean"] - a["mean"] if left and right else None
    ci = effect = p = None
    if a["sd"] is not None and b["sd"] is not None:
        n, m = a["n"], b["n"]
        va, vb = a["sd"] ** 2 / n, b["sd"] ** 2 / m
        if va + vb:
            df = (va + vb) ** 2 / (va * va / (n - 1) + vb * vb / (m - 1))
            margin = stats.t.ppf((1 + confidence) / 2, df) * sqrt(va + vb)
            ci = [float(difference - margin), float(difference + margin)]
            pooled = sqrt(((n - 1) * a["sd"] ** 2 + (m - 1) * b["sd"] ** 2) / (n + m - 2))
            effect = (difference / pooled) * (1 - 3 / (4 * (n + m) - 9))
            if test == "welch_t":
                p = stats.ttest_ind(right, left, equal_var=False).pvalue
        else:
            ci = [difference, difference]
    if test == "mann_whitney" and left and right:
        p = stats.mannwhitneyu(right, left, alternative="two-sided").pvalue
    return {"left": a, "right": b, "difference": {"mean": difference, "ci": ci, "confidence": confidence},
            "effect_name": "hedges_g", "effect": effect, "test": test,
            "p": float(p) if p is not None else None}

