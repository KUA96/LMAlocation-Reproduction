"""Independent RQ4 resampling reconstructed from the archived statistical method.

From the package root (requires NumPy and openpyxl):
  python -B experiments/RQ4/human_assistance/statistical_analysis.py --output rq4-statistics.json
The default inputs are the local workbook and frozen Test154 CSV. The output
contains aggregates only. Keep the workbook local pending distribution approval.

For 95% percentile intervals, resample participants and cases independently
with replacement, preserving each before/after pair. The additional fixed-case
interval resamples participants alone. The two-sided randomization test swaps
whole participant clusters, uses plus-one correction and adjusts four p-values
with Holm. DRAWS and SEED apply. All participants completed the same cases in
a fixed before/after order, so practice and memory effects remain possible.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate import METRICS, RATINGS, inputs, score, summarize
from prepare_data import load, write_summary

DRAWS = 20_000
SEED = 20261213


def interval(values):
    return [float(x) for x in np.quantile(values, [.025, .975])]


def holm(p):
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def resample(tasks, pairs):
    rng = np.random.default_rng(SEED)
    counts = np.asarray(pairs).reshape(20, 12, 2, 4, 2)
    ratings = np.asarray([t["ratings"] for t in tasks]).reshape(20, 12, 4)
    people = rng.multinomial(20, np.full(20, 1/20), size=DRAWS)
    cases = rng.multinomial(12, np.full(12, 1/12), size=DRAWS)
    weights = people[:, :, None] * cases[:, None, :]
    cells = counts.reshape(240, 16)
    totals = (weights.reshape(DRAWS, 240) @ cells).reshape(DRAWS, 2, 4, 2)
    scores = totals[..., 0] / totals[..., 1]
    boot = scores[:, 1] - scores[:, 0]
    boot_ratings = weights.reshape(DRAWS, 240) @ ratings.reshape(240, 4) / 240
    fixed = (people @ counts.sum(axis=1).reshape(20, 16)).reshape(DRAWS, 2, 4, 2)
    fixed_scores = fixed[..., 0] / fixed[..., 1]
    participant = counts.sum(axis=1)
    actual = participant.sum(axis=0)
    actual_scores = actual[..., 0] / actual[..., 1]
    delta = actual_scores[1] - actual_scores[0]
    swaps = rng.integers(0, 2, size=(DRAWS, 20))
    transfer = (swaps @ (participant[:, 1] - participant[:, 0]).reshape(20, 8)).reshape(DRAWS, 4, 2)
    before, after = actual[0] + transfer, actual[1] - transfer
    perm = after[..., 0] / after[..., 1] - before[..., 0] / before[..., 1]
    p = (1 + np.sum(np.abs(perm) >= np.abs(delta), axis=0)) / (DRAWS + 1)
    adjusted = holm(p)
    return (
        {m: dict(ci=interval(boot[:, i]), fixed_case_ci=interval(fixed_scores[:, 1, i]-fixed_scores[:, 0, i]),
                 p_raw=float(p[i]), p_holm=float(adjusted[i])) for i,m in enumerate(METRICS)},
        {m: dict(ci=interval(boot_ratings[:, i])) for i,m in enumerate(RATINGS)},
    )


def archived():
    path = Path(__file__).with_name("RQ4_metrics.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {"修订帮助": "澄清辅助"}
    return {labels.get(r["metric"], r["metric"]): dict(
        ci=[float(r["ci_low"]), float(r["ci_high"])],
        **({k: float(r[k]) for k in ("p_raw", "p_holm")} if r["p_raw"] else {}),
    ) for r in rows if r["phase"] in ("after_minus_before", "subjective_help")}


def comparisons(values, sealed):
    output = {}
    for name, value in values.items():
        old = sealed[name]
        diff = dict(ci=[a-b for a,b in zip(value["ci"], old["ci"])])
        diff.update({k: value[k]-old[k] for k in ("p_raw", "p_holm") if k in old})
        output[name] = dict(archived=old, recomputed=value, difference=diff)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    args = parser.parse_args()
    tasks = load(args.workbook)
    pairs = score(tasks, args.gold)
    objective, subjective = resample(tasks, pairs)
    sealed = archived()
    result = summarize(tasks, pairs)
    result.update(seed=SEED, draws=DRAWS, table28_inference=comparisons(objective, sealed),
                  table29_inference=comparisons(subjective, sealed))
    write_summary(result, args.output)


if __name__ == "__main__":
    main()
