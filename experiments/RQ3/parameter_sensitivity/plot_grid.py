"""Render the archived per-run Figure 4/5 grid without model calls."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

METHODS = ("Rule-only", "BERT-CRF", "RoBERTa-CRF", "SpanBERT", "LLM-only", "LMAlocation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("all_runs_grid.csv"))
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    with options.input.open(encoding="utf-8-sig", newline="") as file:
        data = list(csv.DictReader(file))
    options.output.mkdir(parents=True, exist_ok=True)
    for figure, x, y, held, constant in ((4, "eta", "Hit-F1", "delta", .5),
                                         (5, "delta", "Multi-F1", "eta", .6)):
        points = defaultdict(list)
        for row in data:
            if float(row[held]) == constant:
                points[row["method"], float(row[x])].append(float(row[y]))
        fig, ax = plt.subplots()
        assert {m for m, _ in points} == set(METHODS)
        for method in METHODS:
            xs = sorted(k for m, k in points if m == method)
            assert len(xs) == (5 if figure == 4 else 3)
            assert all(len(points[method, k]) == (1 if method == "Rule-only" else 3) for k in xs)
            ax.plot(xs, [mean(points[method, k]) for k in xs], marker="o", label=method)
        ax.set(xlabel="η" if figure == 4 else "δ", ylabel="Hit-F1" if figure == 4 else "Structured Multi-span F1")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        fig.savefig(options.output / f"figure{figure}.svg", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
