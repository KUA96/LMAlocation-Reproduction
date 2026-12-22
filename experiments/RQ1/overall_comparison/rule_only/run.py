"""Run the frozen deterministic localization baseline offline."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_inputs import TEST154, inputs, prediction, write
from rules import locate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TEST154)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, [prediction(row, locate(row["text"], row["known_category"])[0], "ok")
                        for row in inputs(args.input)])


if __name__ == "__main__":
    main()
