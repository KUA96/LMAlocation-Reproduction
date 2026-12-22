"""Reconstructed from the archived RQ4 workbook and audited scoring protocol."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

WORKBOOK = Path(__file__).with_name("participant_responses.xlsx")

PARTICIPANTS = tuple(f"P{i:02}" for i in range(1, 21))
CASES = tuple(f"T{i:02}" for i in range(1, 13))
HEADER = ("案例编号", "原始需求", "辅助前｜是否存在歧义", "辅助前｜歧义片段",
          "辅助后｜是否存在歧义", "辅助后｜歧义片段", "发现歧义帮助", "理解歧义帮助",
          "片段定位帮助", "修订帮助")


def coordinates(text, raw):
    spans = []
    for part in (raw or "").split("｜"):
        quote = part.strip()
        if not quote:
            continue
        matches = [m.span() for m in re.finditer(re.escape(quote), text)
                   if (not quote[0].isalnum() or not m.start() or not text[m.start()-1].isalnum())
                   and (not quote[-1].isalnum() or m.end() == len(text) or not text[m.end()].isalnum())]
        if len(matches) != 1:
            raise ValueError("A declared span does not have a unique aligned source match")
        spans.append(list(matches[0]))
    return spans


def load(workbook):
    from openpyxl import load_workbook

    book = load_workbook(workbook, read_only=True, data_only=True)
    tasks = []
    texts = {}
    try:
        if tuple(book.sheetnames) != PARTICIPANTS:
            raise ValueError("Expected the 20 formal participant worksheets")
        for sheet in book:
            rows = list(sheet.iter_rows(max_col=10, values_only=True))
            if rows[4] != HEADER or sheet.sheet_state != "visible":
                raise ValueError("Unexpected worksheet structure")
            cases = [r for r in rows[5:] if r[0] in CASES]
            if tuple(r[0] for r in cases) != CASES:
                raise ValueError("Expected exactly T01–T12 on every sheet")
            for case, text, before, span_before, after, span_after, *ratings in cases:
                if not isinstance(text, str) or not text or texts.setdefault(case, text) != text:
                    raise ValueError("Inconsistent requirement across worksheets")
                if any(type(score) is not int or score not in range(1, 6) for score in ratings):
                    raise ValueError("Missing or invalid 1–5 rating")
                stages = []
                for decision, quote in ((before, span_before), (after, span_after)):
                    if decision not in ("是", "否", "不确定") or bool(quote) != (decision != "否"):
                        raise ValueError("Unexpected judgment/trigger combination")
                    spans = coordinates(text, quote)
                    stages.append(dict(identified=int(decision == "是"), judgment=decision, spans=spans))
                tasks.append(dict(participant=sheet.title, case=case, text=text, stages=stages, ratings=ratings))
    finally:
        book.close()
    return tasks


def write_summary(data, output):
    with output.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Validate the packaged formal RQ4 workbook in memory.")
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    args = parser.parse_args()
    tasks = load(args.workbook)
    print(json.dumps(dict(pairs=len(tasks), stages=2*len(tasks), ratings=4*len(tasks),
                          judgments=[Counter(t["stages"][i]["judgment"] for t in tasks) for i in (0, 1)]),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
