
import argparse
import csv
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys

from response_validation import parse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))


def frozen_inputs(config):
    content = (HERE / "frozen_inputs.jsonl").read_bytes()
    if hashlib.sha256(content).hexdigest() != config["input_sha256"]:
        raise ValueError("Unified frozen input hash mismatch")
    rows = [json.loads(line) for line in content.splitlines()]
    with (ROOT / "data/Test154/test.csv").open(encoding="utf-8-sig", newline="") as stream:
        source = {r["sample_id"]: (r["text"], r["category"]) for r in csv.DictReader(stream)}
    if len(rows) != 154 or len({r["sample_id"] for r in rows}) != 154 or len(source) != 154:
        raise ValueError("Expected 154 unique Test154 inputs")
    for row in rows:
        if set(row) != {"sample_id", "requirement", "category", "nlp", "rules"}:
            raise ValueError("Unexpected Unified input fields")
        if source[row["sample_id"]] != (row["requirement"], row["category"]):
            raise ValueError("Unified input identity mismatch")
    return rows


def rebuild_observations(rows):
    from pipeline import localization, pattern_matching, preprocessing

    detector = localization.load("syntactic", True)["AmbiguityPatternDetector"]
    for row in rows:
        text, category = row["requirement"], row["category"]
        nlp, doc = preprocessing.preprocess(text)
        rules = pattern_matching.match(text, category, {"AmbiguityPatternDetector": detector}, doc)
        yield dict(sample_id=row["sample_id"], requirement=text, category=category, nlp=nlp, rules=rules)


def payload(config, row):
    return dict(config["parameters"], messages=[
        dict(role="system", content=config["prompt"]),
        dict(role="user", content=json.dumps(row, ensure_ascii=False)),
    ])


def price(inputs, cached, outputs):
    return ((inputs - cached) * Decimal(".30") + cached * Decimal(".006")
            + outputs * Decimal("1.20")) / 1000000


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def main():
    parser = argparse.ArgumentParser(description="Check or run the formal Unified localization requests.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--rebuild-inputs", action="store_true",
                        help="Offline only. Save locally regenerated observations for comparison.")
    args = parser.parse_args()
    if args.live and (args.rebuild_inputs or not os.getenv("LMA_API_KEY")):
        parser.error("--live requires LMA_API_KEY and uses only the frozen inputs")
    config = json.loads((HERE / "run_configuration.json").read_bytes())
    rows = frozen_inputs(config)
    args.output.mkdir(parents=True)
    if args.rebuild_inputs:
        with (args.output / "rebuilt_inputs.jsonl").open("x", encoding="utf8") as stream:
            for row in rebuild_observations(rows):
                write_line(stream, row)
    if not args.live:
        with (args.output / "requests.jsonl").open("x", encoding="utf8") as stream:
            for row in rows:
                write_line(stream, dict(sample_id=row["sample_id"], request=payload(config, row)))
        return

    from openai import OpenAI

    occupied = Decimal(0)
    budget_exhausted = False
    with OpenAI(api_key=os.environ["LMA_API_KEY"], base_url="https://api.deepseek.com", max_retries=0,
                timeout=150) as client, (args.output / "requests.jsonl").open("x", encoding="utf8") as requests, (
        args.output / "raw_responses.jsonl"
    ).open("x", encoding="utf8") as responses, (args.output / "predictions.jsonl").open("x", encoding="utf8") as predictions:
        for row in rows:
            request = payload(config, row)
            reserve = price(len(json.dumps(request, ensure_ascii=False).encode()) + 2048,
                            0, request["max_tokens"])
            coords, envelope, status, http = [], None, "budget_not_sent", None
            budget_exhausted |= occupied + reserve > Decimal(config["cap_usd"])
            if not budget_exhausted:
                write_line(requests, dict(sample_id=row["sample_id"], request=request))
                try:
                    response = client.chat.completions.with_raw_response.create(**request)
                    http = response.status_code
                    envelope = response.parse().model_dump(mode="json")
                    choice = envelope["choices"][0]
                    if choice["finish_reason"] != "stop":
                        raise ValueError("incomplete_response")
                    parsed = parse(choice["message"]["content"], row)
                    status = parsed["status"]
                    coords = [dict(char_start=s["start"], char_end=s["end"], predicted_type=row["category"])
                              for s in parsed["spans"]]
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    status = str(exc) if type(exc) is ValueError and envelope else "invalid_response"
                except Exception as exc:
                    http = getattr(exc, "status_code", http)
                    status = type(exc).__name__
                usage = (envelope or {}).get("usage") or {}
                if usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
                    occupied += price(usage["prompt_tokens"], usage.get("prompt_cache_hit_tokens") or 0,
                                      usage["completion_tokens"])
                else:
                    occupied += reserve
            write_line(responses, dict(sample_id=row["sample_id"], status=status, http_status=http,
                                       response=envelope, budget_occupied_usd=str(occupied)))
            write_line(predictions, dict(sample_id=row["sample_id"], text=row["requirement"], predicted_spans=coords))


if __name__ == "__main__":
    main()

