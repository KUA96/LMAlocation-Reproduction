
import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from contextlib import ExitStack
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from pipeline import localization, pattern_matching, preprocessing, prompt_builder, runner
from pipeline.config import Config
from pipeline.m123_v4_transport import live
from pipeline.schemas import Sample

import a3_coordinates
import generalist


def prepare(sample, group, config):
    prep, doc = preprocessing.preprocess(sample.requirement)
    load = generalist.load if group == "A2" else localization.load
    agent = load(sample.ambiguity_type, True)
    patterns = (pattern_matching.match(sample.requirement, sample.ambiguity_type, agent, doc)
                if config.pattern_matching else None)
    build = generalist.prompt if group == "A2" else prompt_builder.build
    return agent, build(sample, agent, prep, patterns, config)


def request_payload(agent, user, metadata, group):
    payload = {field: metadata[field] for field in ("model", "temperature", "seed", "base_url")}
    payload.update(messages=[dict(role="system", content=agent["SYS_PROMPT"]),
                             dict(role="user", content=user)], stream=False)
    if group == "A2":
        payload["response_format"] = {"type": "json_object"}
    return payload


def complete_response(raw, envelope, model):
    choice = envelope["choices"][0]
    if (envelope.get("model") != model or choice.get("finish_reason") != "stop"
            or choice["message"]["content"] != raw):
        raise ValueError("Incomplete or mismatched Agent response")


def a3_parse(sample, agent, raw, envelope):
    complete_response(raw, envelope, "deepseek-flash")
    record = localization.parse(agent, sample.ambiguity_type, raw, envelope)
    mapping = a3_coordinates.resolve(sample.requirement, raw,
                                     json_components=sample.ambiguity_type == "semantic")
    record["source_trigger"] = mapping
    return record, mapping["spans"]


def prediction(sample, coords):
    return dict(sample_id=sample.sample_id, text=sample.requirement,
                predicted_spans=[dict(char_start=a, char_end=b, predicted_type=sample.ambiguity_type)
                                 for a, b in coords])


def run_sample(sample, group, config, output, send_live, round_number):
    request_log = output / "agent_request.json"
    response_log = output / "agent_response.json"
    original_request = localization.request

    def send(agent, user, *, metadata):
        metadata.update(max_retries=0, timeout_seconds=180, model_calls=1)
        payload = request_payload(agent, user, metadata, group)
        request_log.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf8")
        if group == "A2":
            raw, envelope = generalist.call(payload, metadata)
        elif group == "A3" and round_number == 1:
            import httpx
            url = payload["base_url"].rstrip("/") + "/chat/completions"
            with httpx.Client(timeout=180, transport=httpx.HTTPTransport(retries=0)) as client:
                response = client.post(url, json={k: v for k, v in payload.items() if k != "base_url"},
                                       headers={"Authorization": "Bearer " + os.environ["LMA_API_KEY"]})
            metadata["http_status"] = response.status_code
            response.raise_for_status()
            envelope = response.json()
            raw = envelope["choices"][0]["message"]["content"]
        else:
            raw, envelope = original_request(agent, user, metadata=metadata)
        response_log.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf8")
        complete_response(raw, envelope, payload["model"])
        return raw, envelope

    if group == "A3" or not send_live:
        agent, prompt = prepare(sample, group, config)
        metadata = generalist.metadata(agent, True) if group == "A2" else localization.request_metadata(agent, True)
        if not send_live:
            payload = request_payload(agent, prompt["user"], metadata, group)
            request_log.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf8")
            return {"status": "request_prepared"}, []
        raw, envelope = send(agent, prompt["user"], metadata=metadata)
        record, coords = a3_parse(sample, agent, raw, envelope)
        return dict(status="ok", localization=record, http_status=metadata["http_status"]), coords

    def generalist_parse(_agent, category, raw, body):
        value, coords = generalist.decode(raw, sample.requirement, category)
        loc, mapping = generalist.adapter(value, coords)
        return dict(loc, raw_response=raw, response_envelope=body), mapping

    with ExitStack() as stack:
        stack.enter_context(patch.object(localization, "request", send))
        if group == "A2":
            def parse(_agent, category, raw, body):
                nonlocal mapping
                loc, mapping = generalist_parse(_agent, category, raw, body)
                return loc

            mapping = None
            for module, name, method in (
                (localization, "load", generalist.load),
                (localization, "request_metadata", generalist.metadata),
                (prompt_builder, "build", generalist.prompt),
                (localization, "parse", parse),
                (runner, "resolve", lambda *_args, **_kwargs: mapping),
            ):
                stack.enter_context(patch.object(module, name, method))
        result = runner.run(sample, config, offline=False, localizer_exchange=live(output / "joint2"))
    return result, result["final_trigger_spans"]


def main():
    parser = argparse.ArgumentParser(description="Run one RQ2 ablation configuration.")
    parser.add_argument("group", choices=("A1", "A2", "A3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.live and not os.getenv("LMA_API_KEY"):
        parser.error("--live requires LMA_API_KEY")
    with (ROOT / "data/Test154/test.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = [Sample(r["sample_id"], r["text"], r["category"]) for r in csv.DictReader(stream)]
    if len(samples) != 154 or len({sample.sample_id for sample in samples}) != 154:
        raise ValueError("Expected 154 unique Test154 samples")
    config = Config(pattern_matching=args.group != "A1", include_pattern_candidates=args.group != "A1",
                    postprocessing=args.group != "A3", revision=args.group != "A3")
    if args.live:
        preprocessing.model()
        preprocessing.constituency()
    args.output.mkdir(parents=True)
    run_config = dict(group=args.group, round=args.round, live=args.live, config=asdict(config),
                      agent_timeout_seconds=180, automatic_retries=0)
    (args.output / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf8")
    with (args.output / "results.jsonl").open("x", encoding="utf8") as results, (
        args.output / ("predictions.jsonl" if args.live else "preflight.jsonl")
    ).open("x", encoding="utf8") as predictions:
        for sample in samples:
            output = args.output / sample.sample_id
            output.mkdir()
            try:
                result, coords = run_sample(sample, args.group, config, output, args.live, args.round)
            except Exception as exc:
                result, coords = dict(status="failed", error_type=type(exc).__name__,
                                      http_status=getattr(exc, "status_code", None)), []
            results.write(json.dumps({"sample_id": sample.sample_id, "result": result}, ensure_ascii=False) + "\n")
            row = prediction(sample, coords) if args.live else dict(sample_id=sample.sample_id, status=result["status"])
            predictions.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.flush()
            predictions.flush()


if __name__ == "__main__":
    main()

