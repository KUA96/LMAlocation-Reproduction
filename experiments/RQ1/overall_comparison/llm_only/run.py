"""Check request construction offline, or explicitly submit a new direct localization run."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_inputs import TEST154, inputs, prediction, write
from client import configure, request

HERE = Path(__file__).resolve().parent


def binding():
    bundle = json.loads((HERE / "config.json").read_bytes())
    raw = (HERE / "prompt.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != bundle["prompt_sha256"]:
        raise ValueError("Unexpected prompt bytes")
    return bundle["configuration"], raw.decode("utf-8")


def offline_request(cfg, prompt, row):
    capture = {}

    def mock_urlopen(wire, timeout):
        capture.update(url=wire.full_url, timeout=timeout, body=json.loads(wire.data))
        return io.BytesIO(json.dumps({"model": cfg["model"], "choices": [
            {"finish_reason": "stop", "message": {"content": '{"spans":[]}'}}]}).encode())

    with patch("urllib.request.urlopen", mock_urlopen):
        request(cfg, "offline-placeholder", prompt, row, {})
    return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TEST154)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", choices=("run1", "run2", "run3"), required=True)
    parser.add_argument("--live", action="store_true", help="Explicit opt-in for a fresh paid run")
    args = parser.parse_args()
    cfg, prompt = binding()
    cohort = inputs(args.input)
    if not args.live:
        write(args.output, {"run": args.run, "sample_count": len(cohort),
                            "example": offline_request(cfg, prompt, cohort[0])})
        return
    if args.output.exists():
        parser.error("Use a new output path")
    token = configure(cfg)
    results = []
    for row in cohort:
        audit = {}
        try:
            spans = request(cfg, token, prompt, row, audit)
            if audit["finish_reason"] != "stop" or audit["response_model"] != cfg["model"]:
                raise ValueError("Unexpected finish reason or model")
            if args.run != "run1" and (audit.get("usage") or {}).get("completion_tokens", 0) >= cfg["max_tokens"]:
                raise ValueError("Output reached the historical repeat-run cap")
            results.append(prediction(row, spans, "ok"))
        except (OSError, KeyError, IndexError, ValueError, TypeError):
            results.append(prediction(row, [], "failed"))
    write(args.output, results)


if __name__ == "__main__":
    main()
