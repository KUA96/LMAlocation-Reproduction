"""Run one explicit offline fixture and write a new, complete result archive."""
import argparse
import json
from pathlib import Path

from .contracts import adapt
from .engine import verify
from .output import assemble_location
from .mock import MockRules, replay
from .rules import Registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_bytes())
    try:
        job = adapt(fixture["agent_archive"], fixture.get("coordinate_mapping_record"))
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        archived = fixture["agent_archive"]
        parsed = archived.get("parsed", {})
        mapping = fixture.get("coordinate_mapping_record", parsed.get("source_trigger", {}))
        result = dict(original_agent_archive=archived, execution_status="failed", failure_stage="adapter",
                      **assemble_location(archived.get("sample", {}).get("text"), mapping),
                      reason_analysis=parsed.get("reason_analysis"),
                      final_interpretations=None, fallback_reason=str(exc), delivery_status="not_attempted")
    else:
        registry = Registry()
        registry.register(job["ambiguity_type"], MockRules(**fixture["mock_rules"]))
        result = verify(job, registry, lambda request: replay(request, fixture["raw_response"]),
                        inspector=lambda _: fixture["inspector_fixture"])
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(dict(synthetic=True, **result), stream, indent=2, ensure_ascii=False)
    return 0 if result["execution_status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())


