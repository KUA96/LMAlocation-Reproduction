"""Input contracts shared by the offline evaluation commands."""

from dataclasses import dataclass

TYPES = ("lexical", "syntactic", "semantic", "pragmatic", "syntax", "language_error")


def index(records, key):
    """Index JSON objects by a nonempty string, rejecting ambiguous identities."""
    if not isinstance(records, list):
        raise ValueError(f"Expected an array of records keyed by {key}")
    result = {}
    for record in records:
        value = record.get(key) if isinstance(record, dict) else None
        if not isinstance(value, str) or not value.strip() or value in result:
            raise ValueError(f"Missing, invalid or duplicate {key}: {value!r}")
        result[value] = record
    return result


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


def span(record, text, kind):
    start, end = record["char_start"], record["char_end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f"Invalid character interval: {start!r}, {end!r}")
    if not text[start:end].strip():
        raise ValueError("Whitespace-only span")
    if kind not in TYPES:
        raise ValueError(f"Unknown ambiguity type: {kind!r}")
    return Span(start, end, kind)


def references(records):
    result = {}
    for sample_id, row in index(records, "sample_id").items():
        try:
            text, kind = row["text"], row["gold_type"]
            provenance = row.get("provenance", "unspecified")
            items = row["gold_spans"]
            if not isinstance(text, str) or not isinstance(items, list) or not items:
                raise ValueError("Expected text and a nonempty gold_spans array")
            if provenance not in ("derived", "human_verified", "unspecified"):
                raise ValueError("Invalid provenance")
            component_ids = [item["component_id"] for item in items]
            if any(type(i) not in (str, int) or i == "" for i in component_ids):
                raise ValueError("Invalid component ID")
            spans = [span(item, text, kind) for item in items]
            if len(set(spans)) != len(spans) or len(set(component_ids)) != len(spans):
                raise ValueError("Duplicate gold component")
            result[sample_id] = text, kind, provenance, spans
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid reference {sample_id}: {exc}") from exc
    if not result:
        raise ValueError("Reference cohort is empty")
    return result


def prediction(row, text):
    if row is None:
        return [], "missing", "No prediction record"
    status = row.get("status", "ok")
    try:
        if row.get("text", text) != text:
            raise ValueError("Prediction text differs from reference")
        if status == "failed":
            return [], "failed", str(row.get("error", "Inference failed"))
        if status != "ok":
            raise ValueError(f"Unsupported prediction status: {status!r}")
        items = row["predicted_spans"]
        if not isinstance(items, list):
            raise ValueError("Expected a predicted_spans array")
        spans = [span(item, text, item["predicted_type"]) for item in items]
        return spans, "ok" if spans else "no_output", None
    except (KeyError, TypeError, ValueError) as exc:
        return [], "invalid", str(exc)

