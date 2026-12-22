"""Recover source intervals independently from optional scalar postprocessing."""
import json

from shared.legacy_reply_evidence import component_proposals, parse_reply
from shared.span_validation import is_boundary
from pipeline.schemas import locations


def resolve_json_components(text, declaration):
    """Resolve the entire ordered set or leave its coordinates empty."""
    result = dict(status="invalid_components", text="", spans=[], possible_locations=[],
                  declarations=[declaration], components=[], format="json_array")
    try:
        parts = json.loads(declaration)
    except (ValueError, TypeError):
        return result
    if not isinstance(parts, list) or any(not isinstance(part, str) or not part.strip() for part in parts):
        return result
    if not parts:
        return dict(result, status="empty_components")
    if len(set(parts)) != len(parts):
        return result
    for part in parts:
        hits = [span for span in locations(text, part) if is_boundary(text, span)]
        result["components"].append(dict(text=part, possible_locations=hits,
                                         span=hits[0] if len(hits) == 1 else None))
    if any(component["span"] is None for component in result["components"]):
        return dict(result, status="components_unresolved")
    spans = [component["span"] for component in result["components"]]
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        return result
    return dict(result, status="explicit_components", spans=spans, text=" … ".join(parts))


def resolve(text, raw, *, json_components=False):
    fields = parse_reply(raw, text)
    declared = fields["_trigger_occurrences"]
    if json_components:
        if len(declared) != 1 or any(key in fields for key in ("Trigger Alternatives", "Trigger Components", "Trigger Spans")):
            return dict(status="invalid_components", text="", spans=[], possible_locations=[],
                        declarations=declared, components=[], format="json_array")
        return resolve_json_components(text, declared[0])
    trigger = declared[0] if len(declared) == 1 else ""
    trigger = trigger.strip().strip('"“”`').strip()
    result = dict(status="unresolved", text=trigger, spans=[], possible_locations=[],
                  declarations=declared, components=None)
    if "Trigger Alternatives" in fields or len(declared)>1 or (
            "Trigger Components" in fields and "Trigger Spans" in fields):
        return dict(result,status="alternatives_unresolved",alternatives=fields.get("Trigger Alternatives",declared))
    if "Trigger Components" in fields or "Trigger Spans" in fields:
        try:
            if "Trigger Components" not in fields:
                fields["Trigger Components"]=fields["Trigger Spans"]
            proposed=component_proposals(fields,text)["items"]
            result["components"]=proposed
            if not proposed or not all(p["span"] for p in proposed):
                return dict(result,status="components_unresolved")
            spans=sorted(p["span"] for p in proposed)
            if any(left[1]>right[0] for left,right in zip(spans,spans[1:])):
                return dict(result,status="invalid_components")
            return dict(result,status="explicit_components",spans=spans)
        except (TypeError,ValueError):
            return dict(result,status="invalid_components")
    if trigger and trigger.casefold() not in {"none","n/a"}:
        literal=locations(text,trigger)
        # A word-internal substring does not compete with a full-token match.
        # Keep literal hits for audit and preserve ambiguity among aligned hits.
        aligned=[span for span in literal if is_boundary(text,span)]
        found=aligned or literal
        result["literal_locations"]=literal
        return dict(result,status="unique_scalar" if len(found)==1 else "ambiguous_scalar" if found else "unresolved",
                    spans=found if len(found)==1 else [],possible_locations=found)
    return result
