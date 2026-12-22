"""Recover only exact Agent-declared locations from a trusted local token projection."""

from copy import deepcopy
import json
import re

from .contraction_boundary import word_char


def recover_agent_spans(text, declaration, mapping, tokens):
    """Return a recovery status, evidence and optional replacement mapper record.

    This function binds the declared suffix itself. Full-word candidate generation
    remains the responsibility of CBR-R1.
    """
    from .contracts import spans

    if not isinstance(text, str) or not isinstance(mapping, dict):
        return dict(status="mapping_failed", reason="invalid recovery input")
    try:
        valid_status = mapping.get("mapping_status") == "success" or (
            "mapping_status" not in mapping and mapping.get("status") == "explicit_components")
        if valid_status and spans(mapping.get("spans"), text):
            return dict(status="original_mapping_valid")
    except ValueError:
        return dict(status="mapping_failed", reason="invalid coordinates in successful mapping")
    try:
        parts = json.loads(declaration)
    except (TypeError, ValueError):
        return dict(status="mapping_failed", reason="expected a JSON string array declaration")
    if (not isinstance(parts, list) or not parts or any(not isinstance(q, str) or not q.strip() for q in parts)
            or mapping.get("format") != "json_array" or mapping.get("declarations") != [declaration]):
        return dict(status="mapping_failed", reason="declaration is not bound to the historical component record")

    by_index = {}
    by_start = {}
    for t in tokens:
        if not isinstance(t, dict):
            return dict(status="mapping_failed", reason="invalid token record")
        a, b, index = t.get("start"), t.get("end"), t.get("index")
        if (type(a) is not int or type(b) is not int or type(index) is not int or
                not 0 <= a < b <= len(text) or t.get("text") != text[a:b] or index in by_index or a in by_start):
            return dict(status="mapping_failed", reason="invalid or conflicting token projection")
        by_index[index] = t
        by_start[a] = t
    ordered = sorted(by_start.values(), key=lambda t: t["start"])
    if any(a["end"] > b["start"] for a, b in zip(ordered, ordered[1:])):
        return dict(status="mapping_failed", reason="overlapping token projection")

    components = mapping.get("components") or []
    if len(components) != len(parts) or [v.get("text") for v in components] != parts:
        return dict(status="mapping_failed", reason="declaration and mapper components differ")
    evidence = []
    for quote, old in zip(parts, components, strict=True):
        hits = [[m.start(), m.start()+len(quote)] for m in re.finditer("(?=" + re.escape(quote) + ")", text)]
        if len(hits) > 1:
            return dict(status="ambiguous_mapping", reason="repeated literal declaration", quote=quote, matches=hits)
        if not hits:
            return dict(status="mapping_failed", reason="no exact literal declaration", quote=quote)
        a,b = hits[0]
        if old.get("span") is not None and list(old["span"]) != [a,b]:
            return dict(status="mapping_failed", reason="conflicts with pre-existing component coordinates", quote=quote)
        local = [t for t in ordered if a <= t["start"] and t["end"] <= b]
        if not local or local[0]["start"] != a or local[-1]["end"] != b or any(
                text[x["end"]:y["start"]].strip() for x,y in zip(local,local[1:])):
            return dict(status="mapping_failed", reason="literal does not align to a complete token sequence", quote=quote)
        proof = dict(quote=quote, span=[a,b], tokens=deepcopy(local), prior_span=old.get("span"))
        if quote.casefold() in {"n't","n’t"}:
            prefix = next((t for t in ordered if t["end"] == a), None)
            suffix = local[0]
            head = by_index.get(suffix.get("head"))
            if (not prefix or len(local) != 1 or prefix.get("pos") != "AUX" or not prefix.get("lemma")
                    or suffix.get("pos") not in {"PART","ADV"} or str(suffix.get("lemma","")).casefold() != "not"
                    or suffix.get("dependency") != "neg" or prefix.get("dependency") not in {"aux","auxpass"}
                    or not head or prefix.get("head") != suffix.get("head") or head.get("pos") not in {"VERB","AUX"}
                    or not prefix["text"].isalpha() or (prefix["start"] and word_char(text[prefix["start"]-1]))
                    or (b < len(text) and word_char(text[b]))):
                return dict(status="mapping_failed", reason="suffix lacks contiguous auxiliary and shared predicate evidence", quote=quote)
            proof.update(auxiliary=deepcopy(prefix),predicate=deepcopy(head))
        else:
            if (a and word_char(text[a-1]) and word_char(text[a])) or (
                    b<len(text) and word_char(text[b-1]) and word_char(text[b])):
                return dict(status="mapping_failed", reason="non-suffix declaration crosses a word boundary", quote=quote)
        evidence.append(proof)
    coordinates = [p["span"] for p in evidence]
    try:
        spans(coordinates,text)
    except ValueError:
        return dict(status="mapping_failed", reason="declared components overlap or are out of order")
    updated = deepcopy(mapping)
    updated.update(mapping_status="success",status="recovered_mapping_valid",spans=coordinates,
                   complete_spans=deepcopy(coordinates),text=" … ".join(parts))
    for component, proof in zip(updated["components"],evidence,strict=True):
        component.update(span=proof["span"],status="matched",match_method="agent_span_recovery")
    return dict(status="recovered_mapping_valid",evidence=evidence,record=updated)
