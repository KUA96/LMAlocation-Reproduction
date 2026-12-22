"""Recover source intervals independently from optional scalar postprocessing."""
import json
import re
import unicodedata

from shared.legacy_reply_evidence import parse_reply
from shared.span_validation import is_boundary
from .schemas import locations


_TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                             "‐": "-", "‑": "-", "–": "-", "—": "-"})
_UNITS = re.compile(r"\s+|[^\s][\u0300-\u036f]*")


def _normalized(text):
    pieces, offsets = [], []
    for match in _UNITS.finditer(text):
        unit = match.group()
        value = " " if unit.isspace() else unicodedata.normalize("NFKC", unit).translate(_TYPOGRAPHY).casefold()
        pieces.append(value)
        offsets.extend([match.span()] * len(value))
    return "".join(pieces), offsets


def _quote_matches(text, quote):
    literal = locations(text, quote)
    if literal:
        aligned = [span for span in literal if is_boundary(text, span)]
        return aligned or literal, "exact" if aligned else "word_internal_exact", literal
    normalized, offsets = _normalized(text)
    needle, _ = _normalized(quote)
    recovered = set()
    for left, right in locations(normalized, needle):
        start, end = offsets[left][0], offsets[right - 1][1]
        if _normalized(text[start:end])[0] == needle:
            recovered.add((start, end))
    return [list(span) for span in sorted(recovered)], "normalized", literal


def _verbatim_context(text, candidates, context):
    """Use an explicitly repeated source phrase, with two adjacent words as evidence."""
    supported = []
    for start, end in candidates:
        left_words = list(re.finditer(r"\b\w+\b", text[:start]))
        right_words = list(re.finditer(r"\b\w+\b", text[end:]))
        windows = []
        if len(left_words) >= 2:
            windows.append(text[left_words[-2].start():end])
        if len(right_words) >= 2:
            windows.append(text[start:end + right_words[1].end()])
        if left_words and right_words:
            windows.append(text[left_words[-1].start():end + right_words[0].end()])
        phrases = [phrase for phrase in windows if phrase in context and len(locations(text, phrase)) == 1]
        if phrases:
            supported.append(([start, end], phrases))
    return supported[0] if len(supported) == 1 else None


def _map_quote(text, quote, context):
    hits, method, literal = _quote_matches(text, quote)
    chosen = hits[0] if len(hits) == 1 else _verbatim_context(text, hits, context)
    evidence = []
    if method == "normalized":
        # Keep near matches as diagnostics only; publication requires literal slicing.
        return dict(text=quote, possible_locations=[], literal_locations=[], span=None,
                    normalized_locations=hits, match_method=None, status="quote_not_found")
    if chosen and len(hits) > 1:
        chosen, evidence = chosen
        method += "_context"
    return dict(text=quote, possible_locations=hits, literal_locations=literal, span=chosen,
                match_evidence=evidence,
                match_method=method if chosen else None,
                status="matched" if chosen else "ambiguous_match" if hits else "quote_not_found")


def _resolve_components(text, parts, result, context, *, legacy=False):
    if not isinstance(parts, list):
        return result
    if not parts:
        return dict(result, status="empty_components", mapping_status="invalid_quote")
    components = []
    for item in parts:
        quote = item.get("text") if legacy and isinstance(item, dict) else item if not legacy else None
        occurrence = item.get("occurrence") if legacy and isinstance(item, dict) else None
        if not isinstance(quote, str) or not quote.strip() or quote.casefold() in {"none", "n/a"} or (
            occurrence is not None and (type(occurrence) is not int or occurrence <= 0)
        ):
            components.append(dict(text=quote, raw_component=item, span=None,
                                   possible_locations=[], status="invalid_quote"))
            continue
        entry = _map_quote(text, quote, context)
        if occurrence is not None:
            hits = entry["literal_locations"]
            entry["possible_locations"] = hits
            entry["span"] = hits[occurrence-1] if occurrence <= len(hits) else None
            entry["status"] = "matched" if entry["span"] else "quote_not_found"
            entry["match_method"] = "explicit_occurrence" if entry["span"] else None
            entry["match_evidence"] = {"occurrence": occurrence}
        components.append(entry)
    result["components"] = components
    for i, entry in enumerate(components):
        if legacy or entry["status"] != "ambiguous_match":
            continue
        before = [x["span"][1] for x in components[:i] if x["span"]]
        after = [x["span"][0] for x in components[i+1:] if x["span"]]
        if not before and not after:
            continue
        candidates = [span for span in entry["possible_locations"]
                      if max(before, default=0) <= span[0] and span[1] <= min(after, default=len(text))]
        if len(candidates) == 1:
            entry.update(span=candidates[0], status="matched", match_method="ordered_components",
                         match_evidence={"preceding_ends": before, "following_starts": after})
    clashes = {index for i, left in enumerate(components) for j, right in enumerate(components)
               if i < j and left["span"] and right["span"] and (
                   (left["span"][0] < right["span"][1] and right["span"][0] < left["span"][1])
                   if legacy else left["span"][1] > right["span"][0])
               for index in (i, j)}
    for i in clashes:
        components[i].update(span=None, status="conflicting_components", match_method=None)
    spans = sorted(entry["span"] for entry in components if entry["span"])
    assert all(0 <= a < b <= len(text) and text[a:b] == entry["text"]
               for entry in components if entry["span"] for a,b in [entry["span"]])
    status = ("explicit_components" if len(spans) == len(parts) else "partial_components" if spans
              else "ambiguous_match" if any(x["status"] == "ambiguous_match" for x in components)
              else "components_unresolved")
    mapping_status = ("success" if status == "explicit_components" else "partial_success" if spans
                      else "ambiguous_match" if status == "ambiguous_match"
                      else "invalid_quote" if any(x["status"] in {"invalid_quote", "conflicting_components"} for x in components)
                      else "quote_not_found")
    return dict(result, status=status, mapping_status=mapping_status, spans=spans,
                complete_spans=spans if status == "explicit_components" else [],
                text=" … ".join(text[a:b] for a,b in spans))


def resolve_json_components(text, declaration, *, context=""):
    """Resolve each JSON array member while preserving partial evidence."""
    result = dict(status="invalid_components", mapping_status="invalid_quote", text="", spans=[],
                  complete_spans=[], possible_locations=[], declarations=[declaration], components=[], format="json_array")
    try:
        parts = json.loads(declaration)
    except (ValueError, TypeError):
        return result
    return _resolve_components(text, parts, result, context)


def resolve(text, raw, *, json_components=False, source_context=""):
    # Optional already-available source context; never require a downstream Inspector.
    context = "\n".join((raw, source_context))
    fields = parse_reply(raw, text)
    declared = fields["_trigger_occurrences"]
    if json_components:
        if len(declared) != 1 or any(key in fields for key in ("Trigger Alternatives", "Trigger Components", "Trigger Spans")):
            return dict(status="invalid_components", text="", spans=[], possible_locations=[],
                        declarations=declared, components=[], format="json_array",
                        mapping_status="invalid_quote", complete_spans=[])
        return resolve_json_components(text, declared[0], context=context)
    trigger = declared[0] if len(declared) == 1 else ""
    trigger = trigger.strip().strip('"“”`').strip()
    result = dict(status="unresolved", text=trigger, spans=[], possible_locations=[],
                  declarations=declared, components=None)
    if "Trigger Alternatives" in fields or len(declared)>1 or (
            "Trigger Components" in fields and "Trigger Spans" in fields):
        return dict(result,status="alternatives_unresolved",alternatives=fields.get("Trigger Alternatives",declared))
    if "Trigger Components" in fields or "Trigger Spans" in fields:
        result.update(mapping_status="invalid_quote", complete_spans=[], format="legacy_components")
        try:
            parts = json.loads(fields.get("Trigger Components", fields.get("Trigger Spans")))
        except (TypeError, ValueError):
            return dict(result,status="invalid_components")
        return _resolve_components(text, parts, dict(result,status="invalid_components"), context, legacy=True)
    if trigger and trigger.casefold() not in {"none","n/a"}:
        mapped = _map_quote(text, trigger, context)
        result.update(literal_locations=mapped["literal_locations"],
                      possible_locations=mapped["possible_locations"], match_method=mapped["match_method"],
                      match_evidence=mapped.get("match_evidence"), normalized_locations=mapped.get("normalized_locations", []))
        if mapped["span"]:
            start, end = mapped["span"]
            return dict(result, status="unique_scalar", text=text[start:end], spans=[mapped["span"]], mapping_status="success")
        return dict(result, status="ambiguous_match" if mapped["possible_locations"] else "unresolved", mapping_status=mapped["status"])
    return dict(result, mapping_status="invalid_quote")
