"""Adapters for existing Dev77 archives and injectable, local Inspectors."""
from copy import deepcopy
from dataclasses import dataclass
import re

GROUPS = {
    "lexical": ("Sense Candidates", r"Sense\s+[A-Z0-9]+"),
    "syntactic": ("Structure Explanation", r"(?:解析路径|Parse(?: Path)?)\s*[12AB]"),
    "semantic": ("Readings", r"Reading\s+[A-Z0-9]+"),
    "pragmatic": ("Possible Contexts", r"Context\s+[A-Z0-9]+"),
    "syntax": ("Pattern Readings", r"Pattern\s+[A-Z0-9]+"),
    "language_error": ("Fix Candidates", r"Fix\s+[A-Z0-9]+"),
}


def spans(value, text):
    if not isinstance(value, (tuple, list)):
        raise ValueError("Coordinates must be an array")
    result = []
    for pair in value:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected coordinate pair")
        start, end = pair
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(text) or not text[start:end].strip()
                or (result and start < result[-1][1])):
            raise ValueError("Invalid or unordered coordinates")
        result.append((start, end))
    return tuple(result)


def adapt(archive, coordinate_mapping_record=None, *, recovery_evidence=None):
    """Use the stored Agent parse, optionally paired with a later mapper record."""
    archived = deepcopy(archive)
    sample, loc = archived["sample"], archived["parsed"]
    category = sample["category"]
    field, label = GROUPS[category]
    content = loc["candidate_interpretations"]["raw"]
    if loc["candidate_interpretations"]["field"] != field or content != loc["parsed"][field]:
        raise ValueError("Candidate block conflicts with category parse")
    pattern = rf"(?mi)^[ \t]*(?:[-*]\s*)?({label})[ \t]*[:：][ \t]*"
    matches = list(re.finditer(pattern, content))
    readings = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        piece = content[match.end():end].strip()
        readings.append({"id": f"E{i+1}", "text": piece, "label": match[1],
                         "block_range": [match.end(), end]})
    cause = loc["reason_analysis"]
    if not isinstance(cause, str) or cause != loc["parsed"]["Reason Analysis"]:
        raise ValueError("Conflicting Agent reason_analysis")
    record = deepcopy(coordinate_mapping_record if coordinate_mapping_record is not None else loc["source_trigger"])
    job = dict(sample_id=sample["sample_id"], ambiguity_type=category, requirement=sample["text"],
                original_agent_output=loc, raw_trigger_span=loc["raw_trigger_span"],
                initial_interpretations=readings, reason_analysis=cause,
                coordinate_mapping_record=record)
    if category == "semantic" and recovery_evidence is not None:
        from .agent_span_recovery import recover_agent_spans

        job["original_coordinate_mapping_record"] = deepcopy(loc["source_trigger"])
        if recovery_evidence.get("requirement") != sample["text"] or recovery_evidence.get("sample_id") != sample["sample_id"]:
            recovery = dict(status="mapping_failed", reason="recovery evidence belongs to another sample")
        else:
            recovery = recover_agent_spans(sample["text"], loc["raw_trigger_span"], record,
                                          recovery_evidence.get("tokens", ()))
            recovery["source"] = recovery_evidence.get("source")
        job["agent_span_recovery"] = recovery
        if recovery["status"] == "recovered_mapping_valid":
            job["coordinate_mapping_record"] = recovery["record"]
        elif recovery["status"] == "original_mapping_valid" and "mapping_status" not in record:
            job["coordinate_mapping_record"] = dict(record, mapping_status="success")
    return job


@dataclass(frozen=True)
class Structure:
    requirement: str
    ambiguity_type: str
    roots: tuple
    structural_relations: tuple


def existing_inspector(job):
    """Reuse the existing offline Inspector only; structured decisions remain v4."""
    from mechanisms.inspector_v3 import collect

    return collect(dict(requirement=job["requirement"], category=job["ambiguity_type"],
                        localization=dict(raw_response=job["original_agent_output"]["raw_response"],
                                          source_trigger=job["coordinate_mapping_record"])))


def split_inspector(packet):
    """Only the worker's raw requirement token projection is structural."""
    relation_keys = ("index", "text", "start", "end", "dependency", "head", "pos")
    tokens = tuple({k: row[k] for k in relation_keys} for row in packet.get("structural_relations", []))
    return tokens, deepcopy({k: v for k, v in packet.items() if k != "structural_relations"})

