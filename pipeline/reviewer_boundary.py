"""Carry v2 reviewer annotations alongside independent boundary evidence."""
from copy import deepcopy


def prepare(audit):
    """Keep reviewer ratings outside the trusted contrast-pair channel."""
    boundary = deepcopy(audit["boundary_input"])
    original = audit["original"]
    assessment = audit.get("assessment") or {}
    boundary.update(
        effective_pairs=[],
        reviewer_annotations=deepcopy(dict(
            status=audit["status"],
            original_candidates=original["candidate_explanations"],
            reason_analysis=original["reason_analysis"],
            local_evidence=original["local_evidence"],
            candidate_assessments=assessment.get("candidate_assessments", []),
            pair_assessments=assessment.get("pair_assessments", []),
            reviewer_effective_pairs=audit.get("effective_pairs", []),
        )),
    )
    return boundary


def inspect_annotations(text, annotations, necessary_anchors):
    """Check provenance and record overlap without promoting reviewer quotes."""
    anchor_keys = {
        (a["start"], a["end"], a["text"]) for a in necessary_anchors
    }
    records = []

    def record(owner, kind, quote):
        start, end, value = quote["char_start"], quote["char_end"], quote["text"]
        exact = type(start) is int and type(end) is int and 0 <= start < end <= len(text) and text[start:end] == value
        records.append(dict(owner=owner, kind=kind, source_span=quote,
                            exact_source_match=exact,
                            corroborates_existing_anchor=exact and (start, end, value) in anchor_keys))

    for item in annotations["candidate_assessments"]:
        owner = item["candidate_id"]
        for quote in item["plausibility"]["source_evidence"]:
            record(owner, "P", quote)
        for addition in item["refinement"]["additions"]:
            for quote in addition["source_evidence"]:
                record(owner, "refinement", quote)
    for item in annotations["pair_assessments"]:
        for quote in item["difference"]["source_evidence"]:
            record(item["pair_id"], "D", quote)
    for item in annotations["local_evidence"]:
        if item.get("source_span"):
            record(item["evidence_id"], "local_evidence", item["source_span"])
    return dict(records=records, promoted_anchors=[])
