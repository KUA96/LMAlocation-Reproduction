"""P and D are separate observations. Only the last join admits a pair."""
from itertools import combinations

SUPPORTED = "supported"
STATES = {SUPPORTED, "unknown", "contradicted"}


def plausible_if(anchored, checked, positive, *, refuted=False, unresolved=False):
    """Only proven conflicts refute. Missing checks never count as support."""
    if refuted:
        return False
    return True if anchored and checked and positive and not unresolved else None


def distinct_if(comparable, anchored, contrast, equivalent):
    if not comparable or (contrast and equivalent):
        return None
    if equivalent:
        return False
    return True if anchored and contrast else None


def valid_pair(left, right, difference):
    return left == right == difference == SUPPORTED


def finish(evidence):
    detail = evidence["independent"]
    readings = detail.get("readings", detail.get("interpretations", []))
    pairs = next(detail[k] for k in ("pairs", "pairwise_distinctness", "pairwise_eligibility") if k in detail)
    states = {}
    # Keep native evidence in place. References avoid duplicating large trees.
    def observation(row, key, fallback):
        diagnostics = row.get("diagnostics") or row.get("reasons") or []
        if isinstance(diagnostics, dict):
            diagnostics = [diagnostics]
        if not diagnostics:
            reason = row.get("reason") or row.get("sense_match_reason") or row.get("evidence")
            diagnostics = [reason] if isinstance(reason, str) else []
        if row[key] == "unknown" and not diagnostics:
            diagnostics = [fallback]
        refs = sorted(k for k in row if k not in {
            "P", "D", "plausibility", "distinctness", "diagnostics", "reason",
            "valid_pair", "comparison_executed", "reading_id", "reading_pair"
        })
        return dict(status=row[key], evidence_fields=refs, diagnostics=diagnostics)

    for i, row in enumerate(readings, 1):
        rid = row.setdefault("reading_id", f"E{i}")
        if rid in states or row["plausibility"] not in STATES:
            raise ValueError("Invalid P observation")
        row["P"] = observation(row, "plausibility", "Insufficient source evidence.")
        states[rid] = row["plausibility"]
    pending = set(combinations(states, 2))
    valid = []
    for pair in pairs:
        ids = pair.get("reading_pair") or pair["interpretation_pair"]
        ids = tuple(f"E{i}" if isinstance(i, int) else i for i in ids)
        if ids not in pending or pair["distinctness"] not in STATES:
            raise ValueError("Invalid D observation")
        pending.remove(ids)
        pair.update(reading_pair=list(ids))
        pair["D"] = observation(pair, "distinctness", "Insufficient comparative evidence.")
        pair["comparison_executed"] = pair.get("comparison_executed", True)
        pair["valid_pair"] = valid_pair(states[ids[0]], states[ids[1]], pair["distinctness"])
        if pair["valid_pair"]:
            valid.append(list(ids))
    if pending:
        raise ValueError("Missing D observation")
    detail.update(dimensions=["P", "D"], effective_pairs=valid)
    evidence["dimensions"] = ["P", "D"]
    evidence["checks"].pop("groundedness", None)
    if "eligible_reading_ids" in detail:
        detail["eligible_reading_ids"] = [i for i in states if any(i in pair for pair in valid)]
    if "effective_interpretation_indices" in detail:
        detail["effective_interpretation_indices"] = sorted({int(i[1:]) for ids in valid for i in ids})
    return valid


def archive_view(data):
    """Read legacy evidence without translating or re-evaluating any dimension."""
    ev = data.get("inspector", data)
    detail = ev.get("independent", {})
    legacy = (any(v.get("metric") == "G" for v in data.get("results", []))
              or "groundedness" in data or any("groundedness" in x for x in
                  detail.get("readings", detail.get("interpretations", []))))
    version = "legacy-PGD" if legacy else "PD" if (
        data.get("dimensions") == ["P","D"] or detail.get("dimensions") == ["P","D"]) else "unversioned"
    return {"schema": version, "archive": data}



def unavailable(evidence, items, pair_field):
    detail = evidence["independent"]
    note = detail["resource_error"]
    key = "interpretations" if "interpretations" in detail else "readings"
    detail[key] = [dict(reading_id=f"E{i}", plausibility="unknown",
                               diagnostics=[note]) for i in range(1,len(items)+1)]
    detail[pair_field] = [dict(reading_pair=[x["reading_id"],y["reading_id"]],
                               distinctness="unknown",reason=note,comparison_executed=False)
                          for x,y in combinations(detail[key],2)]
    evidence["checks"].update(plausibility=None, distinctness=None)
    finish(evidence)
