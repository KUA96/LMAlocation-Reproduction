"""Check contiguous token boundaries against a fixed reviewed contrast."""
import re


def tokens(text):
    return list(re.finditer(r"\w+(?:['’]\w+)*|[^\w\s]", text))


def locate(text, candidate):
    if not candidate:
        return None
    candidate = candidate.strip().strip('"“”')
    matches = [
        [m.start(), m.end()]
        for m in re.finditer(re.escape(candidate), text)
        if is_boundary(text, [m.start(), m.end()])
    ]
    return matches[0] if len(matches) == 1 else None


def is_boundary(text, span):
    ts = tokens(text)
    return (bool(span) and span[0] < span[1]
            and span[0] in {t.start() for t in ts}
            and span[1] in {t.end() for t in ts})


def validate(text, candidate, interpretation_result, contrast):
    result = {"candidate": candidate, "complete": None, "minimal": None,
              "proposed": None, "trials": [], "evidence_source": contrast.get("source")}
    if interpretation_result["status"] != "validated":
        return dict(result, status="blocked_by_interpretations")
    if contrast.get("representation") == "discontinuous":
        return dict(result, status="out_of_scope")
    evidence = interpretation_result["type_specific_evidence"]["anchors"]
    required = [a for a in evidence if a["role"] in ("trigger", "connector")]
    if not required:
        return dict(result, status="uncertain")
    hull = [min(a["start"] for a in required), max(a["end"] for a in required)]
    if not is_boundary(text, hull):
        return dict(result, status="uncertain")
    if contrast.get("representation") != "contiguous":
        return dict(result, status="uncertain")
    if not is_boundary(text, candidate):
        return dict(result, status="invalid_candidate", proposed=hull, complete=False)

    start, end = candidate

    def covers(left, right):
        return all(left <= a["start"] and a["end"] <= right for a in required)

    result["complete"] = covers(start, end)
    inside = [t for t in tokens(text) if start <= t.start() and t.end() <= end]
    for i, left in enumerate(inside):
        for right in inside[i:]:
            bounds = [left.start(), right.end()]
            if bounds != candidate:
                result["trials"].append({
                    "span": bounds, "covers_same_contrast": covers(*bounds),
                })
    result["minimal"] = result["complete"] and not any(
        t["covers_same_contrast"] for t in result["trials"]
    )
    if result["minimal"]:
        return dict(result, status="validated")
    status = "boundary_too_large" if result["complete"] else "boundary_incomplete"
    return dict(result, status=status, proposed=hull)


def validate_independent(text, candidate_spans, anchors):
    """Check coverage of independently identified anchors using source token intervals."""
    result = dict(candidate=candidate_spans, complete=None, minimal=None, proposed=None, trials=[])
    required = [a for a in anchors if a["role"] in ("trigger", "connector")]
    if not required:
        return dict(result, status="uncertain", reason="No independently established necessary anchor.")
    spans = [[a["start"], a["end"]] for a in required]
    if not all(is_boundary(text, s) and text[s[0]:s[1]] == a["text"] for s,a in zip(spans, required)):
        return dict(result, status="uncertain", reason="A necessary anchor does not align to source tokens.")
    source = [list(t.span()) for t in tokens(text)]

    def covered(intervals):
        return {i for i,(a,b) in enumerate(source) if any(left <= a and b <= right for left,right in intervals)}

    def groups(indices):
        result = []
        prior = -2
        for i in sorted(indices):
            if i == prior + 1:
                result[-1][1] = source[i][1]
            else:
                result.append(source[i].copy())
            prior = i
        return result

    needed = covered(spans)
    minimum = groups(needed)
    representation = "discontinuous" if len(minimum) > 1 else "contiguous"
    result["representation"] = representation
    if (not candidate_spans or not all(is_boundary(text, s) for s in candidate_spans) or
            any(left[1] > right[0] for left,right in zip(candidate_spans,candidate_spans[1:]))):
        return dict(result, status="invalid_candidate", proposed=minimum, complete=False,
                    reason="Agent candidate has no unique, legal token intervals.")
    actual = covered(candidate_spans)
    result["complete"] = needed <= actual
    # Coverage is monotone: if no single-token removal preserves it,
    # no strict subset of the candidate tokens can preserve it either.
    for i in sorted(actual):
        reduced = actual - {i}
        result["trials"].append(dict(removed_token=source[i], spans=groups(reduced),
                                     covers_same_contrast=needed <= reduced))
    result["minimal"] = result["complete"] and not any(t["covers_same_contrast"] for t in result["trials"])
    if result["minimal"]:
        return dict(result, status="validated")
    return dict(result, status="boundary_too_large" if result["complete"] else "boundary_incomplete",
                proposed=minimum)
