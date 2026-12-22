"""Validate reviewed interpretations and type-specific contrast evidence."""
import re
from itertools import combinations

STRATEGIES = {
    "lexical": "sense_feature",
    "syntactic": "attachment",
    "semantic": "scope_order",
    "pragmatic": "antecedent",
    "grammatical": "grammar_analysis",
    "language_error": "repair_meaning",
}


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


DIMENSION_STATES = {True: "supported", False: "contradicted", None: "unknown"}


def source_spans(requirement, text):
    """Return every exact occurrence using Unicode word/punctuation token offsets."""
    tokens = list(re.finditer(r"\w+(?:[’']\w+)*|[^\w\s]", requirement))
    matches = []
    for match in re.finditer(re.escape(text), requirement):
        covered = [i for i, t in enumerate(tokens) if t.start() < match.end()
                   and t.end() > match.start()]
        if not covered:
            continue
        matches.append({"text": match.group(), "char_start": match.start(),
                        "char_end": match.end(), "token_start": covered[0],
                        "token_end": covered[-1] + 1,
                        "token_aligned": tokens[covered[0]].start() == match.start()
                        and tokens[covered[-1]].end() == match.end()})
    return matches


def uses_lexical_pd(ambiguity_type, contrast):
    """Only the explicit lexical P/D contract opts out of grounding as a verdict."""
    if ambiguity_type != "lexical" or contrast.get("source") != "automatic":
        return False
    detail = contrast.get("independent") or {}
    return (detail.get("dimensions") == ["P", "D"]
            and detail.get("groundedness_status") == "not_applicable")


def validate(requirement, ambiguity_type, interpretations, contrast):
    pd_only = uses_lexical_pd(ambiguity_type, contrast)
    feature = STRATEGIES[ambiguity_type]
    evidence = {"strategy": feature, "features": [], "anchors": []}
    plausibility = None
    distinctness = None
    groundedness = None
    if not pd_only and len(interpretations) >= 2:
        texts = [normalize(item["text"]) for item in interpretations]
        distinctness = False if all(texts) and len(set(texts)) != len(texts) else None
        reviews = [item.get("review", {}) for item in interpretations]
        trusted = all(
            review.get("source") == "human" and review.get("basis")
            for review in reviews
        )
        if trusted:
            def judgment(key):
                ratings = [review.get(key) for review in reviews]
                if any(r is False for r in ratings):
                    return False
                return True if all(r is True for r in ratings) else None

            plausibility = judgment("plausible")
            groundedness = judgment("grounded")
            features = [item.get(feature) for item in interpretations]
            evidence["features"] = features
            if (distinctness is not False and contrast.get("source") == "human"
                and contrast.get("difference") and all(features) and all(texts)):
                distinctness = all(a != b for a, b in combinations(features, 2))

        anchors = contrast.get("anchors", [])
        evidence["anchors"] = anchors
        if groundedness is True:
            anchored = all(
                type(a["start"]) is int and type(a["end"]) is int
                and 0 <= a["start"] < a["end"] <= len(requirement)
                and requirement[a["start"]:a["end"]] == a["text"]
                for a in anchors
            )
            groundedness = anchored if anchors else None

    if contrast.get("source") == "automatic":
        evidence.update(source="automatic", diagnostics=contrast.get("diagnostics", []),
                        proposals=contrast.get("proposals", []),
                        independent=contrast.get("independent", {}))
        verdicts = contrast["checks"]
        anchors = contrast["anchors"]
        evidence["anchors"] = anchors
        plausibility = verdicts["plausibility"]
        if not pd_only:
            groundedness = verdicts["groundedness"]
        if ambiguity_type in {"semantic", "pragmatic", "grammatical", "language_error"} or distinctness is not False:
            distinctness = verdicts["distinctness"]
        if groundedness is True and (not anchors or not all(
            0 <= a["start"] < a["end"] <= len(requirement)
            and requirement[a["start"]:a["end"]] == a["text"] for a in anchors
        )):
            groundedness = None

    evidence["source_coordinates"] = [
        span for item in evidence["anchors"]
        for span in source_spans(requirement, item["text"])
        if span["char_start"] == item["start"] and span["char_end"] == item["end"]
    ]
    checks = (plausibility, distinctness) if pd_only else (plausibility, distinctness, groundedness)
    status = ("rejected" if False in checks else
              "validated" if all(value is True for value in checks) else "uncertain")
    return {
        "ambiguity_type": ambiguity_type, "interpretations": interpretations,
        "plausibility": DIMENSION_STATES[plausibility], "distinctness": DIMENSION_STATES[distinctness],
        **({"dimensions": ["P", "D"], "groundedness_status": "not_applicable"}
           if pd_only else {"groundedness": DIMENSION_STATES[groundedness]}),
        "type_specific_evidence": evidence,
        "status": status,
    }

