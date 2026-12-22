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
    """Legacy capability probe only. New validation never branches on G."""
    return (ambiguity_type == "lexical" and contrast.get("source") == "automatic"
            and contrast.get("independent", {}).get("dimensions") == ["P","D"])


def validate(requirement, ambiguity_type, interpretations, contrast):
    from .pd import valid_pair
    feature = STRATEGIES[ambiguity_type]
    anchors = contrast.get("anchors", [])
    coordinates = [span for item in anchors if item.get("text")
                   for span in source_spans(requirement, item["text"])
                   if span["char_start"] == item.get("start") and span["char_end"] == item.get("end")]
    evidence = dict(strategy=feature, features=[], anchors=anchors, source_coordinates=coordinates)
    p = d = None
    effective = []
    status = "uncertain"
    if contrast.get("source") == "automatic":
        detail = contrast.get("independent", {})
        evidence.update(source="automatic", diagnostics=contrast.get("diagnostics", []),
                        proposals=contrast.get("proposals", []), independent=detail)
        checks = contrast.get("checks", {})
        p, d = checks.get("plausibility"), checks.get("distinctness")
        rows = detail.get("readings", detail.get("interpretations", []))
        states = {x.get("reading_id", f"E{i}"): x["plausibility"] for i,x in enumerate(rows,1)}
        pairs = next((detail[k] for k in ("pairs","pairwise_eligibility","pairwise_distinctness")
                      if k in detail), [])
        rejected = 0
        for pair in pairs:
            ids = [f"E{x}" if type(x) is int else x for x in
                   pair.get("reading_pair", pair.get("interpretation_pair", []))]
            if len(set(ids)) != 2 or len(ids)!=2 or not all(i in states for i in ids):
                continue
            values = (states[ids[0]],states[ids[1]],pair["distinctness"])
            if valid_pair(*values):
                effective.append(ids)
            rejected += "contradicted" in values
        if effective:
            status = "validated"
        elif pairs and rejected == len(pairs):
            status = "rejected"
        elif not pairs and p is False:
            status = "rejected"
    elif len(interpretations) >= 2:
        reviews = [x.get("review", {}) for x in interpretations]
        features = [x.get(feature) for x in interpretations]
        evidence["features"] = features
        ratings = [x.get("plausible") if x.get("source")=="human" and x.get("basis")
                   else None for x in reviews]
        if not anchors or len(coordinates)!=len(anchors):
            ratings = [None if x is True else x for x in ratings]
        evidence["candidate_plausibility"] = [DIMENSION_STATES[x] for x in ratings]
        evidence["pair_distinctness"] = []
        p = False if False in ratings else True if all(ratings) else None
        judgments = []
        for i,j in combinations(range(len(ratings)),2):
            value = None
            if contrast.get("source")=="human" and contrast.get("difference") and features[i] and features[j]:
                value = features[i] != features[j]
            evidence["pair_distinctness"].append(dict(reading_pair=[f"E{i+1}",f"E{j+1}"],
                                                      distinctness=DIMENSION_STATES[value]))
            judgments.append(value)
            if ratings[i] is ratings[j] is value is True:
                effective.append([f"E{i+1}", f"E{j+1}"])
        d = False if False in judgments else True if all(judgments) else None
        status = "validated" if effective else "rejected" if False in (p,d) else "uncertain"
    return dict(ambiguity_type=ambiguity_type, interpretations=interpretations,
                plausibility=DIMENSION_STATES[p], distinctness=DIMENSION_STATES[d],
                dimensions=["P","D"], effective_pairs=effective, type_specific_evidence=evidence, status=status)
