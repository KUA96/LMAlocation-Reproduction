"""Extract auditable evidence from existing expert replies without human fixtures."""
import re

from mechanisms.mechanism_1.syntactic_evidence import READING_LABEL

FIELDS = {
    "lexical": ("Sense Candidates", r"Sense [AB]"),
    "syntactic": ("Structure Explanation", r"解析路径\s*[12]|(?:Parse|Reading) [AB12]"),
    "semantic": ("Readings", r"Reading [AB]"),
    "pragmatic": ("Possible Contexts", r"Context [AB]"),
    "grammatical": ("Pattern Readings", r"Pattern [AB]"),
    "language_error": ("Fix Candidates", r"Fix [AB]"),
}


def anchor(text, match, role):
    return {"text": text[slice(*match)], "start": match[0], "end": match[1], "role": role}


LEXICAL_SENSE = re.compile(
    r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Sense\s+([A-Z]+|\d+)"
    r"(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*(.*)$", re.I | re.M,
)


def _extract_legacy(requirement, category, parsed):
    field, labels = FIELDS[category]
    readings = re.findall(
        rf"(?m)^\s*(?:[-*]\s*)?(?:{labels})\s*[:：]\s*(.+)$",
        parsed.get(field, ""),
    )
    items = [{"text": v.strip()} for v in readings]
    ev = {"source": "automatic", "anchors": [], "proposals": [],
          "representation": "unknown", "difference": "",
          "checks": dict.fromkeys(("plausibility", "groundedness", "distinctness")),
          "diagnostics": []}
    if category == "lexical":
        items = [
            {"text": match[2].strip(), "sense_feature": match[2].strip(),
             "reading_evidence": {"label": match[1], "fields": {
                 f"Sense {match[1]}": match[2].strip()}}}
            for match in LEXICAL_SENSE.finditer(parsed.get(field, ""))
        ]
        if len(items) < 2:
            ev["diagnostics"].append("Fewer than two labeled lexical readings.")
        return items, ev

    if category == "syntactic":
        content = parsed.get(field, "")
        matches = list(READING_LABEL.finditer(content))
        items = [
            {"text": content[m.end():matches[i+1].start() if i+1 < len(matches) else len(content)].strip(),
             "reading_evidence": {"label": m[1]}}
            for i, m in enumerate(matches)
        ]
        if len(items) < 2:
            ev["diagnostics"].append("Fewer than two labeled syntactic readings.")
        return items, ev

    if category == "semantic":
        from mechanisms.mechanism_1.semantic_evidence import extract_items

        return extract_items(parsed), ev

    if category == "pragmatic":
        from mechanisms.mechanism_1.pragmatic_evidence import extract_items

        return extract_items(parsed), ev

    if category == "grammatical":
        from mechanisms.mechanism_1.grammatical_evidence import extract_items

        return extract_items(parsed), ev

    if category == "language_error":
        from mechanisms.mechanism_1.language_error_evidence import extract_items

        return extract_items(parsed), ev

    return items, ev


def extract(requirement, category, parsed, *, include_proposals=False):
    """Retain legacy returns; optionally attach extractable support claims."""
    items, evidence = _extract_legacy(requirement, category, parsed)
    if include_proposals:
        evidence["support_claims"] = []
        for item in items:
            # Only explicit quotations are eligible; the same response gives no approval.
            quotes = re.findall(r'"([^"\n]+)"|“([^”\n]+)”', item["text"])
            evidence["support_claims"].append([
                {"text": quote, "matches": [[m.start(), m.start() + len(quote)]
                                            for m in re.finditer("(?=" + re.escape(quote) + ")", requirement)]}
                for left, right in quotes if (quote := left or right)
            ])
    return items, evidence
