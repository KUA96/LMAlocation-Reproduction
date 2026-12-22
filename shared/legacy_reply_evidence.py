"""Parse archived reply headers without absorbing unrelated metadata."""
import re

from .interpretation_validation import source_spans

HEADER = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?([\w][\w /()\-]{0,65})"
                    r"(?:\*\*)?\s*[:：](?:\*\*)?\s*(.*)$")
GROUPS = {
    "Sense Candidates", "Readings", "Possible Contexts", "Structure Explanation",
    "Pattern Readings", "Fix Candidates", "Interpretation Difference",
    "Impact on Requirement", "Impact on Requirement/Acceptance",
}
# Group continuations may themselves contain colons (e.g. “即：”).
TOP_LEVEL = GROUPS | {
    "Ambiguity Type", "Minimal Trigger Span", "Ambiguous Token Category",
    "Structural Conflict Node", "Scope Trigger Category", "Contextual Uncertainty Type",
    "Missing Context Information", "Reference Term", "Syntax Ambiguity Category",
    "Error Category", "Observed Issue", "Reason Analysis", "Trigger Components",
    "Trigger Spans", "Trigger Alternatives",
}
SUBFIELD = re.compile(
    r"^(?:Sense|Reading|Context|Pattern|Fix|Logic Sketch|Grouping(?:/Mapping)?|Mapping|"
    r"Impact|Interpretation|Referent|Antecedent|Contextual Support|Difference From Other Reading)\s+[AB](?:\s+Effect)?$", re.I
)
PATH_LABEL = re.compile(r"^\s*(?:[-*]\s*)?(?:解析路径|Parse(?: Path)?)\s*([12AB])\s*[:：]\s*(.+)$", re.I)


# Unchanged Agent header patterns shared by the v4 coordinate parser.
READING_LABEL = re.compile(
    r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?(?:解析路径|(?:Parse(?: Path)?|Reading)\s+)"
    r"[ \t]*([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M,
)
LABEL = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Reading\s+([A-Z]+|\d+)(?:\*\*)?\s*[:：](?:\*\*)?[ \t]*", re.I | re.M)
SIDE = re.compile(r"^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?(Logic Sketch|Logical Form|Logic Formula|Formula|FOL)"
                  r"[ \t]+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*(.*)$", re.I)
PRAGMATIC_LABEL = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?(?:Context|Reading)\s+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M)
PRAGMATIC_SIDE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?(Referent|Antecedent|Contextual Support|Source Quote|Assumption|Difference From Other Reading)\s+([A-Z]+|\d+)(?:\*\*)?\s*[:：](?:\*\*)?\s*(.+)$", re.I)
PATTERN = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Pattern\s+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M)
GRAMMATICAL_SIDE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?(Grouping(?:/Mapping)?|Mapping|Agent|Completion|Subtype|Source Quote)\s+([A-Z]+|\d+)(?:\*\*)?\s*[:：](?:\*\*)?\s*(.+)$", re.I)
FIX = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Fix\s+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M)

def parse_reply(raw, requirement, *, include_proposals=False):
    fields = {}
    current = None
    occurrences = []
    for line in raw.splitlines():
        match = HEADER.match(line)
        if match:
            name, text = match.groups()
            name = name.strip()
            lexical_label = (current == "Sense Candidates"
                             and re.fullmatch(r"Sense (?:[A-Z]+|\d+)", name, re.I))
            syntax_label = current == "Structure Explanation" and READING_LABEL.match(line)
            semantic_label = current == "Readings" and (LABEL.match(line) or SIDE.match(line))
            pragmatic_label = current == "Possible Contexts" and (
                PRAGMATIC_LABEL.match(line) or PRAGMATIC_SIDE.match(line))
            grammatical_label = current == "Pattern Readings" and (PATTERN.match(line) or GRAMMATICAL_SIDE.match(line))
            error_label = current == "Fix Candidates" and FIX.match(line)
            if not (lexical_label or syntax_label or semantic_label or pragmatic_label or grammatical_label
                    or error_label or current in GROUPS
                    and (SUBFIELD.fullmatch(name) or PATH_LABEL.match(line))):
                # Preserve legacy top-level side fields outside candidate groups.
                if current in GROUPS and name not in TOP_LEVEL:
                    fields[current] = (fields[current] + "\n" + line).strip()
                    continue
                if name == "Minimal Trigger Span":
                    occurrences.append(text.strip())
                    fields[name] = text.strip()
                    current = None
                else:
                    current = name
                    fields[current] = text.strip()
                continue
        if current is not None:
            fields[current] = (fields[current] + "\n" + line).strip()
    trigger = fields.get("Minimal Trigger Span", "").strip().strip('"“”\x60').strip()
    fields["_trigger_coordinates"] = source_spans(requirement, trigger) if trigger else []
    fields["_trigger_occurrences"] = occurrences
    if include_proposals:
        fields["_component_proposals"] = component_proposals(fields, requirement)
    return fields


def component_proposals(fields, requirement):
    """Treat explicit JSON components as proposals; never split legacy slash text."""
    import json

    explicit = fields.get("Trigger Components")
    if explicit is not None:
        items = json.loads(explicit)
        if not isinstance(items, list) or not items:
            raise ValueError("Trigger Components must be a nonempty JSON array")
        representation = "joint" if len(items) > 1 else "single"
    else:
        items = [{"text": x.strip().strip('"“”\x60').strip()} for x in fields["_trigger_occurrences"]]
        representation = "alternatives" if len(items) > 1 else "single"
    proposals = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError("Candidate text is required")
        quote = item["text"]
        if not quote.strip() or quote.casefold() in ("none","n/a"):
            continue
        hits = [[m.start(), m.start() + len(quote)] for m in re.finditer("(?=" + re.escape(quote) + ")", requirement)]
        n = item.get("occurrence")
        if n is not None and (type(n) is not int or n <= 0):
            raise ValueError("Occurrence must be a positive integer")
        span = hits[n-1] if n is not None and n <= len(hits) else hits[0] if n is None and len(hits) == 1 else None
        proposals.append({"text": quote, "span": span, "matches": hits})
    return {"representation": representation, "items": proposals}


def attach_reading_evidence(category, parsed, items):
    """Record only explicitly labeled per-reading evidence and derived features."""
    for i, item in enumerate(items):
        letter = "AB"[i] if i < 2 else str(i + 1)
        evidence = {"label": letter, "fields": {}}
        item["reading_evidence"] = evidence
        for field, text in parsed.items():
            if not isinstance(text, str):
                continue
            for line in text.splitlines():
                m = HEADER.match(line)
                if not m:
                    continue
                name, value = m.groups()
                name = name.strip()
                label = re.search(r"\b([AB])(?: Effect)?$", name)
                if SUBFIELD.fullmatch(name) and label and label[1] == letter:
                    evidence["fields"][name] = value
        evidence["structural_reading"] = item["text"] if category in {"syntactic", "grammatical"} else ""
        if category == "lexical":
            evidence["sense_description"] = item["text"].split("(e.g.")[0].strip()
        if category == "semantic":
            formula = evidence["fields"].get(f"Logic Sketch {letter}", "")
            evidence["formula"] = formula
            evidence["quantifiers"] = re.findall(r"[∀∃]\s*[a-z]", formula)
            evidence["negations"] = re.findall(r"¬|\bnot\b", formula, re.I)
        elif category == "pragmatic":
            evidence["reference_term"] = parsed.get("Reference Term", "")
        elif category == "language_error":
            evidence["quoted_repairs"] = re.findall(r'["“]([^"”]+)["”]', item["text"])

