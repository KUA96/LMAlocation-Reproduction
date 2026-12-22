"""CBR-R1 uses frozen spaCy wordform tokens to complete a marked n't suffix."""
from dataclasses import dataclass


@dataclass(frozen=True)
class BoundaryDecision:
    component: tuple
    status: str
    reason: str
    evidence: dict
    coordinates: tuple | None = None


def word_char(c):
    return c.isalnum() or c == "_" or c in {"'", "’"}


def recover(text, roots, wordforms):
    """Return decisions on exact suffix roots only, with no reference input."""
    decisions = []
    for i, (start, end) in enumerate(roots):
        suffix = text[start:end]
        if suffix.casefold() not in {"n't", "n’t"}:
            continue
        root = (start, end)
        at_suffix = [t for t in wordforms if t.get("start") == start and t.get("end") == end]
        ending = [t for t in wordforms if t.get("end") == start]
        evidence = dict(suffix=suffix, suffix_span=list(root), suffix_tokens=list(at_suffix), left_tokens=list(ending))
        if start == 0 or not text[start - 1].isalpha() or (end < len(text) and word_char(text[end])):
            decisions.append(BoundaryDecision(root, "rejected", "suffix is not inside a complete bounded wordform", evidence))
            continue
        if len(at_suffix) != 1 or len(ending) != 1:
            decisions.append(BoundaryDecision(root, "unconfirmed", "need one exact suffix token and one contiguous prefix token", evidence))
            continue
        tail, prefix = at_suffix[0], ending[0]
        left = prefix.get("start")
        if (type(left) is not int or not 0 <= left < start or prefix.get("text") != text[left:start]
                or tail.get("text") != suffix or any(not c.isalpha() for c in text[left:start])
                or (left and word_char(text[left - 1]))):
            decisions.append(BoundaryDecision(root, "rejected", "token text or whole-word boundaries do not align", evidence))
            continue
        if (prefix.get("pos") != "AUX" or not prefix.get("lemma")
                or tail.get("pos") not in {"PART", "ADV"} or str(tail.get("lemma", "")).casefold() != "not"):
            decisions.append(BoundaryDecision(root, "unconfirmed", "no auxiliary plus negation POS/lemma evidence", evidence))
            continue
        full = (left, end)
        evidence.update(complete_span=list(full), complete_text=text[left:end])
        if any(k != i and a < end and left < b for k, (a,b) in enumerate(roots)):
            decisions.append(BoundaryDecision(root, "rejected", "expansion would overlap another original component", evidence))
            continue
        candidate = roots[:i] + (full,) + roots[i+1:]
        decisions.append(BoundaryDecision(root, "confirmed", "contiguous auxiliary and negation form one bounded word", evidence, candidate))
    return tuple(decisions)

