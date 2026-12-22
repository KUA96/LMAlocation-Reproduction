"""Semantic subset rule for an independently mapped ordinary preposition."""
from mechanisms.mechanism_2_v3_2.semantic_inspector import inspect as inspect_structure

from .rules import Scope


def _partitive(obj, tokens, quantifiers):
    if (obj["start"], obj["end"]) not in quantifiers:
        return False
    return any(
        link["head"] == obj["index"] and link["dependency"] == "prep"
        and link["text"].casefold() == "of"
        and any(t["head"] == link["index"] and t["dependency"] == "pobj"
                and t["pos"] in {"NOUN", "PROPN", "PRON"} for t in tokens)
        for link in tokens
    )


class OrdinaryPrepositionSubset:
    """Make one-component deletion proposals without scoring sufficiency."""

    def units(self, source):
        tokens = source.structural_relations
        result = inspect_structure(source.requirement, tokens)
        protected = tuple(
            (u["char_start"], u["char_end"])
            for u in result["units"]
            if u["semantic_type"].startswith("multiword")
        )
        quantifiers = {
            (u["char_start"], u["char_end"])
            for u in result["units"]
            if u["semantic_type"] in {"universal", "existential", "quantity"}
            and u["confidence"] == "literal_cue"
        }
        return tokens, protected, quantifiers

    def subsets(self, source, units):
        tokens, protected, quantifiers = units
        if len(source.roots) < 2:
            return Scope((), True)
        by_span = {(t["start"], t["end"]): t for t in tokens}
        by_index = {t["index"]: t for t in tokens}
        proposals = []
        for i, (start, end) in enumerate(source.roots):
            token = by_span.get((start, end))
            if not token or token["pos"] != "ADP" or token["dependency"] != "prep":
                continue
            if any(start < b and a < end for a, b in protected):
                continue
            head = by_index.get(token["head"])
            children = [t for t in tokens if t["head"] == token["index"] and t is not token]
            if (not head or head is token or head["pos"] not in {"NOUN", "PROPN", "VERB", "AUX", "ADJ"}
                    or any(t["dependency"] in {"fixed", "mwe", "compound:prt", "prt"} for t in children)):
                continue
            objects = [t for t in children if t["dependency"] == "pobj"]
            if len(objects) != 1 or source.requirement[start:end] != token["text"]:
                continue
            obj, = objects
            if obj["pos"] not in {"NOUN", "PROPN", "PRON"} and not _partitive(obj, tokens, quantifiers):
                continue
            basis = (f"Exact standalone ADP/prep {token['text']!r} [{start},{end}); "
                     f"head {head['text']!r}, pobj {obj['text']!r}; no detected multiword cue overlap")
            proposals.append((source.roots[:i] + source.roots[i+1:], basis))
        # Scope exposes concrete options; it cannot express composable deletions.
        # When multiple removals could combine, do not certify this scope complete.
        return Scope(tuple(proposals), bool(tokens) and len(proposals) <= 1)

    def expansions(self, source, units):
        return Scope((), False)

    def check(self, candidate, inspector_evidence, final_interpretations):
        return "pass", "Subset-generation rule only; no independent publication constraint"


def register_semantic_preposition_subset(registry):
    """Opt in to the scoped semantic rule without changing default routing."""
    registry.register("semantic", OrdinaryPrepositionSubset())

