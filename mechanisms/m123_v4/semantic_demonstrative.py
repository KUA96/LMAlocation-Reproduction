"""S-R2 demonstrative candidate proposals and the scoped S-R1/S-R2 route."""
from mechanisms.mechanism_2_v3_2.semantic_inspector import inspect

from .rules import Scope, inside
from .semantic_preposition import OrdinaryPrepositionSubset

DEMONSTRATIVES = {"this", "that", "these", "those"}
OPERATORS = {"universal", "existential", "free_choice", "negative_quantifier",
             "quantity", "multiword_quantity", "frequency"}
NOMINAL = {"NOUN", "PROPN"}
# Follow only local argument/modifier edges; do not ascend across clause edges.
LOCAL = {"det", "nummod", "quantmod", "amod", "advmod", "npadvmod", "nsubj", "nsubjpass",
         "dobj", "obj", "iobj", "attr", "pobj", "prep", "agent", "compound"}


def token_span(t):
    return t["start"], t["end"]


def predicate(token, by_index):
    seen = set()
    while token and token["index"] not in seen:
        if token["pos"] in {"VERB", "AUX"}:
            return token["index"]
        if token["dependency"] not in LOCAL:
            return None
        seen.add(token["index"])
        token = by_index.get(token["head"])
    return None


def analyze(source):
    tokens = source.structural_relations
    by_index = {t["index"]: t for t in tokens}
    cues = inspect(source.requirement, tokens)["units"]
    active = []
    for cue in cues:
        span = (cue["char_start"], cue["char_end"])
        if cue["confidence"] != "literal_cue" or cue["semantic_type"] not in OPERATORS or not inside((span,), source.roots):
            continue
        heads = [t for t in tokens if span[0] <= t["start"] < t["end"] <= span[1]]
        for t in heads:
            head = by_index.get(t["head"])
            if not head:
                continue
            if cue["semantic_type"] == "frequency":
                if t["pos"] == "ADV" and t["dependency"] in {"advmod", "npadvmod"} and head["pos"] in {"VERB", "AUX"}:
                    active.append((cue["text"], predicate(head, by_index), None))
            elif (head["pos"] in NOMINAL and t["dependency"] in {"det", "nummod", "quantmod", "amod"}
                  and t["pos"] in {"DET", "NUM", "ADJ"}):
                active.append((cue["text"], predicate(head, by_index), head["index"]))
    observations = []
    for t in tokens:
        if t["text"].casefold() not in DEMONSTRATIVES:
            continue
        head = by_index.get(t["head"])
        span = token_span(t)
        if t["pos"] != "DET" or t["dependency"] != "det" or not head or head["pos"] not in NOMINAL:
            observations.append(dict(text=t["text"], span=span, status="not_demonstrative_determiner",
                                     pos=t["pos"], dependency=t["dependency"]))
            continue
        event = predicate(head, by_index)
        # Adjacent co-determiners and quantities on the same head are treated
        # as an indivisible local expression, including these two/these few.
        next_tokens = [u for u in tokens if u["head"] == head["index"] and span[1] <= u["start"] < head["start"]
                       and (u["pos"] in {"DET", "NUM"} or u["dependency"] in {"nummod", "quantmod"}
                            or u["text"].casefold() in {"few", "many", "several"})]
        protected = any(u["semantic_type"].startswith("multiword")
                        and span[0] < u["char_end"] and u["char_start"] < span[1] for u in cues)
        protected = protected or bool(next_tokens)
        related = sorted({label for label, pred, nominal in active
                          if event is not None and pred == event and nominal != head["index"]})
        observations.append(dict(text=t["text"], span=span, status="protected_multiword" if protected else "determiner",
                                 pos=t["pos"], dependency=t["dependency"], nominal=head["text"],
                                 predicate=by_index[event]["text"] if event is not None else None, related=related))
    return observations


class SemanticDemonstrativeRules:
    def __init__(self):
        self.preposition = OrdinaryPrepositionSubset()

    def units(self, source):
        return self.preposition.units(source), analyze(source)

    def subsets(self, source, units):
        prior = self.preposition.subsets(source, units[0])
        found = []
        if len(source.roots) > 1:
            for row in units[1]:
                if row["status"] == "determiner" and row["span"] in source.roots:
                    remaining = tuple(s for s in source.roots if s != row["span"])
                    found.append((remaining, f"S-R2 remove independent DET/det {row['text']!r} of {row['nominal']!r}"))
        options = prior.options + tuple(found)
        return Scope(options, prior.complete and len({coords for coords, _ in options}) <= 1)

    def expansions(self, source, units):
        found = []
        for row in units[1]:
            a, b = row["span"]
            if row["status"] != "determiner" or not row["related"]:
                continue
            if any(x < b and a < y for x, y in source.roots):
                continue
            expanded = tuple(sorted((*source.roots, (a, b))))
            found.append((expanded, f"S-R2 {row['text']!r} of {row['nominal']!r} shares predicate "
                                    f"{row['predicate']!r} with operator(s) {row['related']}"))
        # Mixed shrink/expand candidates cannot be expressed by the frozen
        # root-subset/strict-superset interface. Keep completeness conservative.
        subsets = self.subsets(source, units)
        complete = bool(source.structural_relations) and len(found) <= 1 and not (found and subsets.options)
        return Scope(tuple(found), complete)

    def check(self, candidate, inspector_evidence, final_interpretations):
        return "pass", "S-R1/S-R2 propose candidates without a publication veto"


def register_semantic_rules(registry):
    registry.register("semantic", SemanticDemonstrativeRules())

