"""Local joint-2 checks over frozen, source-aligned constituency evidence."""
from .candidate_categories import PHRASES, Grammatical, phrase_records
from .contracts import spans
from .rules import Scope


class FrozenStructuralRules:
    requires_frozen_candidates = True

    def units(self, source):
        return ()

    def subsets(self, source, units):
        return Scope((), True)

    def expansions(self, source, units):
        return Scope((), True)

    def check(self, candidate, inspector_evidence, final_interpretations):
        context = inspector_evidence.get("joint_structure_context")
        if not context:
            return "unknown", "Missing frozen source context"
        text, root = context["text"], context["root"]
        archived = inspector_evidence.get("archived_constituency")
        if not archived or archived.get("text") != text:
            return "unknown", "Missing or mismatched archived constituency"
        try:
            phrases = phrase_records(text, archived["sentences"])
            coords = spans(candidate["source_spans"], text)
        except (KeyError, TypeError, ValueError):
            return "unknown", "Unverifiable archive or coordinates"
        if not phrases or not coords or candidate.get("quotes") != [text[a:b] for a, b in coords]:
            return "unknown", "Constituency or quotations cannot be aligned"
        leaves = [p for p in phrases if not p["children"]]
        starts = {p["span"][0] for p in leaves}
        ends = {p["span"][1] for p in leaves}
        if any(a not in starts or b not in ends for a, b in coords):
            if any(x < k < y for a, b in coords for k in (a, b)
                   for x, y in (p["span"] for p in leaves)):
                return "reject", "Candidate boundary splits an aligned tree leaf"
            return "unknown", "Unconfirmed token boundary in archived tree"
        if candidate["kind"] == "root":
            if coords != root:
                return "reject", "Root coordinates differ from frozen Agent input"
            return "pass", "Unchanged Agent root with verified token boundaries"
        if candidate["kind"] != "subset":
            return "unknown", "No ST-R1/SY-R1 check for this candidate type"
        if len(coords) != len(root):
            return "reject", "Structural shrink must preserve the other independent components"
        changes = [(old, new) for old, new in zip(root, coords) if old != new]
        if len(changes) != 1 or not all(old[0] <= new[0] < new[1] <= old[1] for old, new in changes):
            return "reject", "Expected exactly one strictly contained replacement"
        old, new = changes[0]
        return self.check_replacement(old, new, phrases)


class STR1Rules(FrozenStructuralRules):
    def check_replacement(self, old, new, phrases):
        if any(p["span"] == new and p["label"] in PHRASES and p["children"] for p in phrases):
            if any(p["label"] in {"CC", "CONJP"} and
                   (p["span"][0] == new[0] or p["span"][1] == new[1]) for p in phrases):
                return "reject", "Candidate leaves a coordinator at an exposed boundary"
            return "pass", "Exact complete allowed constituent in the aligned tree"
        if any(p["label"] in {"CC", "CONJP"} and p["span"][1] == new[1] for p in phrases):
            return "reject", "Candidate ends at a coordinator without its following unit"
        return "unknown", "No complete allowed constituent at these coordinates"


class SYR1Rules(FrozenStructuralRules):
    def check_replacement(self, old, new, phrases):
        # Reuse the MD/VP tree observation, without invoking candidate generation.
        from .candidate_generation import Evidence
        matches = {(aux, core) for aux, core, _ in Grammatical().chains(Evidence(phrases=phrases))
                   if aux[0] == old[0] and core[0] < old[1] <= core[1]}
        if len(matches) != 1:
            if any(p["label"].startswith("VB") and not p["children"] and p["span"][0] == old[0]
                   for p in phrases):
                return "reject", "Removed outer leaf is verbal rather than an MD"
            return "unknown", "No unique archived outer MD and inner VP for the root"
        _, core = next(iter(matches))
        if new[0] != core[0] or new[1] != old[1]:
            return "reject", "Candidate changes a core boundary beyond removal of the outer MD"
        if new[1] != core[1]:
            return "unknown", "Verb-aligned prefix of a larger VP; required status of the suffix is unresolved"
        return "pass", "Outer MD removed and the complete inner VP retained"
