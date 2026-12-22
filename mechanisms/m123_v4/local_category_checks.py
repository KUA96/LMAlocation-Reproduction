"""Conservative joint-2 checks backed by archived local observations."""
from .candidate_categories import Evidence, LanguageError
from .contracts import spans
from .rules import Scope


class ArchivedCategoryRules:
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
            return "unknown", "Missing bound source context"
        text, root = context["text"], context["root"]
        try:
            coords = spans(candidate["source_spans"], text)
        except (TypeError, ValueError, KeyError):
            return "reject", "Invalid original-text coordinates"
        if not coords or candidate.get("quotes") != [text[a:b] for a, b in coords]:
            return "reject", "Candidate does not recut to the archived quotation"
        if candidate["kind"] == "root" and coords != root:
            return "reject", "Root differs from the frozen Agent coordinates"
        return self.check_archive(text, coords, inspector_evidence, context)


class LexicalRules(ArchivedCategoryRules):
    def check_archive(self, text, coords, evidence, context):
        rows = evidence.get("archived_local_observations", [])
        anchored = set()
        for row in rows:
            if row.get("evidence_type") != "contextual_evidence":
                continue
            fact = row.get("evidence_content") or {}
            if not isinstance(fact, dict) or not (fact.get("pos") and fact.get("head")):
                continue
            for item in fact.get("coordinates", []):
                a, b = item.get("char_start"), item.get("char_end")
                if (a, b) in coords and text[a:b] == item.get("text") == fact.get("word"):
                    anchored.add(row.get("candidate_id"))
        if any(row.get("evidence_type") == "applicable_senses" and row.get("evidence_content")
               and row.get("candidate_id") in anchored and row.get("candidate_id") is not None
               for row in rows):
            return "pass", "Source-aligned lexical token with archived contextual sense evidence"
        return "unknown", "No source-bound applicable lexical sense in the archived context"


class PragmaticRules(ArchivedCategoryRules):
    def check_archive(self, text, coords, evidence, context):
        independent = evidence.get("archived_reference_evidence", {})
        selection = independent.get("reference_selection", {})
        term = selection.get("declared", {}).get("Reference Term")
        matches = [m for m in independent.get("pronouns", [])
                   if m.get("token_start") == selection.get("token_index") and term]
        if len(matches) != 1:
            return "unknown", "No unique archived reference selection"
        m = matches[0]
        a, b = m.get("char_start"), m.get("char_end")
        if ((a, b) not in coords or text[a:b].casefold() != term.casefold()
                or text[a:b] != m.get("text")):
            return "unknown", "Candidate is not bound to the declared reference mention"
        if m.get("morphology", {}).get("PronType") == "Rel":
            return "reject", "Archived mention is a relative pronoun, excluded by the reference rule"
        antecedents = [v.get("text", "") for v in m.get("nominal_candidates", [])]
        if m.get("dependency") and any(v and v.casefold() in context["reason_analysis"].casefold()
                                       for v in antecedents):
            return "pass", "Archived reference mention and nominal antecedent align with Agent reason"
        return "unknown", "No archived antecedent relation tied to the Agent reason"


class LanguageErrorRules(ArchivedCategoryRules):
    def check_archive(self, text, coords, evidence, context):
        data = evidence.get("archived_error_evidence", {})
        token_rows = context["tokens"]
        if not data or not token_rows:
            return "unknown", "Missing archived error anchors or dependency evidence"
        anchors = {q for _, q, _ in LanguageError().findings(
            text, Evidence(tokens=token_rows, independent={"error_evidence": data}))}
        matching = anchors.intersection(coords)
        if len(anchors) == len(matching) == len(coords) == 1:
            return "pass", "Unique exact agreement or dependency-backed collocation anchor"
        return "unknown", "No unique exact structural error anchor; tool flags alone are insufficient"
