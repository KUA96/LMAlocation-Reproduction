"""Opt-in semantic scope rules backed by a reviewed, version-bound scope relation."""

from dataclasses import dataclass, replace
import json

from .contracts import spans
from .contraction_boundary import recover
from .protocol import content_version
from .rules import Scope
from .semantic_demonstrative import NOMINAL, SemanticDemonstrativeRules, predicate, token_span

INDEFINITE = {"a", "an", "some", "a few"}
QUANTIFIERS = INDEFINITE | {"all", "each", "every", "most", "several", "many", "few", "any", "no"}
FREQUENCY = {"usually", "always", "often", "frequently", "sometimes", "generally", "rarely", "never"}
EXPANSION_BASIS = "SEM-INDEFINITE-SCOPE: reviewed local operator pair"


def reading_binding(readings):
    return tuple(content_version(r) for r in readings)


@dataclass(frozen=True)
class ReviewedScope:
    """Trusted human/semantic review, not a prediction from token co-occurrence."""
    requirement: str
    quantifier: tuple
    operator: tuple
    operator_role: str
    readings: tuple
    basis: str


def aligned_tokens(tokens, interval):
    return [t for t in tokens if interval[0] <= t["start"] < t["end"] <= interval[1]]


def quantifier_anchor(text, interval, tokens, by_index, indefinite=False):
    surface = text[slice(*interval)].casefold()
    local = aligned_tokens(tokens, interval)
    if surface not in (INDEFINITE if indefinite else QUANTIFIERS) and (
            indefinite or len(local) != 1 or local[0]["pos"] != "NUM"):
        return None
    if not local or local[0]["start"]!=interval[0] or local[-1]["end"]!=interval[1]:
        return None
    for t in local:
        head = by_index.get(t["head"])
        if head and head["pos"] in NOMINAL and t["pos"] in {"DET","NUM","ADJ"} and t["dependency"] in {
                "det","nummod","quantmod","amod","predet"}:
            return t, predicate(head, by_index)
    return None


def operator_anchor(text, interval, role, tokens, by_index):
    if role == "quantifier":
        return quantifier_anchor(text, interval, tokens, by_index)
    surface = text[slice(*interval)].casefold()
    for t in aligned_tokens(tokens, interval):
        head = by_index.get(t["head"])
        if not head or head["pos"] not in {"VERB","AUX"}:
            continue
        if role == "negation" and t["dependency"] == "neg" and t["text"].casefold() in {"not","n't","n’t","never"}:
            if token_span(t) == interval or (
                surface.endswith(("n't","n’t")) and t["end"]==interval[1]
                and any(a["start"]==interval[0] and a["end"]==t["start"] and a["pos"]=="AUX"
                        and a["head"]==t["head"] for a in tokens)
            ):
                return t,head["index"]
        if (token_span(t)==interval and t["pos"]=="ADV" and t["dependency"]=="advmod"
            and (role=="frequency" and surface in FREQUENCY or role=="focus" and surface=="only")):
            return t,head["index"]
    return None


def cbr_binding(candidates, intake, requirement, root_spans, pair, suffix):
    """Bind an admitted planned candidate to an archived CBR-R1 origin."""
    expected = tuple(sorted((pair.quantifier, pair.operator)))
    for candidate in candidates:
        if candidate["kind"] != "expansion" or tuple(map(tuple, candidate["source_spans"])) != expected:
            continue
        for record in (intake or {}).get("candidates", ()):
            if record["status"] != "admitted" or record.get("joint_candidate_id") != candidate["id"]:
                continue
            archived = record["archive_candidate"]
            if tuple(map(tuple, archived["source_spans"])) != expected:
                continue
            for origin in archived["origins"]:
                if (origin["stage"], origin["rule"], origin.get("side")) != ("C2", "CBR-R1", "boundary"):
                    continue
                basis = origin["basis"]
                if tuple(basis.get("suffix_span", ())) != suffix or tuple(basis.get("complete_span", ())) != pair.operator:
                    continue
                words = basis.get("left_tokens", []) + basis.get("suffix_tokens", [])
                matches = [item for item in recover(requirement, root_spans, words)
                           if item.component == suffix and item.coordinates == expected]
                if len(matches) == 1 and matches[0].evidence == basis:
                    return candidate, dict(archive=(intake or {}).get("archive"),
                                           archive_candidate_id=archived["id"], origin=origin)
    return None, None


@dataclass(frozen=True)
class SemanticScopeExperiments:
    reviews: tuple
    rule_one: bool
    rule_two: bool
    direct_pass: bool = False
    original_readings: tuple = ()
    original_a: bool = False
    conjunctions: tuple = ()
    root_veto: bool = False
    base = SemanticDemonstrativeRules()

    def with_semantic_input(self, job, source):
        text = source.requirement
        roots = source.roots
        readings = reading_binding(job["initial_interpretations"])
        try:
            declared = json.loads(job.get("raw_trigger_span", ""))
        except (TypeError, ValueError):
            declared = None
        valid_single = (len(roots)==1 and declared==[text[slice(*roots[0])]]
                        and text[slice(*roots[0])].casefold() in ({"a"} if self.direct_pass else INDEFINITE)
                        and job.get("agent_span_recovery",{}).get("status")!="recovered_mapping_valid")
        tokens = source.structural_relations
        by_index = {t["index"]:t for t in tokens}
        if source.ambiguity_type!="semantic" or len(by_index)!=len(tokens) or any(
            text[t["start"]:t["end"]]!=t["text"] for t in tokens):
            return replace(self,original_readings=readings,original_a=False,conjunctions=(),root_veto=False)
        confirmed = []
        for rule in self.reviews:
            if rule.requirement!=text or not rule.basis.strip() or len(rule.readings)<2:
                continue
            try:
                spans(sorted((rule.quantifier,rule.operator)),text)
            except ValueError:
                continue
            quantifier = quantifier_anchor(text,rule.quantifier,tokens,by_index)
            operator = operator_anchor(text,rule.operator,rule.operator_role,tokens,by_index)
            if quantifier and operator and quantifier[1] is not None and quantifier[1]==operator[1] and quantifier[0]!=operator[0]:
                confirmed.append((rule,token_span(operator[0])))
        return replace(self,original_readings=readings,original_a=valid_single,
                       conjunctions=tuple(confirmed),root_veto=False)

    def with_semantic_plan(self,candidates):
        return replace(self,root_veto=any(
            c["kind"]=="expansion" and EXPANSION_BASIS in c["basis"] for c in candidates))

    def units(self,source):
        return self.base.units(source)

    def subsets(self,source,units):
        return self.base.subsets(source,units)

    def expansions(self,source,units):
        prior=self.base.expansions(source,units)
        extra=tuple((tuple(sorted((*source.roots,rule.operator))),EXPANSION_BASIS)
            for rule,_ in self.conjunctions if self.rule_two and self.original_a
            and rule.readings==self.original_readings and source.roots==(rule.quantifier,))
        return Scope(prior.options+extra,prior.complete)

    def rule_one_assessment(self, candidate, final_binding):
        if not self.rule_one:
            return "not_applicable"
        coords = tuple(map(tuple,candidate["source_spans"]))
        for rule, token in self.conjunctions:
            if rule.operator_role != "negation" or rule.readings != final_binding:
                continue
            if coords in ((rule.quantifier,), (rule.operator,), (token,)):
                return "reject"
            if set(coords) in ({rule.quantifier, rule.operator}, {rule.quantifier, token}):
                return "pass"
        return "unknown"

    def semantic_direct_reviews(self, candidates, requirement, frozen_intake=None):
        if not self.direct_pass:
            return None
        root = candidates[0]
        root_spans = tuple(map(tuple, root["source_spans"]))
        version = self.original_readings
        eligible = {}
        cbr_sources = {}
        unbound_boundary = False
        if self.rule_one_assessment(root, version) == "pass":
            for pair, token in self.conjunctions:
                if (pair.operator_role == "negation" and pair.readings == version
                        and set(root_spans) in ({pair.quantifier, pair.operator}, {pair.quantifier, token})):
                    candidate = root
                    if token != pair.operator and token in root_spans:
                        candidate, provenance = cbr_binding(candidates, frozen_intake, requirement,
                                                            root_spans, pair, token)
                        if candidate is None:
                            unbound_boundary = True
                            continue
                        cbr_sources[candidate["id"]] = provenance
                    eligible.setdefault(candidate["id"], []).append(("SEM-NEGATION-SCOPE", pair, token))
        if self.rule_two and self.root_veto:
            for candidate in candidates:
                if candidate["kind"] != "expansion" or EXPANSION_BASIS not in candidate["basis"]:
                    continue
                coords = set(map(tuple, candidate["source_spans"]))
                for pair, token in self.conjunctions:
                    if (pair.readings == version and root_spans == (pair.quantifier,)
                            and coords == {pair.quantifier, pair.operator}):
                        eligible.setdefault(candidate["id"], []).append(("SEM-INDEFINITE-SCOPE", pair, token))
        if not eligible and not unbound_boundary:
            return None
        # An archived CBR alternate of the same reviewed pair is not a second
        # direct-pass judgment. Other expansion geometries remain competitors.
        boundary_alternates = {
            tuple(sorted((pair.quantifier, pair.operator)))
            for rule_id, pair, _ in eligible.get(root["id"], ())
            if rule_id == "SEM-NEGATION-SCOPE"
        }
        active_expansion = any(
            c["kind"] == "expansion"
            and (c["id"] in eligible or tuple(map(tuple, c["source_spans"])) not in boundary_alternates)
            for c in candidates
        )
        checks, records = {}, []
        for candidate in candidates:
            cid = candidate["id"]
            qualified = eligible.get(cid)
            rejected = self.rule_one_assessment(candidate, version) == "reject" or (
                active_expansion and candidate["kind"] == "root")
            in_scope = candidate["kind"] != "expansion" or active_expansion
            status = "pass" if qualified else "reject" if rejected else "unknown" if in_scope else "not_evaluated"
            checks[cid] = dict(llm_sufficiency="not_evaluated", rule_status=status,
                rule_basis="semantic_scope_composition_rule" if qualified or rejected else None,
                qualification="eligible" if qualified else "excluded" if rejected else
                    "unresolved" if in_scope else "not_evaluated", irreducibility="not_evaluated",
                sufficiency_source="local_scope_rule" if qualified else None,
                joint2_status="skipped_by_rule" if qualified else "not_evaluated")
            for rule_id, pair, token in qualified or ():
                records.append(dict(candidate_id=cid, rule_id=rule_id, local_rule_status="pass",
                    joint2_status="skipped_by_rule", skip_reason="semantic_scope_composition_rule",
                    llm_sufficiency="not_evaluated", requirement=requirement, trigger_evidence=pair.basis,
                    reading_content_hashes=pair.readings, root_coordinates=root["source_spans"],
                    root_quotes=root["quotes"], candidate_coordinates=candidate["source_spans"],
                    candidate_quotes=candidate["quotes"], operator_role=pair.operator_role,
                    operator_span=pair.operator, operator_token_span=token, quantifier_span=pair.quantifier,
                    operator_quote=requirement[slice(*pair.operator)],
                    quantifier_quote=requirement[slice(*pair.quantifier)]))
        missing_reason = "cbr_boundary_candidate_unavailable" if unbound_boundary and not eligible else None
        for record in records:
            if record["candidate_id"] in cbr_sources:
                record["cbr_r1_provenance"] = cbr_sources[record["candidate_id"]]
                record["coordinate_sources"] = dict(negation="CBR-R1", quantifier="agent_root")
        return checks, active_expansion, records, missing_reason

    def check(self, candidate, inspector_evidence, final_interpretations):
        if self.root_veto and candidate["kind"] == "root":
            return "reject", "SEM-INDEFINITE-SCOPE: admitted experiment expansion excludes root from selection"
        final = reading_binding(final_interpretations)
        if EXPANSION_BASIS in candidate["basis"] and final != self.original_readings:
            return "unknown", "SEM-INDEFINITE-SCOPE: relation not reviewed for revised interpretation"
        if self.rule_one_assessment(candidate, final) == "reject":
            return "reject", "SEM-NEGATION-SCOPE: single mark omits one reviewed scope operator"
        return self.base.check(candidate, inspector_evidence, final_interpretations)


def register_semantic_experiments(registry, reviews=(), *, rule_one=False, rule_two=False, direct_pass=False):
    registry.register("semantic", SemanticScopeExperiments(tuple(reviews), rule_one, rule_two, direct_pass))
