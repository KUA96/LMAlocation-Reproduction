"""One injected exchange per valid sample, atomic acceptance and audit trail."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from .contracts import GROUPS, Structure, existing_inspector, spans, split_inspector
from .frozen_candidates import bind_frozen_candidates, frozen_scopes
from .output import assemble_location
from .protocol import DeliveryUnknown, JointResponse, original_versions, validate
from .rules import plan, strict

HERE = Path(__file__).parent


def choose(candidates, checks, completeness, expand):
    active = [r for r in candidates if r["kind"] != "expansion" or expand]
    complete = completeness["subset"] and (not expand or completeness["expansion"])
    minima = []
    for row in active:
        cid = row["id"]
        subsets = [other["id"] for other in active if strict(other["source_spans"], row["source_spans"])]
        proven = (complete and checks[cid]["qualification"] == "eligible"
                  and all(checks[i]["qualification"] == "excluded" for i in subsets))
        checks[cid]["proper_candidate_ids"] = subsets
        checks[cid]["irreducibility"] = "verified_in_scope" if proven else "not_confirmed"
        if proven:
            minima.append(row)
    unresolved = any(checks[r["id"]]["qualification"] == "unresolved" for r in active)
    if not complete:
        return None, minima, "search_incomplete"
    if len(minima) > 1:
        return None, minima, "multiple_minima"
    if len(minima) == 1 and not unresolved:
        return minima[0], minima, None
    return None, minima, "unresolved_candidate" if unresolved else "no_verified_minimum"


def check_candidates(candidates, rules, evidence, final, states):
    result = {}
    for candidate in candidates:
        cid = candidate["id"]
        if cid not in states:
            result[cid] = dict(llm_sufficiency="not_evaluated", rule_status="not_evaluated",
                               rule_basis=None, qualification="not_evaluated", irreducibility="not_evaluated")
            continue
        status, basis = rules.check(deepcopy(candidate), deepcopy(evidence), deepcopy(final))
        if status not in {"pass", "reject", "unknown"} or not isinstance(basis, str) or not basis.strip():
            raise ValueError("Invalid category-rule decision")
        llm = states[cid]
        q = ("excluded" if status == "reject" else "unresolved" if status == "unknown" or llm == "Unknown"
             else "eligible" if llm == "Supported" else "excluded")
        result[cid] = dict(llm_sufficiency=llm, rule_status=status, rule_basis=basis, qualification=q)
    return result


def verify(job, registry, exchange, *, inspector=existing_inspector, frozen_candidates=None):
    original = deepcopy(job)
    record = original.get("coordinate_mapping_record")
    record = record if isinstance(record, dict) else {}
    roots = deepcopy(record.get("spans", []))
    location = assemble_location(original.get("requirement"), record)
    recovery = original.get("agent_span_recovery", {})
    recovered = recovery.get("status") == "recovered_mapping_valid"
    location_source = "agent_recovered" if recovered and location["final_spans"] else "agent_original"
    initial = original.get("initial_interpretations", [])
    baseline = []
    result = dict(original_input=original, reason_analysis=original.get("reason_analysis"),
                  **location,
                  final_interpretations=deepcopy(initial), interpretation_status={},
                  execution_status="failed", update_status="unchanged",
                  interpretation_update_status="unchanged",
                  result_source=dict(coordinates=location_source, interpretations="agent_original"),
                  fallback_reason=None, request=None, raw_response=None, delivery_status="not_attempted",
                  sufficient_status="not_evaluated", rule_status="not_evaluated",
                  irreducibility_status="not_evaluated", candidate_checks={})
    stage = "input"
    try:
        baseline = [{"id": r["id"], "text": r["text"]} for r in initial]
        result["final_interpretations"] = baseline
        sample_id, category, text = (original[k] for k in ("sample_id", "ambiguity_type", "requirement"))
        if (not isinstance(sample_id, str) or not sample_id.strip() or category not in GROUPS
                or not isinstance(text, str) or not text.strip() or not isinstance(original.get("reason_analysis"), str)
                or not isinstance(original["original_agent_output"]["raw_response"], str)
                or not isinstance(original["original_agent_output"]["response_envelope"], dict)
                or len(baseline) < 2 or len({r["id"] for r in baseline}) != len(baseline)
                or any(not isinstance(r["id"], str) or not r["id"].strip()
                       or not isinstance(r["text"], str) or not r["text"].strip() for r in baseline)):
            raise ValueError("Incomplete Agent input")
        coords = spans(roots, text)
        if not coords or record.get("mapping_status") != "success":
            raise ValueError("Initial coordinates are empty or not fully resolved")
        rules = registry.get(category)
        structural_check = getattr(rules, "requires_frozen_candidates", False)
        if structural_check and frozen_candidates is None:
            raise ValueError("Structural rule requires a bound frozen candidate plan")
        stage = "inspector"
        tokens, evidence = split_inspector(inspector(deepcopy(original)))
        result["inspector_evidence"] = evidence
        stage = "candidate_generation"
        config = json.loads((HERE / "config.json").read_bytes())
        source = Structure(text, category, coords, tokens)
        if category == "semantic" and hasattr(rules, "with_semantic_input"):
            rules = rules.with_semantic_input(original, source)
        scopes = None
        if frozen_candidates is not None:
            scopes, audit = frozen_scopes(frozen_candidates, source, sample_id)
            result["frozen_candidate_intake"] = audit
        candidates, completeness = plan(source, rules, config["candidate_limit"], frozen_scopes=scopes)
        if frozen_candidates is not None:
            bind_frozen_candidates(audit, candidates)
        if category == "semantic" and hasattr(rules, "with_semantic_plan"):
            rules = rules.with_semantic_plan(candidates)
        result["candidate_plan"] = candidates
        result["search_completeness"] = completeness
        if category == "semantic" and hasattr(rules, "semantic_direct_reviews"):
            stage = "semantic_rule_direct"
            direct = rules.semantic_direct_reviews(candidates, text, result.get("frozen_candidate_intake"))
            if direct is not None:
                checks, active_expansion, passes, missing_reason = direct
                direct_completeness = dict(completeness, subset=all(completeness.values()))
                selected, minima, reason = choose(candidates, checks, direct_completeness, active_expansion)
                location = assemble_location(text, record, verified_candidate=selected)
                updated = location["location_update_status"] == "updated"
                result.update(**location, execution_status="success",
                    update_status=location["location_update_status"], candidate_checks=checks,
                    joint2_status="skipped_by_rule", skip_reason="semantic_scope_composition_rule",
                    rule_pass_records=passes, direct_expansion_active=active_expansion,
                    expansion_enabled=False, sufficient_status="not_evaluated",
                    rule_status=checks[selected["id"]]["rule_status"] if selected else "not_evaluated",
                    irreducibility_status=checks[selected["id"]]["irreducibility"] if selected else "not_evaluated",
                    selected_candidate=selected["id"] if selected else None,
                    minimal_candidates=[c["id"] for c in minima], fallback_reason=missing_reason or reason,
                    result_source=dict(coordinates="v4_verified" if updated else location_source,
                                       interpretations="agent_original"))
                return result
        stage = "exchange"
        prompt = (HERE / "prompt.txt").read_text(encoding="utf-8-sig")
        request = dict(request_id=uuid4().hex, protocol=config["protocol"], sample_id=sample_id,
                       ambiguity_type=category, requirement=text, reason_analysis=result["reason_analysis"],
                       original_interpretations=baseline, interpretation_versions=original_versions(baseline),
                       structural_relations=tokens,
                       inspector_evidence=evidence, candidates=candidates, search_completeness=completeness,
                       response_schema=JointResponse.model_json_schema(), system_prompt=prompt,
                       prompt_sha256=sha256(prompt.encode()).hexdigest())
        result["request"] = deepcopy(request)
        result["delivery_status"] = "attempted"
        receipt = exchange(deepcopy(request))
        result["raw_response"] = receipt.raw_response
        result["response_binding"] = dict(request_id=receipt.request_id, sample_id=receipt.sample_id)
        result["delivery_status"] = "response_received"
        stage = "contract"
        final, labels, states, expand, verified = validate(receipt, request, baseline)
        if frozen_candidates is not None:
            for entry in audit["candidates"]:
                if entry["status"] == "admitted":
                    entry["candidate_review_activated"] = entry["joint_candidate_id"] in states
        result.update(validated_response=verified, expansion_enabled=expand,
                      ignored_expansion_ids=[r["id"] for r in verified["candidates"] if r["id"] not in states])
        stage = "rules"
        check_evidence = evidence
        if structural_check:
            check_evidence = dict(evidence, joint_structure_context=dict(
                text=text, root=coords, tokens=tokens, reason_analysis=result["reason_analysis"]))
        checks = check_candidates(candidates, rules, check_evidence, final, states)
        stage = "irreducibility"
        selected, minima, reason = choose(candidates, checks, completeness, expand)
        location = assemble_location(text, record, verified_candidate=selected)
        final_check = checks[selected["id"] if selected else "S0"]
        updated = location["location_update_status"] == "updated"
        result.update(**location,
                      final_interpretations=final, interpretation_status=labels, candidate_checks=checks,
                      minimal_candidates=[r["id"] for r in minima], selected_candidate=selected["id"] if selected else None,
                      execution_status="success", update_status="updated" if updated or final != baseline else "unchanged",
                      interpretation_update_status="updated" if final != baseline else "unchanged",
                      fallback_reason=reason, sufficient_status=final_check["llm_sufficiency"],
                      rule_status=final_check["rule_status"], irreducibility_status=final_check["irreducibility"],
                      result_source=dict(coordinates="v4_verified" if updated else location_source,
                                         interpretations="v4_revision" if final != baseline else "agent_original"))
    except Exception as exc:
        if isinstance(exc, DeliveryUnknown):
            result["delivery_status"] = "delivery_unknown"
        elif stage == "exchange" and result["delivery_status"] == "attempted":
            result["delivery_status"] = "transport_failed"
        result.update(failure_stage=stage, fallback_reason=f"{type(exc).__name__}: {exc}")
    return result




