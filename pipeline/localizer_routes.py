"""Pipeline output adapter and explicit non-default localization routes."""
from copy import deepcopy


def finish(result,sample,route,loc,out,policy):
    text=sample.requirement
    source=loc.get("source_trigger",{}) if loc else {}
    failed=out["execution_status"]=="failed"
    spans=deepcopy(out["final_spans"]) if not failed or policy=="agent" else []
    quotes=[text[a:b] for a,b in spans]
    interpretation=deepcopy(out.get("final_interpretations") or [])
    if not interpretation and loc and route=="v4":
        from mechanisms.m123_v4 import adapt
        try:
            interpretation=adapt(dict(sample=dict(sample_id=sample.sample_id,text=text,category=sample.ambiguity_type),
                                      parsed=loc))["initial_interpretations"]
        except (KeyError,ValueError,TypeError):
            pass
    cause=out.get("reason_analysis")
    fields=(loc or {}).get("category_specific_fields",{})
    position_source=out.get("result_source",{}).get("coordinates","agent_original")
    if failed and policy=="error":
        position_source="publication_withheld"
    repair=dict(mode="reading_options",requires_intent_confirmation=True,reason_analysis=cause,
        agent_impact=fields.get("Impact on Requirement"),agent_fix_candidates=fields.get("Fix Candidates"),
        missing_context=fields.get("Missing Context Information"),
        options=[dict(reading_id=r["id"],requirement_constraint=r["text"],
                      instruction="确认此读法是否符合预期，并将该约束明确写入需求。") for r in interpretation])
    result.update(ambiguity_localizer_version=route,localizer_result=out,final_trigger_span=" … ".join(quotes),
        final_trigger_locations=spans if len(spans)<=1 else [], final_trigger_spans=spans,
        final_trigger_components=quotes,final_interpretations=interpretation,reason_analysis=cause,
        repair_explanations=repair,revision=repair,
        boundary_publication=dict(agent_spans=source.get("spans",[]),final_spans=spans,source=position_source,
                                  review_status=out["execution_status"],fallback_reason=out.get("fallback_reason")),
        status="failed" if failed else "ok" if spans else "empty_prediction")
    return result

