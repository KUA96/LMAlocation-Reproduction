"""Adapter for the frozen M123 v4 release. No candidate decisions are made here."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from mechanisms.m123_v4 import adapt, verify
from mechanisms.m123_v4.candidate_categories import category_rules, phrase_records
from mechanisms.m123_v4.candidate_generation import Evidence, generate
from mechanisms.m123_v4.contracts import existing_inspector, spans
from mechanisms.m123_v4.output import assemble_location
from mechanisms.m123_v4.rules import Registry
from mechanisms.m123_v4.semantic_scope_experiments import ReviewedScope, register_semantic_experiments

RELEASE = "4.0.0-test154.1"
SOURCE = Path(__file__).resolve().parents[1] / "mechanisms/m123_v4"


def digest(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def identity(sample):
    return dict(sample_id=sample.sample_id, category=sample.ambiguity_type, requirement=sample.requirement)


def validate_context(sample, context):
    if context and any(context.get(k) != v for k, v in identity(sample).items()):
        raise ValueError("Localizer context does not match sample ID, category and requirement")


def archived_localization(sample, archive):
    expected = dict(sample_id=sample.sample_id, text=sample.requirement, category=sample.ambiguity_type)
    if not isinstance(archive, dict) or not isinstance(archive.get("sample"), dict) or any(
            archive["sample"].get(k) != v for k, v in expected.items()):
        raise ValueError("Agent archive identity mismatch")
    loc = deepcopy(archive["parsed"])
    raw = loc["raw_response"]
    envelope = loc["response_envelope"]
    choice = envelope["choices"][0]
    if choice["message"]["content"] != raw or choice.get("finish_reason") != "stop":
        raise ValueError("Agent archive does not match a complete supplier reply")
    return loc


def effective_mapping(loc, text):
    mapping = deepcopy(loc.get("source_trigger", {}))
    if "mapping_status" not in mapping and mapping.get("status") in {"explicit_components", "unique_scalar"}:
        coordinates = spans(mapping.get("spans", []), text)
        components = mapping.get("components") or []
        if coordinates and (not components or [text[a:b] for a,b in coordinates] == [c["text"] for c in components]):
            mapping["mapping_status"] = "success"
    return mapping


def doc_tokens(doc):
    return [dict(index=t.i,text=t.text,start=t.idx,end=t.idx+len(t.text),pos=t.pos_,
                 dependency=t.dep_,head=t.head.i,lemma=t.lemma_) for t in doc if not t.is_space] if doc is not None else []


def checked_token_rows(rows, text):
    if not isinstance(rows,list) or any(not isinstance(t,dict) for t in rows):
        raise ValueError("Expected a list of source-bound tokens")
    indices=set()
    previous=0
    for t in rows:
        a,b,i=t["start"],t["end"],t["index"]
        if (type(a) is not int or type(b) is not int or type(i) is not int or i in indices
                or not previous<=a<b<=len(text) or text[a:b]!=t["text"]
                or not isinstance(t["pos"],str) or not isinstance(t["dependency"],str)
                or type(t["head"]) is not int):
            raise ValueError("Inspector token coordinates or structure do not match the original")
        previous=b
        indices.add(i)
    if any(t["head"] not in indices for t in rows):
        raise ValueError("Inspector dependency head is outside the token projection")
    return rows


def project_inspector(job, prep, local_tokens):
    """Retain genuine Inspector observations and an exactly bound parse tree."""
    packet=existing_inspector(job)
    if not packet.get("structural_relations") and local_tokens:
        packet["structural_relations"]=local_tokens
        packet["structural_relations_source"]="pipeline_preprocessing"
    if (prep and prep.get("text")==job["requirement"] and prep.get("steps",{}).get("constituency")=="ok"):
        packet["archived_constituency"]=dict(text=job["requirement"],sentences=prep["sentences"],
                                             source="pipeline_preprocessing")
    detail=(packet.get("evidence") or {}).get("independent") or {}
    category=job["ambiguity_type"]
    if category=="lexical":
        readings=detail.get("readings",[])
        originals=packet.get("originals",[])
        if len(readings)==len(originals):
            packet["archived_local_observations"]=[
                dict(evidence_type=key,evidence_content=reading[key],candidate_id=original["id"],
                     source="inspector_v3")
                for original,reading in zip(originals,readings,strict=True)
                for key in ("contextual_evidence","applicable_senses") if key in reading]
    if category=="pragmatic":
        packet["archived_reference_evidence"]={k:detail[k] for k in (
            "uncertainty_type","pronouns","reference_selection","readings") if k in detail}
    if category=="language_error" and isinstance(detail.get("error_evidence"),dict):
        packet["archived_error_evidence"]=detail["error_evidence"]
    return packet


def plan_for(sample,root,packet,prep,local_tokens,limit,agent_fields):
    text=sample.requirement
    tokens=packet["structural_relations"]
    trees=packet.get("archived_constituency",{})
    phrases=phrase_records(text,trees["sentences"]) if trees.get("text")==text else ()
    words=tuple(prep["tokens"]) if prep and prep.get("text")==text and prep.get("steps",{}).get("lemma")=="ok" else tuple(local_tokens)
    independent=dict(packet.get("archived_reference_evidence") or {})
    independent["error_evidence"]=packet.get("archived_error_evidence",{})
    evidence=Evidence(tokens=tuple(tokens),phrases=phrases,independent=independent,wordforms=words,agent_fields=agent_fields)
    return dict(generate(text,root,evidence,category_rules(sample.ambiguity_type),limit),
                **identity(sample),g0=root,archive="pipeline_v4_generated",
                inspector_evidence=packet)


def no_exchange(_request):
    raise RuntimeError("joint-2 transport was not configured")


def execute(sample,loc,*,context=None,prep=None,doc=None,exchange=None):
    context=context or {}
    validate_context(sample,context)
    text=sample.requirement
    cat=sample.ambiguity_type
    manifest=json.loads((SOURCE/"VERSION_MANIFEST.json").read_bytes())
    if manifest["version"]!=RELEASE:
        raise ValueError("Unexpected M123 v4 release")
    config=json.loads((SOURCE/"config.json").read_bytes())
    local=doc_tokens(doc)
    recovery=context.get("recovery_tokens",local)
    checked_token_rows(recovery,text)
    mapping=effective_mapping(loc,text)
    archive=dict(sample=dict(sample_id=sample.sample_id,category=cat,text=text),parsed=loc)
    recovery_evidence=dict(sample_id=sample.sample_id,requirement=text,tokens=recovery,
        source=context.get("evidence_source","pipeline_preprocessing")) if recovery else None
    job=adapt(archive,mapping,recovery_evidence=recovery_evidence)
    root=job["coordinate_mapping_record"].get("spans",[])
    packet=context.get("inspector")
    if packet is None:
        packet=project_inspector(job,prep,local) if root else {"structural_relations":[]}
    if not isinstance(packet,dict) or packet.get("category",cat)!=cat:
        raise ValueError("Inspector packet category does not match sample")
    checked_token_rows(packet.get("structural_relations",[]),text)
    plan=context.get("candidate_plan")
    if plan is None and root:
        plan=plan_for(sample,root,packet,prep,recovery,config["candidate_limit"],loc.get("category_specific_fields",{}))
    elif plan and plan.get("inspector_evidence",{}).get("structural_relations") is not None and (
            plan["inspector_evidence"]["structural_relations"]!=packet.get("structural_relations",[])):
        raise ValueError("Frozen plan and Inspector token evidence differ")
    reg=Registry()
    proofs=[]
    if cat=="semantic":
        proofs=[ReviewedScope(text,tuple(r["quantifier"]),tuple(r["operator"]),r["operator_role"],
                              tuple(r["readings"]),r["basis"]) for r in context.get("reviewed_scopes",[])
                if r["requirement"]==text]
        register_semantic_experiments(reg,proofs,rule_one=True,rule_two=True,direct_pass=True)
    result=verify(job,reg,exchange or no_exchange,inspector=lambda _:packet,frozen_candidates=plan)
    result["pipeline_localizer"]=dict(version="v4",release=RELEASE,protocol=config["protocol"],
        configuration_sha256=digest(dict(version=RELEASE,config=config,proofs=[vars(r) for r in proofs])),
        evidence_source=context.get("evidence_source","pipeline_inspector"),input_plan=plan)
    if hasattr(exchange,"audit"):
        result["exchange_audit"]=deepcopy(exchange.audit)
    if result.get("joint2_status")!="skipped_by_rule":
        result["joint2_status"]=("accepted" if result.get("validated_response") else
            "failed" if result.get("request") else "not_attempted")
    return result


def adapter_failure(sample,loc,exc):
    try:
        mapping=effective_mapping(loc or {},sample.requirement)
    except (TypeError,ValueError,AttributeError,KeyError):
        mapping={}
    return dict(**assemble_location(sample.requirement,mapping), execution_status="failed",
        failure_stage="adapter",fallback_reason=f"{type(exc).__name__}: {exc}",joint2_status="not_attempted",
        delivery_status="not_attempted",reason_analysis=(loc or {}).get("reason_analysis"),
        pipeline_localizer=dict(version="v4",release=RELEASE))



