from dataclasses import asdict
from time import perf_counter
from .config import Config
from .schemas import AGENTS, Sample
from .trigger_coordinates import resolve
from . import preprocessing,pattern_matching,prompt_builder,localization

def run(sample: Sample, config=Config(), *, offline_response=None, offline=True, on_stage=None, offline_review=None, offline_m2_review=None, agent_archive=None, localizer_context=None, localizer_exchange=None):
    route=config.ambiguity_localizer_version
    if offline_review is not None or offline_m2_review is not None:
        raise ValueError("Legacy M1/M2 inputs are unavailable in the v4 reproduction package")
    result=dict(sample_id=sample.sample_id,requirement=sample.requirement,
                ambiguity_type=sample.ambiguity_type,execution_trace=[],timing={},token_usage=None)
    def stage(name,enabled,source,fn):
        start=perf_counter()
        entry=dict(stage=name,source=source,input_id=sample.sample_id)
        result["execution_trace"].append(entry)
        try:
            value=fn() if enabled else None
            entry.update(status=("degraded" if name=="preprocessing" and any(v!="ok" for v in value["steps"].values())
                                 else "ok") if enabled else "skipped",output_field=name if enabled else None)
        except Exception as exc:
            entry.update(status="failed",error_type=type(exc).__name__,
                         error="Model request or parsing failed" if name in ("localization","invocation") else str(exc))
            if name=="invocation":
                result["invocation_metadata"]["http_status"]=getattr(exc,"status_code",None)
            value=None
        result[name]=value
        result["timing"][name]=perf_counter()-start
        return value
    def emit(number, name, payload):
        if on_stage:
            entry=next((x for x in reversed(result["execution_trace"]) if x["stage"]==name),{})
            on_stage(number,payload,entry,result["timing"].get(name))
    version = "semantic" + config.semantic_agent_version[1:] if sample.ambiguity_type == "semantic" else AGENTS[sample.ambiguity_type]
    emit(1,None,dict(sample_id=sample.sample_id,requirement=sample.requirement,
                     category=sample.ambiguity_type,agent=f"project_{version}.py",model=config.model))
    doc=None
    def get_prep():
        nonlocal doc
        value,doc=preprocessing.preprocess(sample.requirement)
        return value
    prep=stage("preprocessing",config.preprocessing,"spaCy/benepar",get_prep)
    emit(2,"preprocessing",prep)
    json_components = sample.ambiguity_type == "semantic" and config.semantic_agent_version == "v6"
    agent_args = (sample.ambiguity_type, offline, config.semantic_agent_version) if sample.ambiguity_type == "semantic" else (sample.ambiguity_type, offline)
    agent=stage("agent_load",agent_archive is None,"original Flash script",lambda:localization.load(*agent_args))
    result.pop("agent_load")  # Never serialize module globals or credentials.
    patterns=stage("pattern_matching",config.pattern_matching and agent is not None,
                   "backend rules and legacy syntactic detector",
                   lambda:pattern_matching.match(sample.requirement,sample.ambiguity_type,agent,doc))
    emit(3,"pattern_matching",dict(category=sample.ambiguity_type,result=patterns))
    prompt=stage("prompt",agent is not None,"original builders with evidence blocks",
                 lambda:prompt_builder.build(sample,agent,prep,patterns,config))
    emit(4,"prompt",prompt)
    result["invocation_metadata"]=localization.request_metadata(agent,offline)
    def invoke():
        if offline:
            if isinstance(offline_response,dict):
                raw,envelope=offline_response["raw"],offline_response["envelope"]
                if envelope["choices"][0]["message"]["content"]!=raw or envelope["choices"][0]["finish_reason"]!="stop":
                    raise ValueError("Offline response is not a complete supplier reply")
            elif isinstance(offline_response,str):
                raw,envelope=offline_response,None
            else:
                raise ValueError("An archived or synthetic response is required")
        else:
            raw,envelope=localization.request(agent,prompt["user"],metadata=result["invocation_metadata"])
        result["token_usage"]=envelope.get("usage") if envelope else None
        result["raw_model_response"]=raw
        result["raw_response_envelope"]=envelope
        return raw,envelope
    response=stage("invocation",config.localization and prompt is not None,"offline fixture or Flash",invoke)
    result.pop("invocation")
    emit(5,"invocation",dict(metadata=result["invocation_metadata"],usage=result["token_usage"],
                             envelope=result.get("raw_response_envelope"),raw=result.get("raw_model_response")))
    loc=stage("localization",response is not None,"original parser",
              lambda:localization.parse(agent,sample.ambiguity_type,*response))
    if loc is not None:
        loc["source_trigger"] = resolve(sample.requirement, loc["raw_response"], json_components=json_components)
    if agent_archive is not None:
        from .m123_v4_adapter import archived_localization

        loc=stage("localization",True,"historical Agent archive",lambda:archived_localization(sample,agent_archive))
        if loc is not None:
            result.update(raw_model_response=loc["raw_response"],raw_response_envelope=loc["response_envelope"],
                          token_usage=loc["response_envelope"].get("usage"))
        result["invocation_metadata"].update(mode="archived",model_calls=0)
    emit(6,"localization",dict(category=sample.ambiguity_type,parsed=loc,raw=result.get("raw_model_response")))
    from .localizer_routes import finish
    from .m123_v4_adapter import adapter_failure,digest,execute

    def localize():
        try:
            if loc is None:
                raise ValueError("Agent localization is unavailable")
            return execute(sample,loc,context=localizer_context,prep=prep,doc=doc,exchange=localizer_exchange)
        except (KeyError,ValueError,TypeError,AttributeError,IndexError,OSError,RuntimeError) as exc:
            return adapter_failure(sample,loc,exc)
    out=stage("versioned_localizer",True,route,localize)
    if out["execution_status"]=="failed":
        result["execution_trace"][-1].update(status="failed",error=out["fallback_reason"])
    out["pipeline_localizer"]["pipeline_configuration_sha256"]=digest(asdict(config))
    finish(result,sample,route,loc,out,config.localizer_failure_policy)
    if not config.revision:
        result["revision"]=None
    emit(7,"versioned_localizer",dict(raw=(loc or {}).get("raw_trigger_span",""),result=None,
        final=result["final_trigger_span"],locations=result["final_trigger_locations"],
        structured_output=dict(status="versioned_localizer")))
    emit(8,"revision",dict(trigger=result["final_trigger_span"],result=result["revision"],
        reason_analysis=result["reason_analysis"],uses_reason_analysis=True))
    return result
