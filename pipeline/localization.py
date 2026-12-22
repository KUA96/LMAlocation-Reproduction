from pathlib import Path
from functools import lru_cache
import os
import runpy
import tempfile
from unittest.mock import patch
from .schemas import AGENTS

ROOT=Path(__file__).resolve().parents[1] / "PycharmProjects/pythonProject-repair"

@lru_cache(maxsize=12)
def load(category, offline, semantic_agent_version="v6"):
    version = f"semantic{semantic_agent_version[1:]}" if category == "semantic" else AGENTS[category]
    # AgentScope creates a cache directory at import time.
    if not offline and not os.getenv("LMA_API_KEY"):
        raise RuntimeError("Missing LMA_API_KEY")
    with tempfile.TemporaryDirectory(prefix="lma-agent-") as tmp:
        env={"AS_HOME_PATH":tmp}
        if offline:
            env["LMA_API_KEY"]="offline-placeholder"
        with patch.dict(os.environ,env):
            return runpy.run_path(str(ROOT/f"project_{version}.py"),run_name="pipeline_agent")

def request_metadata(agent, offline):
    from inspect import signature
    fields=signature(agent["CustomOpenAIDialogAgent"].__init__).parameters if agent else {}
    def default(name):
        return fields[name].default if name in fields else None
    return dict(mode="offline" if offline else "live",agent="pipeline",model=default("model"),
                base_url=default("base_url"),temperature=default("temperature"),seed=default("seed"),http_status=None)

def request(agent, user, *, metadata=None):
    obj=agent["CustomOpenAIDialogAgent"](name="pipeline",sys_prompt=agent["SYS_PROMPT"],
                                          api_key=os.environ["LMA_API_KEY"])
    client = obj.client
    if metadata is not None and "max_retries" in metadata:
        client = client.with_options(max_retries=metadata["max_retries"], timeout=metadata["timeout_seconds"])
    with client:
        # Use the same SDK request contract, exposing usage and the full reply
        # which the legacy Agent method reduces to content only.
        completions=client.chat.completions
        wire=getattr(completions,"with_raw_response",None) if metadata is not None else None
        create=wire.create if wire is not None else completions.create
        result=create(model=obj.model,
                messages=[{"role":"system","content":obj.sys_prompt},{"role":"user","content":user}],
                temperature=obj.temperature,seed=obj.seed,stream=False)
        if wire is not None:
            metadata["http_status"]=result.status_code
            result=result.parse()
        return result.choices[0].message.content or "",result.model_dump(mode="json")

_FIELDS=dict(lexical="Sense Candidates",syntactic="Structure Explanation",semantic="Readings",
             pragmatic="Possible Contexts",syntax="Pattern Readings",language_error="Fix Candidates")
_EXTRACT=dict(lexical="extract_senses",semantic="extract_readings",syntax="extract_patterns",
              language_error="extract_fixes")
def parse(agent,category,text,detailed):
    fields=agent["parse_agent_output"](text)
    key=_FIELDS[category]
    explanations=dict(field=key,raw=fields.get(key,""))
    if category in _EXTRACT:
        explanations["extracted"]=agent[_EXTRACT[category]](explanations["raw"])
    return dict(raw_response=text,response_envelope=detailed,parsed=fields,
                raw_trigger_span=fields.get("Minimal Trigger Span",""),
                candidate_interpretations=explanations,reason_analysis=fields.get("Reason Analysis",""),
                category_specific_fields=fields)
