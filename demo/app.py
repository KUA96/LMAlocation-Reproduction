"""Local, opt-in demo for the existing known-type v4 Pipeline."""
from __future__ import annotations
from contextlib import asynccontextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Lock, Thread
from uuid import uuid4
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from pipeline import localization, m123_v4_adapter
from pipeline.config import Config
from pipeline.m123_v4_transport import PARAMETERS, provider_receipt
from pipeline.runner import run
from pipeline.schemas import AGENTS, Sample
from demo.diagnostics import AnalysisTrace
from demo.transport import Budget, Gateway, inherit_windows_pipeline_key, pipeline_api_key

SETTINGS = json.loads((HERE / "config.yaml").read_text(encoding="utf-8-sig"))
VERSION = json.loads((HERE / "demo_version_manifest.json").read_text(encoding="utf-8-sig"))
ROUTE = Config(ambiguity_localizer_version="v4", mechanism_one=False,
               mechanism_two=False, mechanism_three=False)
LIVE_LOCK = Lock()
MODE = "frozen_archive"


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source():
    checked = VERSION["sha256"]
    for name, expected in checked.items():
        if hash_file(ROOT / name) != expected:
            raise RuntimeError(f"Demo source manifest mismatch: {name}")


def pick(source, names):
    return {name: source[name] for name in names.split() if name in source}


def spans(text, pairs):
    answer = []
    for start, end in pairs or []:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError("Invalid Pipeline coordinates")
        answer.append(dict(start=start, end=end, text=text[start:end]))
    return sorted(answer, key=lambda item: (item["start"], item["end"]))


def present(result, mode, usage=None):
    text = result["requirement"]
    loc = result.get("localization") or {}
    review = result.get("localizer_result") or {}
    plan = review.get("candidate_plan") or {}
    publication = result.get("boundary_publication") or {}
    mapping = loc.get("source_trigger") or {}
    return dict(
        mode=mode, sample_id=result["sample_id"], requirement=text, category=result["ambiguity_type"],
        status=result["status"], initial=spans(text, mapping.get("spans")),
        declaration=loc.get("raw_trigger_span"), mapping_status=mapping.get("mapping_status"),
        final=spans(text, result.get("final_trigger_spans")),
        original_explanations=loc.get("candidate_interpretations"),
        original_cause=loc.get("reason_analysis"), final_interpretations=result.get("final_interpretations"),
        cause=result.get("reason_analysis"), repair=result.get("repair_explanations"),
        publication=publication, nlp=pick(result.get("preprocessing") or {}, "tokens steps sentences"),
        patterns=result.get("pattern_matching"), inspector=review.get("inspector_evidence"),
        plan=pick(plan, "g0 S_in S_out search"), validation=pick(review,
            "candidate_checks search_completeness joint2_status delivery_status sufficient_status "
            "rule_status irreducibility_status selected_candidate minimal_candidates failure_stage "
            "fallback_reason location_update_status location_output_status rule_pass_records"),
        trace=[pick(s, "stage status error_type") for s in result.get("execution_trace", [])],
        usage=usage or [],
    )


def archive_items(mode="localize"):
    path = HERE / ("end_to_end_examples.json" if mode == "end_to_end" else "archived_examples.json")
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def live_enabled():
    return SETTINGS["live_enabled"] and os.getenv("LMA_DEMO_ENABLE_LIVE", "1") == "1"


def readiness():
    return bool(live_enabled() and pipeline_api_key())


@asynccontextmanager
async def lifespan(_app):
    verify_source()
    yield


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.middleware("http")
async def security(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    return response


@app.get("/")
def home():
    return FileResponse(HERE / "static/index.html")


@app.get("/api/status")
def status():
    return dict(live_ready=readiness(), end_to_end_ready=False, version=VERSION["pipeline_version"],
                limit=SETTINGS["max_requirement_chars"], budget_usd=SETTINGS["budget_usd"])


@app.get("/api/examples")
def examples(mode: str = "localize"):
    return [pick(x, "sample_id category requirement") for x in archive_items(mode).values()]


@app.get("/api/examples/{sample_id}")
def example(sample_id: str, mode: str = "localize"):
    item = archive_items(mode).get(sample_id)
    if item is None:
        raise HTTPException(404, "Archived example unavailable")
    return item


class Analysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement: str = Field(min_length=1, max_length=SETTINGS["max_requirement_chars"])
    category: str = Field(max_length=20)


def live_result(sample, send, gateway):
    original_inspector = m123_v4_adapter.project_inspector

    def inspector(*args, **kwargs):
        send("progress", stage="inspector", status="running")
        try:
            result = original_inspector(*args, **kwargs)
        except Exception:
            send("progress", stage="inspector", status="failed")
            raise
        send("progress", stage="inspector", status="ok")
        return result

    def request(agent, user, *, metadata=None):
        send("progress", stage="invocation", status="running")
        defaults = inspect.signature(agent["CustomOpenAIDialogAgent"].__init__).parameters
        payload = {k: defaults[k].default for k in ("model", "temperature", "seed")}
        if payload["model"] != ROUTE.model or defaults["base_url"].default.rstrip("/") != gateway.origin:
            raise ValueError("Unexpected Agent transport configuration")
        payload.update(stream=False, max_tokens=SETTINGS["agent_output_limit"],
                       messages=[dict(role="system", content=agent["SYS_PROMPT"]),
                                 dict(role="user", content=user)])
        record = gateway.call("agent", payload)
        metadata["http_status"] = record["http"]
        body = json.loads(record["raw_body"])
        choice, = body["choices"]
        if choice["finish_reason"] != "stop":
            raise ValueError("Incomplete Agent response")
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Agent response contains no text")
        return content, body

    def exchange(query):
        send("progress", stage="joint2", status="running")
        payload = dict(PARAMETERS, messages=[
            dict(role="system", content=query["system_prompt"]),
            dict(role="user", content=json.dumps({k: v for k, v in query.items() if k != "system_prompt"},
                                                 ensure_ascii=False)),
        ])
        return provider_receipt(query, gateway.call("joint2", payload))

    def progress(_number, _payload, entry, _timing):
        if entry:
            send("progress", **pick(entry, "stage status"))

    # The live lease also isolates the temporary transport bindings from another request.
    with patch.object(localization, "request", request), patch.object(
        m123_v4_adapter, "project_inspector", inspector
    ):
        result = run(sample, ROUTE, offline=False, on_stage=progress, localizer_exchange=exchange)
        review = result.get("localizer_result") or {}
        loc = result.get("localization") or {}
        original = review.get("original_input") or {}
        mapping = original.get("coordinate_mapping_record") or loc.get("source_trigger") or {}
        if mapping:
            resolved = mapping.get("mapping_status") == "success" and bool(mapping.get("spans"))
            send("progress", stage="coordinates", status="ok" if resolved else "failed")
        joint_status = review.get("joint2_status")
        if joint_status:
            send("progress", stage="joint2", status=joint_status)
        return result


@app.post("/api/analyze")
def analyze(data: Analysis, request: Request):
    if data.category not in AGENTS:
        raise HTTPException(400, "Choose a valid category")
    return start_analysis(data, request)


@app.post("/api/end-to-end")
def analyze_end_to_end():
    raise HTTPException(410, "本复现包仅提供端到端归档示例。")


def start_analysis(data, request):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Cross-site analysis is disabled")
    if not data.requirement.strip():
        raise HTTPException(400, "Provide a requirement")
    if not live_enabled():
        raise HTTPException(503, "实时分析尚未启用。")
    key = pipeline_api_key()
    if key is None:
        raise HTTPException(503, "实时分析缺少 Pipeline 环境变量 LMA_API_KEY。")
    if key in data.requirement:
        raise HTTPException(400, "需求文本不能包含模型密钥。")
    if not LIVE_LOCK.acquire(blocking=False):
        raise HTTPException(429, "One analysis is already running")
    messages = Queue()
    sid = uuid4().hex
    try:
        trace = AnalysisTrace(sid, "known_type")
    except OSError:
        LIVE_LOCK.release()
        raise HTTPException(503, "本地诊断日志无法写入，未发送模型请求。") from None
    budget = Budget(SETTINGS)

    gateway = Gateway(key, budget)
    encoded_key = json.dumps(key, ensure_ascii=False)[1:-1]

    def send(event, **data):
        if event == "progress":
            trace.progress(data.get("stage"), data.get("status"))
        wire = json.dumps(dict(event=event, trace_id=sid, **data), ensure_ascii=False)
        messages.put(wire.replace(encoded_key, "[REDACTED]"))

    def work():
        try:
            send("progress", stage="preprocessing", status="running")
            result = live_result(Sample(sid, data.requirement, data.category), send, gateway)
            shown = present(result, "live", budget.entries)
            shown["diagnostic"] = trace.finish(shown, budget.entries)
            send("result", data=shown)
        except Exception as exc:
            error_type = type(exc).__name__
            diagnostic = trace.finish(None, budget.entries, error_type=error_type)
            send("error", error_type=error_type, usage=budget.entries, diagnostic=diagnostic)
        finally:
            LIVE_LOCK.release()
            messages.put(None)

    Thread(target=work, daemon=True).start()

    def stream():
        while (item := messages.get()) is not None:
            yield item + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Trace-ID": sid})


if __name__ == "__main__":
    import uvicorn
    inherit_windows_pipeline_key()
    uvicorn.run(app, host="127.0.0.1", port=SETTINGS["port"], access_log=False)

