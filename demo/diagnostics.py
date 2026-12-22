"""Privacy-preserving diagnostics for a single accepted Demo analysis."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

LOG_DIR = Path(os.getenv("LMA_DEMO_DIAGNOSTICS_DIR") or (Path(__file__).resolve().parent / "diagnostics"))
STAGES = ("agent", "preprocessing", "coordinates", "inspector", "joint2", "publication", "detection")
AGENT_STAGES = {"agent_load", "prompt", "invocation", "localization"}
USAGE_FIELDS = ("stage", "attempt_id", "status", "http_status", "provider_error_code",
                "provider_error_hint", "provider_error_field", "provider_error_format", "wire_shape", "finish_reason", "error_type", "input_tokens", "output_tokens", "cached_tokens",
                "reserve_usd", "estimated_usd", "cumulative_estimated_usd", "budget_reason")
LABELS = dict(agent="Agent", preprocessing="NLP", coordinates="坐标映射", inspector="Inspector",
              joint2="joint-2", publication="最终发布", detection="歧义检测")
MESSAGES = {
    "budget_blocked": "预计费用超过剩余预算，未发送该请求。",
    "delivery_unknown": "连接失败，无法确认供应商是否收到请求。",
    "invalid_response_json": "供应商响应不是有效的 JSON。",
    "missing_choices": "供应商响应缺少有效的模型输出。",
    "output_truncated": "模型输出达到长度上限，无法作为完整回包使用。",
    "incomplete_response": "供应商未正常结束输出。",
    "empty_agent_content": "Agent 回包没有有效文本。",
    "unresolved_coordinates": "Agent 引文未能映射为合法字符区间。",
    "contract": "joint-2 回包未通过正式契约校验。",
    "agent_parse_failed": "Agent 回包未能解析为定位字段。",
    "agent_load_failed": "无法加载指定类型的 Agent。",
    "prompt_failed": "无法组装指定类型的 Agent 请求。",
    "nlp_failed": "本地语言分析失败。",
    "inspector_failed": "Inspector 未能生成可用证据。",
    "no_published_location": "流程未产生可发布的定位。",
    "agent_input_invalid": "Agent 回包没有提供完整的定位或解释字段。",
    "unexpected_failure": "该阶段未能完成，请使用追踪编号查询本地日志。",
}
BAD_REQUEST_HINTS = {
    "json_prompt_required": "JSON 输出模式缺少供应商要求的提示词。",
    "unsupported_parameter": "供应商指出请求含有不支持的参数。",
    "invalid_output_limit": "供应商指出输出 Token 上限不合法。",
    "invalid_model": "供应商不接受该模型标识。",
    "invalid_messages": "供应商不接受消息结构。",
    "invalid_response_format": "供应商不接受响应格式。",
}
HTTP_MESSAGES = {401: "供应商拒绝身份认证（HTTP 401）。", 403: "供应商拒绝访问（HTTP 403）。",
                 429: "供应商限制了请求频率或配额（HTTP 429）。"}


class AnalysisTrace:
    def __init__(self, trace_id, mode):
        self.trace_id = trace_id
        self.path = LOG_DIR / f"{trace_id}.jsonl"
        self.stages = dict.fromkeys(STAGES, "not_attempted")
        self.write_failed = False
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8") as file:
            file.write(self.line("started", mode=mode))

    def line(self, event, **data):
        return json.dumps(dict(trace_id=self.trace_id, at=datetime.now(timezone.utc).isoformat(),
                               event=event, **data), ensure_ascii=False) + "\n"

    def write(self, event, **data):
        try:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(self.line(event, **data))
        except OSError:
            self.write_failed = True

    def progress(self, stage, status):
        stage = "agent" if stage in AGENT_STAGES else stage
        # A downstream skipped parsing event must not erase a failed request.
        if stage in self.stages and status in {
            "running", "ok", "failed", "degraded", "skipped", "accepted", "skipped_by_rule",
            "not_attempted", "ambiguous", "unambiguous", "abstained",
        } and not (status in {"skipped", "not_attempted"} and self.stages[stage] == "failed"):
            self.stages[stage] = status
            self.write("stage", stage=stage, status=status)

    def finish(self, result, usage, error_type=None):
        result = result or {}
        validation = result.get("validation") or {}
        failed_stage = validation.get("failure_stage")
        publication = result.get("publication") or {}
        final = result.get("final") or []
        source = publication.get("source")
        fallback = bool(final and source in {"agent_original", "agent_recovered"}
                        and (result.get("status") == "failed" or publication.get("fallback_reason")))
        stages = {**self.stages, "publication": "agent_fallback" if fallback else
                  "published" if final else "skipped" if result.get("status") == "skipped" else "no_output"}
        safe_usage = [{k: item[k] for k in USAGE_FIELDS if k in item} for item in usage]
        issue = None
        transport = next((item for item in reversed(safe_usage) if item["status"] not in
                          {"received", "reserved"}), None)
        if transport:
            stage, code = transport["stage"], transport.get("error_type", transport["status"])
            if transport["status"] == "http_error":
                status = transport.get("http_status")
                text = HTTP_MESSAGES.get(status, f"供应商请求失败（HTTP {status}）。")
                hint = BAD_REQUEST_HINTS.get(transport.get("provider_error_hint"))
                if status == 400 and hint:
                    text += hint
                if status == 400 and (field := transport.get("provider_error_field")):
                    text += f"涉及字段 {field}。"
            else:
                text = MESSAGES.get(code, MESSAGES.get(transport["status"], MESSAGES["unexpected_failure"]))
            issue = dict(stage=stage, code=code, message=text)
        elif failed_stage == "contract":
            issue = dict(stage="joint2", code="contract")
        elif stages["coordinates"] == "failed":
            issue = dict(stage="coordinates", code="unresolved_coordinates")
        elif stages["inspector"] == "failed":
            issue = dict(stage="inspector", code="inspector_failed")
        else:
            trail = result.get("trace") or []
            local_failure = next((event["stage"] for event in trail if event.get("status") == "failed"
                                  and event["stage"] in AGENT_STAGES | {"preprocessing"}), None)
            failure = {"agent_load": "agent_load_failed", "prompt": "prompt_failed",
                       "localization": "agent_parse_failed", "preprocessing": "nlp_failed"}
            if local_failure:
                issue = dict(stage="agent" if local_failure in AGENT_STAGES else local_failure,
                             code=failure.get(local_failure, "unexpected_failure"))
            elif failed_stage == "input":
                issue = dict(stage="agent", code="agent_input_invalid")
            elif failed_stage in {"exchange", "inspector"}:
                issue = dict(stage="joint2" if failed_stage == "exchange" else "inspector",
                             code="unexpected_failure" if failed_stage == "exchange" else "inspector_failed")
            elif result.get("status") in {"failed", "empty_prediction"} or error_type:
                active = next((stage for stage, status in stages.items() if status == "running"), "publication")
                issue = dict(stage=active, code="unexpected_failure" if error_type or failed_stage
                             else "no_published_location")
            elif stages["detection"] == "failed":
                issue = dict(stage="detection", code="unexpected_failure")
        if issue:
            issue.setdefault("message", MESSAGES.get(issue["code"], MESSAGES["unexpected_failure"]))
            issue["label"] = LABELS.get(issue["stage"], "分析")
            if issue["stage"] != "publication":
                stages[issue["stage"]] = "failed"
        self.write("finished", stages=stages, issue=issue, requests=safe_usage,
                   final_span_count=len(final), agent_fallback=fallback, pipeline_failure_stage=failed_stage,
                   error_type=error_type)
        return dict(trace_id=self.trace_id, issue=issue, agent_fallback=fallback,
                    log_available=not self.write_failed)
