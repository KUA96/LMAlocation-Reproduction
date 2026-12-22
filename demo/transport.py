"""In-memory per-analysis cost accounting and DeepSeek wire transport."""
from decimal import Decimal
import json
import os
import re
from uuid import uuid4

import httpx


def pipeline_api_key():
    """Read the frozen Pipeline environment without credential aliases."""
    return os.getenv("LMA_API_KEY") or None


def inherit_windows_pipeline_key():
    """Fill a stale Windows shell from the existing user environment, without writing it."""
    if pipeline_api_key() or os.name != "nt":
        return
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as user_environment:
            value, kind = winreg.QueryValueEx(user_environment, "LMA_API_KEY")
    except OSError:
        return
    if isinstance(value, str) and value.strip() and kind == winreg.REG_SZ:
        os.environ["LMA_API_KEY"] = value


def provider_error_hint(error):
    """Classify known complaint shapes. Never retain provider prose or echoed input."""
    message = error.get("message") if isinstance(error, dict) else error
    if not isinstance(message, str):
        return None
    text = message.casefold()
    if "json" in text and ("prompt" in text or "message" in text) and (
        "must contain" in text or "must include" in text
    ):
        return "json_prompt_required"
    if re.search(r"unknown (?:field|parameter)|unsupported (?:field|parameter)|extra inputs", text):
        return "unsupported_parameter"
    if "max_tokens" in text and re.search(r"range|limit|maximum|minimum|greater|less", text):
        return "invalid_output_limit"
    if re.search(r"invalid model|model.*not found|model.*does not exist", text):
        return "invalid_model"
    if re.search(r"invalid message|messages.*required|invalid role", text):
        return "invalid_messages"
    if "response_format" in text and re.search(r"invalid|unsupported|not supported", text):
        return "invalid_response_format"
    return None


# Provider errors can echo credentials or requirements. Only reconstruct known fields.
ERROR_FIELDS = frozenset({
    "model", "messages", "response_format", "temperature", "top_p", "max_tokens",
    "seed", "thinking", "stream", "tools", "tool_choice", "reasoning_content",
})
ERROR_FIELD_PATTERN = "|".join(sorted(ERROR_FIELDS))


def provider_error_field(error):
    if isinstance(error, dict):
        param = error.get("param")
        if isinstance(param, str) and param in ERROR_FIELDS:
            return param
        error = error.get("message")
    if isinstance(error, str):
        match = re.search(
            rf"\b(?:unknown|unsupported|unrecognized|invalid|unexpected) "
            rf"(?:(?:field|parameter|argument)\s+)?['`\"]?({ERROR_FIELD_PATTERN})\b",
            error, re.IGNORECASE,
        )
        if match:
            return match[1].lower()
    return None


class Budget:
    def __init__(self, settings):
        self.limit = Decimal(settings["budget_usd"])
        self.rates = {k: Decimal(v) for k, v in settings["rates_usd_per_million"].items()}
        self.total = Decimal(0)
        self.entries = []

    def cost(self, input_tokens, output_tokens, cached=0):
        return (self.rates["input"] * (input_tokens - cached)
                + self.rates["cached"] * cached
                + self.rates["output"] * output_tokens) / 1_000_000

    def reserve(self, stage, payload):
        # UTF-8 wire bytes plus framing headroom, charged at the uncached rate.
        cap = self.cost(len(json.dumps(payload, ensure_ascii=False).encode()) + 2048, payload["max_tokens"])
        item = dict(stage=stage, attempt_id=uuid4().hex, status="budget_blocked",
                    reserve_usd=str(cap), cumulative_estimated_usd=str(self.total))
        self.entries.append(item)
        if self.total + cap > self.limit:
            item["budget_reason"] = "estimated_request_exceeds_remaining_analysis_budget"
            raise RuntimeError("Estimated request cost exceeds remaining analysis budget")
        self.total += cap
        item.update(status="reserved", cumulative_estimated_usd=str(self.total))
        return item, cap

    def finish(self, item, reserve, usage):
        try:
            inp, out = usage["prompt_tokens"], usage["completion_tokens"]
            cached = usage.get("prompt_cache_hit_tokens", 0)
            if (any(type(n) is not int or n < 0 for n in (inp, out, cached)) or cached > inp):
                raise ValueError("Invalid provider usage")
        except (KeyError, TypeError, ValueError):
            return  # Hold the full reservation when the provider supplies no valid usage.
        actual = self.cost(inp, out, cached)
        self.total += actual - reserve
        item.update(input_tokens=inp, cached_tokens=cached, output_tokens=out,
                    estimated_usd=str(actual), cumulative_estimated_usd=str(self.total))


class Gateway:
    origin = "https://api.deepseek.com"

    def __init__(self, key, budget):
        if not key:
            raise ValueError("Missing Pipeline credential")
        self._key = key
        self.budget = budget

    def call(self, stage, payload):
        item, reserve = self.budget.reserve(stage, payload)
        # Fixed structural fields only. Prompt and user text are never journaled.
        item["wire_shape"] = dict(
            url=self.origin + "/chat/completions", authentication="bearer",
            content_type="application/json", fields=sorted(payload),
            model=payload.get("model"), temperature=payload.get("temperature"), seed=payload.get("seed"),
            max_tokens=payload["max_tokens"], stream=payload.get("stream"),
            response_format=payload.get("response_format", {}).get("type"),
            top_p=payload.get("top_p"), thinking=payload.get("thinking", {}).get("type"),
            roles=[message["role"] for message in payload.get("messages", [])],
            content_lengths=[len(message["content"]) for message in payload.get("messages", [])],
        )
        try:
            transport = httpx.HTTPTransport(retries=0, trust_env=False)
            with httpx.Client(timeout=150, transport=transport, trust_env=False) as client:
                response = client.post(self.origin + "/chat/completions", json=payload,
                                       headers={"Authorization": f"Bearer {self._key}"})
        except httpx.RequestError as exc:
            item.update(status="delivery_unknown", error_type=type(exc).__name__)
            record = dict(delivery="unknown")
            if stage == "joint2":
                return record
            raise RuntimeError("Agent transport failure") from None
        item.update(status="http_error", http_status=response.status_code,
                    provider_request_id=response.headers.get("x-request-id"))
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code >= 400:
            item["provider_error_format"] = ("json" if body is not None else
                                             "non_json" if response.content else "empty")
            error = (body.get("error") or body.get("detail") or body.get("message")
                     if isinstance(body, dict) else body)
            if body is None and response.content:
                error = response.text[:4096]
            if hint := provider_error_hint(error):
                item["provider_error_hint"] = hint
            if field := provider_error_field(error):
                item["provider_error_field"] = field
        if isinstance(body, dict):
            self.budget.finish(item, reserve, body.get("usage"))
            if response.status_code >= 400 and isinstance(error, dict):
                code = error.get("code") or error.get("type")
                if type(code) is int:
                    code = str(code)
                if (isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", code)
                        and self._key not in code and not code.lower().startswith(("sk-", "bearer"))):
                    item["provider_error_code"] = code
        if response.status_code == 200:
            choices = body.get("choices") if isinstance(body, dict) else None
            reason = (choices[0].get("finish_reason") if isinstance(choices, list) and len(choices) == 1
                      and isinstance(choices[0], dict) else None)
            if reason in ("stop", "length", "content_filter", "tool_calls", "insufficient_system_resource"):
                item["finish_reason"] = reason
            if reason == "stop":
                item["status"] = "received"
                message = choices[0].get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if stage == "agent" and (not isinstance(content, str) or not content.strip()):
                    item.update(status="invalid_response", error_type="empty_agent_content")
            else:
                code = ("output_truncated" if reason == "length" else "invalid_response_json" if body is None
                        else "missing_choices" if not choices else "incomplete_response")
                item.update(status="incomplete_response", error_type=code)
        if stage == "agent" and response.status_code != 200:
            raise RuntimeError("Agent HTTP failure")
        return dict(http=response.status_code, delivery="confirmed", raw_body=response.text)
