"""Direct chat-completions adapter with strict literal offset resolution."""
import datetime
import json
import os
import re
import urllib.request


def resolve(reply, text):
    payload = json.loads(reply)
    if not isinstance(payload, dict) or set(payload) != {"spans"} or not isinstance(payload["spans"], list):
        raise ValueError("Expected a JSON object with a spans array")
    intervals = []
    for item in payload["spans"]:
        if not isinstance(item, dict) or not {"text"} <= item.keys() <= {"text", "occurrence"}:
            raise ValueError("Invalid span object")
        quote = item["text"]
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError("Empty quote")
        hits = [m.start() for m in re.finditer("(?=" + re.escape(quote) + ")", text)]
        n = item.get("occurrence")
        if (n is None and len(hits) != 1 or n is not None and
                (type(n) is not int or not 1 <= n <= len(hits))):
            raise ValueError("Quote absent or occurrence not uniquely specified")
        a = hits[(n or 1)-1]
        intervals.append((a, a+len(quote)))
    if len(intervals) != len(set(intervals)):
        raise ValueError("Duplicate spans")
    return sorted(intervals)


def configure(config):
    if config.get("authorized") is not True or not all(config.get(k) for k in ("model", "provider", "api_version", "endpoint")):
        raise ValueError("LLM configuration is awaiting model/provider/endpoint and billing authorization")
    if not config["endpoint"].startswith("https://"):
        raise ValueError("Only HTTPS endpoints are supported")
    return os.environ[config["key_environment"]]


def request(config, token, prompt, row, audit):
    args = {k: config[k] for k in ("model", "temperature", "max_tokens", "top_p")}
    args["messages"] = [{"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps({k: row[k] for k in ("text", "known_category")})}]
    if config.get("response_format"):
        args["response_format"] = config["response_format"]
    request = urllib.request.Request(config["endpoint"], data=json.dumps(args).encode(),
                                     headers={"Content-Type":"application/json", "Authorization":"Bearer "+token})
    audit["utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with urllib.request.urlopen(request, timeout=config["timeout_seconds"]) as response:
        payload = json.load(response)
    msg = payload["choices"][0]["message"]["content"]
    audit.update(response_id=payload.get("id"), response_model=payload.get("model"), usage=payload.get("usage"),
                 finish_reason=payload["choices"][0].get("finish_reason"), raw_response=msg)
    return resolve(msg, row["text"])

