"""An explicit, journaled transport for the v4 joint-2 exchange callback."""
import json
import os
from pathlib import Path
from time import time

from mechanisms.m123_v4.protocol import DeliveryUnknown, Receipt
from .m123_v4_adapter import digest

PARAMETERS=dict(model="deepseek-flash",temperature=.5,seed=123,stream=False,max_tokens=16384,
                response_format={"type":"json_object"},thinking={"type":"disabled"})


def comparable(request):
    return {k:v for k,v in request.items() if k!="request_id"}


def provider_receipt(request, record):
    if record.get("delivery")=="unknown":
        raise DeliveryUnknown("joint-2 delivery unknown; no retry")
    if record.get("http")!=200:
        raise RuntimeError("joint-2 HTTP failure")
    body=json.loads(record["raw_body"])
    choices=body["choices"]
    if body.get("model")!=PARAMETERS["model"] or len(choices)!=1 or choices[0]["finish_reason"]!="stop":
        raise ValueError("Unexpected joint-2 model or incomplete response")
    return Receipt(request["request_id"],request["sample_id"],choices[0]["message"]["content"])


def replay(archive):
    def exchange(request):
        old=archive["request"]
        if digest(comparable(old))!=digest(comparable(request)):
            raise ValueError("Historical joint-2 request is incompatible with the current plan")
        exchange.audit=dict(mode="historical_replay",request_id=old["request_id"],request_sha256=digest(old),
                            response_sha256=digest(archive["response"]))
        return provider_receipt(request,archive["response"])
    return exchange


def live(journal):
    """Create the callback only. Network access starts when verify calls it."""
    journal=Path(journal)
    def exchange(request):
        import httpx

        key=os.environ.get("LMA_API_KEY")
        if not key:
            raise RuntimeError("Missing LMA_API_KEY")
        payload=dict(PARAMETERS,messages=[
            dict(role="system",content=request["system_prompt"]),
            dict(role="user",content=json.dumps({k:v for k,v in request.items() if k!="system_prompt"},ensure_ascii=False))])
        binding=digest(dict(request=comparable(request),parameters=PARAMETERS))
        journal.mkdir(parents=True,exist_ok=True)
        request_file=journal/f"{binding}.request.json"
        response_file=journal/f"{binding}.response.json"
        try:
            with request_file.open("x",encoding="utf8") as f:
                json.dump(dict(request=request,wire=payload,started_epoch=time()),f,ensure_ascii=False)
        except FileExistsError:
            if not response_file.is_file():
                raise DeliveryUnknown("Existing joint-2 request has no completion record") from None
            return provider_receipt(request,json.loads(response_file.read_bytes()))
        transport=httpx.HTTPTransport(retries=0,trust_env=False)
        with httpx.Client(timeout=150,transport=transport,trust_env=False) as client:
            try:
                response=client.post("https://api.deepseek.com/chat/completions",
                                     headers={"Authorization":"Bearer "+key},json=payload)
                record=dict(http=response.status_code,delivery="confirmed",raw_body=response.text,
                            provider_request_id=response.headers.get("x-request-id"),finished_epoch=time())
            except httpx.RequestError as exc:
                record=dict(delivery="unknown",error_type=type(exc).__name__,finished_epoch=time())
        with response_file.open("x",encoding="utf8") as f:
            json.dump(record,f,ensure_ascii=False)
        return provider_receipt(request,record)
    return exchange


