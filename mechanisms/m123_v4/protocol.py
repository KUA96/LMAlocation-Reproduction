"""Joint response schema and cross-field consistency checks."""
from dataclasses import dataclass
from itertools import combinations
from hashlib import sha256
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Reading(Strict):
    id: str
    text: str


class Claim(Strict):
    status: Literal["Supported", "Contradicted", "Unknown"]
    evidence: list[str]
    reason: str


class P(Claim):
    id: str


class D(Claim):
    ids: list[str]


class Revision(Reading):
    source_version: str
    version: str
    reason: str
    evidence: list[str]


class VersionedP(P):
    version: str


class VersionedD(D):
    versions: list[str]


class CandidateReview(Strict):
    id: str
    versions: list[str]
    coverage: list[P]
    distinctions: list[D]


class JointResponse(Strict):
    request_id: str | None = None
    sample_id: str | None = None
    initial_p: list[P]
    initial_d: list[D]
    revisions: list[Revision]
    recheck_p: list[VersionedP]
    recheck_d: list[VersionedD]
    candidates: list[CandidateReview]


@dataclass(frozen=True)
class Receipt:
    request_id: str
    sample_id: str
    raw_response: str


class DeliveryUnknown(RuntimeError):
    """Transport could not establish delivery. The caller must stop sending."""


def unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def evidence_ok(row, requirement, decisive=True):
    if (not row.reason.strip() or (decisive and not row.evidence)
            or any(not q.strip() or q not in requirement for q in row.evidence)):
        raise ValueError("Invalid reason or source citation")


def judgments(rows, expected, key, requirement):
    indexed = {key(r): r for r in rows}
    if len(indexed) != len(rows) or indexed.keys() != set(expected):
        raise ValueError("Missing, duplicate or foreign judgment key")
    for row in rows:
        evidence_ok(row, requirement, row.status != "Unknown")
    return indexed


def pair_key(row):
    return tuple(row.ids)


def content_version(reading):
    exact = json.dumps([reading["id"], reading["text"]], ensure_ascii=False, separators=(",", ":"))
    return sha256(exact.encode("utf-8")).hexdigest()


def original_versions(original):
    return {r["id"]: "O:" + r["id"] + ":" + content_version(r)[:16] for r in original}


def interpretations(result, original, requirement, versions):
    ids = [r["id"] for r in original]
    pairs = list(combinations(ids, 2))
    p = judgments(result.initial_p, ids, lambda r: r.id, requirement)
    d = judgments(result.initial_d, pairs, pair_key, requirement)
    changed = {r.id: r for r in result.revisions}
    if len(changed) != len(result.revisions) or set(changed) - set(ids):
        raise ValueError("Duplicate or unknown revision ID")
    for r in original:
        key = r["id"]
        if key not in changed:
            continue
        rev = changed[key]
        if rev.source_version != versions[key] or rev.version != f"R:{key}":
            raise ValueError("Revision source or version conflict")
        state = p[key].status
        conflict = any(key in pair and d[pair].status == "Contradicted"
                       and all(p[i].status == "Supported" for i in pair) for pair in pairs)
        if not (state == "Contradicted" or (state == "Supported" and conflict)):
            raise ValueError("Unauthorized revision")
        if not rev.text.strip() or rev.text.strip() == r["text"].strip():
            raise ValueError("Empty or unchanged revision")
        evidence_ok(rev, requirement)
    affected = [pair for pair in pairs if any(i in changed for i in pair)]
    rp = judgments(result.recheck_p, changed, lambda r: r.id, requirement)
    rd = judgments(result.recheck_d, affected, pair_key, requirement)
    pending = {i: changed[i].version if i in changed else versions[i] for i in ids}
    if (any(r.version != pending[i] for i, r in rp.items())
            or any(r.versions != [pending[i] for i in pair] for pair, r in rd.items())):
        raise ValueError("Revision recheck version conflict")
    accept = bool(changed) and all(r.status == "Supported" for r in [*rp.values(), *rd.values()])
    final = [{"id": r["id"], "text": changed[r["id"]].text if accept and r["id"] in changed
              else r["text"]} for r in original]
    final_versions = pending if accept else versions
    labels = {}
    for i in ids:
        labels[i] = ("revision_verified" if accept and i in changed else
                     {"Supported": "original_supported", "Unknown": "original_unknown",
                      "Contradicted": "original_contradicted"}[p[i].status])
    return final, labels, ids, pairs, final_versions


def combine(candidate, ids, pairs, requirement):
    covered = judgments(candidate.coverage, ids, lambda r: r.id, requirement)
    distinct = judgments(candidate.distinctions, pairs, pair_key, requirement)
    labels = {r.status for r in [*covered.values(), *distinct.values()]}
    return "Contradicted" if "Contradicted" in labels else "Unknown" if "Unknown" in labels else "Supported"


def validate(receipt, request, original):
    if receipt.request_id != request["request_id"] or receipt.sample_id != request["sample_id"]:
        raise ValueError("Transport identity conflict")
    data = json.loads(receipt.raw_response, object_pairs_hook=unique_object)
    result = JointResponse.model_validate(data)
    for field in ("request_id", "sample_id"):
        if field in result.model_fields_set and getattr(result, field) != request[field]:
            raise ValueError(f"Explicit {field} conflict")
    req = request["requirement"]
    versions = original_versions(original)
    if request.get("interpretation_versions") != versions or request["original_interpretations"] != original:
        raise ValueError("Local interpretation version ledger conflict")
    final, labels, ids, pairs, active = interpretations(result, original, req, versions)
    expected = {r["id"]: r["kind"] for r in request["candidates"]}
    inner = {i for i, k in expected.items() if k != "expansion"}
    observed = {r.id: r for r in result.candidates}
    if len(observed) != len(result.candidates) or observed.keys() - expected.keys() or inner - observed.keys():
        raise ValueError("Missing, duplicate or foreign candidate ID")
    if any(row.versions != [active[i] for i in ids] for row in observed.values()):
        raise ValueError("Candidate interpretation version conflict")
    statuses = {i: combine(observed[i], ids, pairs, req) for i in sorted(inner)}
    expand = request["search_completeness"]["subset"] and all(s == "Contradicted" for s in statuses.values())
    if expand:
        for i in sorted(expected.keys() - inner):
            if i not in observed:
                raise ValueError("Missing enabled expansion review")
            statuses[i] = combine(observed[i], ids, pairs, req)
    validated = result.model_dump()
    validated["resolved_interpretation_versions"] = [
        dict(id=r["id"], version=active[r["id"]], content_sha256=content_version(r))
        for r in final
    ]
    return final, labels, statuses, expand, validated




