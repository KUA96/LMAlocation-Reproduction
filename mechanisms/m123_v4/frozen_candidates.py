"""Adapt a caller-supplied, sample-bound offline archive to joint-2 scopes."""
from copy import deepcopy

from .contracts import spans
from .rules import Scope, geometry_key, strict


def frozen_scopes(archive, source, sample_id):
    if (archive["sample_id"], archive["category"], archive["requirement"],
            spans(archive["g0"], source.requirement)) != (
            sample_id, source.ambiguity_type, source.requirement, source.roots):
        raise ValueError("Frozen candidate archive does not match the Agent input")
    search = archive["search"]
    if any(type(search.get(key)) is not bool for key in ("inward", "complete", "truncated")):
        raise ValueError("Frozen candidate search completeness is missing")
    options = {"subset": [], "expansion": []}
    complete = {"subset": search["inward"], "expansion": search["complete"]}
    audit = {
        "sample_id": sample_id, "category": source.ambiguity_type,
        "requirement": source.requirement, "archive": archive["archive"],
        "inspector_evidence": deepcopy(archive["inspector_evidence"]),
        "archive_search": deepcopy(search), "candidates": [],
    }
    seen = set()
    roots = 0
    for pool in ("S_in", "S_out"):
        for entry in archive[pool]:
            candidate_id = entry["id"]
            coords = spans(entry["source_spans"], source.requirement)
            quotes = [source.requirement[a:b] for a, b in coords]
            origins = entry["origins"]
            if not isinstance(candidate_id, str) or not candidate_id or candidate_id in seen:
                raise ValueError("Invalid or repeated frozen candidate ID")
            seen.add(candidate_id)
            if not coords or quotes != entry["quotes"] or not origins:
                raise ValueError(f"Invalid coordinate, quote or provenance for {candidate_id}")
            kind = entry["kind"]
            record = dict(archive_candidate=deepcopy(entry), pool=pool, status="unsupported_geometry")
            audit["candidates"].append(record)
            if kind == "root":
                if pool != "S_in" or coords != source.roots:
                    raise ValueError("Invalid frozen root")
                roots += 1
                record["status"] = "root_retained"
                continue
            if geometry_key(coords) == geometry_key(source.roots):
                record["status"] = "duplicate_root"
                continue
            semantic_stage = ("C1_subset" if pool == "S_in" and kind == "subset"
                              else "C2" if pool == "S_out" and kind == "expansion" else None)
            if semantic_stage is not None:
                applicable = [o for o in origins if o["stage"] == semantic_stage]
                pair = (coords, source.roots) if semantic_stage == "C1_subset" else (source.roots, coords)
                if (not strict(*pair) or not applicable
                        or any(spans(o["parent"], source.requirement) != source.roots
                               or not isinstance(o["rule"], str) or not o["rule"].strip()
                               for o in applicable)):
                    raise ValueError(f"Invalid frozen parent, type or geometry for {candidate_id}")
                basis = "Frozen offline " + semantic_stage + " " + candidate_id + ": " + ", ".join(
                    sorted({o["rule"] for o in applicable}))
                options[kind].append((coords, basis))
                complete["subset"] &= search["inward"] and not search["truncated"]
                if kind == "expansion":
                    complete["expansion"] &= search["complete"] and not search["truncated"]
                record.update(status="admitted", joint_kind=kind,
                              geometry=geometry_key(coords), joint_basis=basis)
            else:
                # joint-2 does not review a C3 repartition or disjoint alternative as an expansion.
                complete["subset" if pool == "S_in" else "expansion"] = False
    if search["truncated"]:
        complete = {"subset": False, "expansion": False}
    if roots != 1:
        raise ValueError("Frozen archive must retain exactly one Agent root")
    return {kind: Scope(tuple(rows), complete[kind]) for kind, rows in options.items()}, audit


def bind_frozen_candidates(audit, candidates):
    by_geometry = {geometry_key(c["source_spans"]): c for c in candidates}
    for record in audit["candidates"]:
        if record["status"] != "admitted":
            continue
        candidate = by_geometry.get(record["geometry"])
        record["candidate_available"] = candidate is not None
        record["joint_candidate_id"] = candidate["id"] if candidate is not None else None
        record["candidate_review_activated"] = None
