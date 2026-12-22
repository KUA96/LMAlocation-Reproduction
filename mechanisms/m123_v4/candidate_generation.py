"""Candidate-only C1/C2/C3 planning for M123 v4.

The historical joint validator still consumes its original plan contract.
"""
from dataclasses import dataclass
from typing import NamedTuple

from .contracts import spans
from .contraction_boundary import recover
from .rules import SINGLETON_BASIS, singleton_subsets, strict


class Hint(NamedTuple):
    coordinates: tuple
    rule: str
    basis: dict


@dataclass(frozen=True)
class Scope:
    options: tuple = ()
    complete: bool = True
    missing: tuple = ()


@dataclass(frozen=True)
class Evidence:
    tokens: tuple = ()
    phrases: tuple = ()
    independent: dict | None = None
    agent_fields: dict | None = None
    wordforms: tuple = ()


def window(root, addition, text, contiguous):
    parts = sorted((*root, *addition))
    result = []
    attached = []
    for a, b in parts:
        is_addition = (a,b) in addition
        if result and (a < result[-1][1] or (contiguous and (is_addition or attached[-1])
                                               and not text[result[-1][1]:a].strip())):
            result[-1] = (result[-1][0], max(b, result[-1][1]))
            attached[-1] = is_addition
        else:
            result.append((a,b))
            attached.append(is_addition)
    return tuple(result)


def generate(text, roots, evidence, rules, limit=48):
    roots = spans(roots, text)
    if type(limit) is not int or limit < 1:
        raise ValueError("Candidate cap must be a positive integer")
    inward = rules.subsets(text, roots, evidence) if roots else Scope(complete=False, missing=("empty_root",))
    sides = rules.neighbors(text, roots, evidence) if roots else {}
    alternatives = rules.alternatives(text, roots, evidence) if roots else Scope()
    nodes = {}
    events = []
    missing = set(inward.missing) | set(alternatives.missing)
    complete = dict(inward=inward.complete,left=bool(roots),right=bool(roots),both=bool(roots),
                    repartition=bool(roots),alternatives=alternatives.complete,associated=True,global_deduplication=True)

    def add(coords, stage, hint, parent=None, side=None):
        coords = spans(coords,text)
        if not coords and stage != "C1_root":
            raise ValueError("Empty generated candidate")
        if stage in {"C1_subset","C3"} and not strict(coords,parent):
            raise ValueError("Not a legal strict subset")
        if stage=="C2" and not strict(roots,coords):
            raise ValueError("Not a legal expansion window")
        origin=dict(stage=stage,rule=hint.rule,basis=hint.basis,
                    parent=[list(x) for x in parent] if parent is not None else None,side=side)
        nodes.setdefault(coords,[]).append(origin)

    add(roots,"C1_root",Hint(roots,"Agent",{}))
    for h in inward.options:
        add(h.coordinates,"C1_subset",h,roots)
    for coords in singleton_subsets(roots):
        add(coords, "C1_subset",
            Hint(coords, "singleton_component", {"reason": SINGLETON_BASIS}), roots)

    selected={}
    for side in ("left","right"):
        scope=sides.get(side,Scope())
        missing.update(scope.missing)
        complete[side]=scope.complete
        observed={}
        for h in scope.options:
            q=spans(h.coordinates,text)
            if not q:
                raise ValueError("Empty expansion unit")
            end=q[-1][1]
            start=q[0][0]
            allowed=end<=roots[0][0] if side=="left" else start>=roots[-1][1]
            if not allowed:
                raise ValueError("Expansion unit lies on the wrong side")
            observed.setdefault(q,[]).append(h)
        ranked=sorted(observed,key=lambda q: (roots[0][0]-q[-1][1],q) if side=="left"
                      else (q[0][0]-roots[-1][1],q))
        if ranked:
            selected[side]=observed[ranked[0]]
        if len(ranked)>1:
            complete[side]=False
            events.append(dict(reason="one_structure_per_side",side=side,omitted_coordinates=ranked[1:]))
    complete["both"]=complete["left"] and complete["right"]
    proposals=[(side,values) for side,values in selected.items()]
    if len(selected)==2:
        proposals.append(("both",selected["left"]+selected["right"]))
    internal=sides.get("internal",Scope())
    complete["associated"]=internal.complete
    missing.update(internal.missing)
    proposals.extend(("internal",[h]) for h in internal.options)
    for side, evidence_rows in proposals:
        additions=tuple(sorted({s for row in evidence_rows for s in row.coordinates}))
        expanded=window(roots,additions,text,rules.contiguous_windows)
        hint=Hint(expanded,"+".join(dict.fromkeys(h.rule for h in evidence_rows)),
                  dict(added=additions,observations=[h.basis for h in evidence_rows]))
        add(expanded,"C2",hint,roots,side)
        refinements=rules.subsets(text,expanded,evidence)
        complete["repartition"] &= refinements.complete
        missing.update(refinements.missing)
        for h in refinements.options:
            add(h.coordinates,"C3",h,expanded,side)
    for h in alternatives.options:
        add(h.coordinates,"alternative",h,roots)

    contractions = recover(text, roots, evidence.wordforms)
    complete["contraction_boundary"] = all(d.status != "unconfirmed" for d in contractions)
    if not complete["contraction_boundary"]:
        missing.add("archived_contraction_wordform_unconfirmed")
    for decision in contractions:
        if decision.coordinates is None:
            continue
        add(decision.coordinates, "C2", Hint(decision.coordinates, "CBR-R1", decision.evidence),
            roots, "boundary")

    ordered=sorted(nodes, key=lambda q: (q!=roots,all(s["rule"]=="CBR-R1" for s in nodes[q]),
                                         not any(s["stage"].startswith("C1") for s in nodes[q]),q))
    omitted=ordered[limit:]
    if omitted:
        events.append(dict(reason="candidate_cap",omitted=[dict(spans=q, origins=nodes[q]) for q in omitted]))
    sin=[]; sout=[]
    for i,q in enumerate(ordered[:limit]):
        origins=nodes[q]
        inner=any(s["stage"].startswith("C1") for s in origins)
        group=sin if inner else sout
        group.append(dict(id=f"S{i}",kind="root" if q==roots else "subset" if inner else
                          "alternative" if any(s["stage"]=="alternative" for s in origins) else
                          "expansion" if strict(roots,q) else "repartition",
                          source_spans=[list(x) for x in q],quotes=[text[a:b] for a,b in q],origins=origins))
    return dict(S_in=sin,S_out=sout,search=dict(**complete,missing_evidence=sorted(missing),
                contraction_decisions=[dict(component=d.component,status=d.status,reason=d.reason,
                                            evidence=d.evidence,coordinates=d.coordinates) for d in contractions],
                truncated=bool(omitted),truncation_count=len(omitted),complete=all(complete.values()) and not omitted,
                events=events,distinct_before_cap=len(nodes)))



