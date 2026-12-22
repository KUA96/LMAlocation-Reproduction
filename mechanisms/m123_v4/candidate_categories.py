"""Category-specific evidence providers for offline unified candidate planning."""
from nltk import Tree

from .candidate_generation import Evidence, Hint, Scope
from .contracts import Structure
from .semantic_demonstrative import SemanticDemonstrativeRules

PHRASES = {"NP", "VP", "PP", "ADJP", "ADVP", "SBAR", "PRT", "QP", "UCP"}
MODIFIERS = {"PP", "SBAR", "ADVP", "ADJP"}
LINKS = {"prep", "pobj", "amod", "advmod", "relcl", "acl", "advcl", "mark",
         "cc", "conj", "compound", "xcomp", "ccomp", "aux", "auxpass", "aux:pass"}
ESCAPES = {"-LRB-":"(", "-RRB-":")", "-LSB-":"[", "-RSB-":"]", "-LCB-":"{", "-RCB-":"}",
           "``":'"', "''":'"'}


def phrase_records(text, sentences):
    """Read already archived Penn trees and map leaves to exact source positions."""
    out=[]
    for sentence in sentences:
        if not sentence.get("tree"):
            continue
        try:
            tree=Tree.fromstring(sentence["tree"])
            cursor=sentence["start"]
            end=sentence["end"]
            spans=[]
            for leaf in tree.leaves():
                while cursor<end and text[cursor].isspace():
                    cursor+=1
                form=leaf if text.startswith(leaf,cursor) else ESCAPES.get(leaf,leaf)
                if cursor+len(form)>end or not text.startswith(form,cursor):
                    raise ValueError("Archived tree leaf failed exact alignment")
                spans.append((cursor,cursor+len(form)))
                cursor+=len(form)
            if text[cursor:end].strip():
                raise ValueError("Unaligned sentence remainder")
            offset=0
            def visit(node):
                nonlocal offset
                first=offset
                children=[]
                for child in node:
                    if isinstance(child,Tree):
                        children.append(visit(child))
                    else:
                        offset+=1
                span=(spans[first][0],spans[offset-1][1])
                row=dict(label=node.label(),span=span,children=children)
                out.append(row)
                return dict(label=node.label(),span=span)
            visit(tree)
        except (ValueError,IndexError):
            continue
    return tuple(out)


def span(t):
    return t["start"],t["end"]


def encloses(a,b):
    return a[0]<=b[0]<b[1]<=a[1]


def overlaps(a,b):
    return a[0]<b[1] and b[0]<a[1]


def change_component(roots, target):
    for i, original in enumerate(roots):
        if target!=original and encloses(original,target):
            return roots[:i]+(target,)+roots[i+1:]
    return None


def right_or_left(text,roots,q):
    if q[1]<=roots[0][0] and not text[q[1]:roots[0][0]].strip():
        return "left"
    if q[0]>=roots[-1][1] and not text[roots[-1][1]:q[0]].strip():
        return "right"
    return None


def neighbor_scopes(options, missing=()):
    return {side:Scope(tuple(options.get(side,())),not missing,missing) for side in ("left","right")}


class RootOnly:
    contiguous_windows=True
    def subsets(self,text,roots,evidence):
        return Scope()

    def neighbors(self,text,roots,evidence):
        return {}

    def alternatives(self,text,roots,evidence):
        return Scope()


class Semantic(RootOnly):
    contiguous_windows=False
    def __init__(self):
        self.rules=SemanticDemonstrativeRules()

    def subsets(self,text,roots,evidence):
        source=Structure(text,"semantic",roots,evidence.tokens)
        units=self.rules.units(source)
        result=self.rules.subsets(source,units)
        return Scope(tuple(Hint(tuple(map(tuple,q)),"S-R2" if b.startswith("S-R2") else "S-R1",
                                dict(detail=b,diagnostics=units[1] if b.startswith("S-R2") else []))
                           for q,b in result.options),result.complete and bool(evidence.tokens),
                     () if evidence.tokens else ("semantic_dependency_archive_missing",))

    def neighbors(self,text,roots,evidence):
        source=Structure(text,"semantic",roots,evidence.tokens)
        units=self.rules.units(source)
        expansions=self.rules.expansions(source,units)
        result={}
        for q,b in expansions.options:
            added=tuple(s for s in q if s not in roots)
            if not added:continue
            side="left" if added[-1][1]<=roots[0][0] else "right" if added[0][0]>=roots[-1][1] else "internal"
            result.setdefault(side,[]).append(Hint(added,"S-R2",dict(detail=b,diagnostics=units[1])))
        # Existing local S-R2 can attach a disjoint unit between root components.
        # Preserve those candidates as extra associated windows, not a side label.
        missing=() if evidence.tokens else ("semantic_dependency_archive_missing",)
        scopes=neighbor_scopes(result,missing)
        if "internal" in result:
            scopes["internal"]=Scope(tuple(result["internal"]),expansions.complete,missing)
        return scopes


class Syntactic(RootOnly):
    def subsets(self,text,roots,evidence):
        proposals=[]
        def emit(q,code,reason):
            c=change_component(roots,q)
            if c:
                proposals.append(Hint(c,code,reason))
        for phrase in evidence.phrases:
            label,s,children=phrase["label"],phrase["span"],phrase["children"]
            if label in PHRASES:
                emit(s,"ST-R1",phrase)
                for pos,child in enumerate(children):
                    if child["label"] not in MODIFIERS or len(children)<2 or pos not in {0,len(children)-1}:
                        continue
                    core=children[1:] if pos==0 else children[:-1]
                    if any(c["label"] in {"CC","CONJP"} for c in core):
                        continue
                    if not any(encloses(root,s) for root in roots):
                        continue
                    emit((core[0]["span"][0],core[-1]["span"][1]),"ST-R2",dict(parent=phrase,removed=child))
            for i,child in enumerate(children):
                if i+1>=len(children):
                    continue
                right=children[i+1]
                if child["label"] in {"CONJP","CC"} and right["label"] in PHRASES:
                    emit((child["span"][0],right["span"][1]),"ST-R3",dict(connector=child,unit=right))
                    if i and children[i-1]["label"]==right["label"]:
                        emit((children[i-1]["span"][0],right["span"][1]),"ST-R4",
                             dict(left=children[i-1],connector=child,right=right))
                if label=="SBAR" and child["label"] in {"IN","WHNP","WHADVP"} and right["label"]=="S":
                    emit((child["span"][0],right["span"][1]),"ST-R3",dict(connector=child,unit=right))
        # A coordinator plus a dependent's complete constituent, anchored by a parsed conjunct.
        by={t["index"]:t for t in evidence.tokens}
        for t in evidence.tokens:
            head=by.get(t["head"])
            if t["dependency"]!="conj" or not head:
                continue
            between=[c for c in evidence.tokens if c["dependency"]=="cc" and c["head"] in {t["index"],head["index"]}
                     and head["end"]<=c["start"]<t["start"]]
            for coord in between:
                choices=[p for p in evidence.phrases if p["label"] in PHRASES and p["span"][0]>=coord["end"]
                         and encloses(p["span"],span(t))]
                if choices:
                    unit=min(choices,key=lambda p:p["span"][1]-p["span"][0])
                    emit((coord["start"],unit["span"][1]),"ST-R4",dict(cc=coord,conj=t,head=head,phrase=unit))
        missing=tuple(k for k,v in (("constituency_missing",evidence.phrases),("coordination_dependencies_missing",evidence.tokens)) if not v)
        return Scope(tuple(proposals),not missing,missing)

    def neighbors(self,text,roots,evidence):
        missing=tuple(k for k,v in (("extension_constituency_missing",evidence.phrases),
                                    ("extension_dependencies_missing",evidence.tokens)) if not v)
        if missing:
            return neighbor_scopes({},missing)
        options={}
        original={t["index"] for t in evidence.tokens if any(overlaps(root,span(t)) for root in roots)}
        by={t["index"]:t for t in evidence.tokens}
        for t in evidence.tokens:
            if t["index"] in original:
                continue
            direct=[x for x in original if ((t["head"]==x and t["dependency"] in LINKS)
                  or (by[x]["head"]==t["index"] and by[x]["dependency"] in LINKS))]
            if not direct or not right_or_left(text,roots,span(t)):
                continue
            for phrase in evidence.phrases:
                q=phrase["span"]
                if phrase["label"] not in PHRASES or not encloses(q,span(t)):
                    continue
                side=right_or_left(text,roots,q)
                if side:
                    options.setdefault(side,[]).append(Hint((q,),"ST-E1",dict(node=t,linked_tokens=sorted(direct),phrase=phrase)))
        # Multiple containing phrases for one node are structural alternatives,
        # resolved by selecting the smallest complete adjacent phrase per side.
        for side, rows in options.items():
            size=min(h.coordinates[0][1]-h.coordinates[0][0] for h in rows)
            options[side]=[h for h in rows if h.coordinates[0][1]-h.coordinates[0][0]==size]
        return neighbor_scopes(options)


class Grammatical(RootOnly):
    def chains(self,evidence):
        for phrase in evidence.phrases:
            children=phrase["children"]
            if phrase["label"]!="VP" or len(children)<2:
                continue
            aux,core=children[:2]
            # An archived MD governing an embedded VP establishes the
            # outer layer. Have/be/do can carry core aspect, voice or focus.
            if aux["label"]=="MD" and core["label"]=="VP":
                yield aux["span"],core["span"],phrase

    def subsets(self,text,roots,evidence):
        options=[]
        for aux,core,phrase in self.chains(evidence):
            for root in roots:
                if root[0]==aux[0] and core[0]<root[1]<=core[1]:
                    token_ends={p["span"][1] for p in evidence.phrases
                                if not p["children"] and p["label"] in {"VB","VBD","VBG","VBN","VBP","VBZ"}}
                    if root[1] in token_ends or root[1]==core[1]:
                        q=change_component(roots,(core[0],root[1]))
                        if q:
                            options.append(Hint(q,"SY-R1",dict(aux=aux,core=core,tree=phrase)))
        missing=() if evidence.phrases else ("auxiliary_chain_unavailable",)
        return Scope(tuple(options),not missing,missing)

    def neighbors(self,text,roots,evidence):
        options={}
        for aux,core,phrase in self.chains(evidence):
            if not any(r[0]==core[0] and encloses(core,r) for r in roots):
                continue
            side=right_or_left(text,roots,aux)
            if side:
                options.setdefault(side,[]).append(Hint((aux,),"SY-E1",dict(core=core,tree=phrase)))
        return neighbor_scopes(options,() if evidence.phrases else ("auxiliary_chain_unavailable",))


class LanguageError(RootOnly):
    def findings(self,text,evidence):
        facts=(evidence.independent or {}).get("error_evidence",{})
        for finding in facts.get("rules",[]):
            if finding.get("kind")=="agreement" and finding.get("rule") in {
                "plural_subject_singular_present","plural_quantifier_singular_noun"
            }:
                q=(finding["char_start"],finding["char_end"])
                if text[q[0]:q[1]]==finding["text"] and any(span(t)==q for t in evidence.tokens):
                    yield "LE-R2",q,dict(anchored_rule=finding)
        for item in facts.get("language_tool",{}).get("matches",[]):
            if item.get("category")!="COLLOCATIONS":
                continue
            q=item["char_start"],item["char_end"]
            if text[q[0]:q[1]]!=item.get("text"):
                continue
            members=[t for t in evidence.tokens if encloses(q,span(t))]
            indices={t["index"] for t in members}
            if (len(members)>1 and members[0]["start"]==q[0] and members[-1]["end"]==q[1]
                    and any(t["head"] in indices and t["head"]!=t["index"] for t in members)):
                yield "LE-R1",q,dict(tool_hint=item,linked_tokens=members)

    def subsets(self,text,roots,evidence):
        result=[]
        for code,q,basis in self.findings(text,evidence):
            c=change_component(roots,q)
            if c:
                result.append(Hint(c,code,basis))
        facts=(evidence.independent or {}).get("error_evidence",{})
        missing=() if evidence.tokens and facts else ("local_error_evidence_missing",)
        if facts and not tuple(self.findings(text,evidence)):
            missing+=("no_confirmed_collocation_or_morphological_anchor",)
        return Scope(tuple(result),not missing,missing)

    def neighbors(self,text,roots,evidence):
        options={}
        selected={t["index"] for t in evidence.tokens if any(overlaps(r,span(t)) for r in roots)}
        for code,q,basis in self.findings(text,evidence):
            left,right=q
            for t in evidence.tokens:
                if not encloses(q,span(t)):
                    continue
                edge=t["head"] in selected or any(x["index"] in selected and x["head"]==t["index"] for x in evidence.tokens)
                if edge and (side:=right_or_left(text,roots,q)):
                    options.setdefault(side,[]).append(Hint(((left,right),),code+"-E",dict(basis,edge=t)))
        missing=() if evidence.tokens and (evidence.independent or {}).get("error_evidence") else ("local_error_evidence_missing",)
        return neighbor_scopes(options,missing)


class Pragmatic(RootOnly):
    def alternatives(self,text,roots,evidence):
        independent=evidence.independent or {}
        mentions=independent.get("pronouns",[])
        selection=independent.get("reference_selection",{})
        fields=evidence.agent_fields or {}
        if independent.get("uncertainty_type","").casefold()!="reference":
            return Scope(complete=bool(independent),missing=() if independent else ("reference_inspector_missing",))
        matching=[m for m in mentions if m.get("token_start")==selection.get("token_index")]
        if len(matching)!=1:
            return Scope(complete=False,missing=("reference_mention_unconfirmed",))
        focus=matching[0]
        q=focus["char_start"],focus["char_end"]
        claimed=selection.get("declared",{}).get("Reference Term","")
        block=fields.get("Possible Contexts","")
        reason=fields.get("Reason Analysis","")
        if (focus.get("morphology",{}).get("PronType")=="Rel" or
                text[q[0]:q[1]]!=focus["text"] or focus["text"].casefold()!=claimed.casefold()
                or not focus.get("nominal_candidates") or not block.strip() or not reason.strip()):
            return Scope(complete=False,missing=("reference_relation_or_agent_context_unconfirmed",))
        if q in roots:
            return Scope()
        candidates=focus["nominal_candidates"]
        named=[a for a in candidates if a["text"].casefold() in (block+" "+reason).casefold()
               or (a.get("head") and a["head"].casefold() in (block+" "+reason).casefold().split())]
        readings=independent.get("readings",[])
        linked=any(x.get("candidate") or x.get("target_map") for x in readings)
        # Existing Inspector selection binds the pronoun to the same Agent
        # Reference Term; additional archived antecedent evidence is required.
        if not named and not linked:
            return Scope(complete=False,missing=("antecedent_not_linked_to_agent_readings",))
        return Scope((Hint((q,),"PR-E1",dict(reference=focus,selection=selection,matched_antecedents=named,
                                            linked_readings=linked,agent_reference_reason=reason)),))


CATEGORIES={"lexical":RootOnly,"syntactic":Syntactic,"semantic":Semantic,
            "pragmatic":Pragmatic,"syntax":Grammatical,"language_error":LanguageError}


def category_rules(category):
    return CATEGORIES[category]()


