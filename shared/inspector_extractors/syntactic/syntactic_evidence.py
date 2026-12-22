"""Independent checks for source-aligned syntactic reading hypotheses."""
from functools import lru_cache
import shutil
import tempfile
from unittest.mock import patch
from importlib.metadata import version
from itertools import combinations
from .pd import plausible_if, distinct_if
import os
from pathlib import Path
import re

from mechanisms.mechanism_1.interpretation_validation import DIMENSION_STATES, normalize

READING_LABEL = re.compile(
    r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?(?:解析路径|(?:Parse(?: Path)?|Reading)\s+)"
    r"[ \t]*([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M,
)
QUOTES = re.compile(r'''"([^"\n]+)"|“([^”\n]+)”|(?<!\w)'([^'\n]+)'|‘([^’\n]+)’|【([^】\n]+)】''')
ATTACH = re.compile(
    r"\b(?:attach(?:es|ed|ment)?\s+to|modif(?:y|ies|ying))\s+|(?:附着|附加|依附|挂接)(?:在|到|于)?\s*|修饰\s*", re.I
)
CLAUSE = re.compile(r"independent clauses?|finite clauses?|独立(?:的)?(?:子句|分句|从句)|独立存在的子句", re.I)
CONNECT = re.compile(r"\b(?:connects?|coordinates?|joins?|links?)\b|连接|并列", re.I)
NOMINAL = {"NOUN", "PROPN", "PRON"}
VERBAL = {"VERB", "AUX"}


@lru_cache(maxsize=2)
def constituency_parser(model):
    from benepar.integrations.spacy_plugin import BeneparComponent

    with tempfile.TemporaryDirectory(prefix="lma-benepar-") as directory:
        staged = Path(directory) / "model"
        if not str(staged).isascii():
            raise ValueError("An ASCII temporary path is required for local SentencePiece")
        shutil.copytree(model, staged)
        with patch.dict("os.environ", {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                       "HF_HOME": str(Path(directory) / "hf")}):
            return BeneparComponent(str(staged), disable_tagger=True)


def local_constituency(doc):
    root = Path(__file__).resolve().parents[3]
    default = root / "resources/nltk_data/models/benepar_en3"
    model = Path(os.environ.get("LMA_BENEPAR_MODEL", str(default)))
    details = {"source": "benepar", "model": model.name, "path": str(model)}
    if not all((model / name).is_file() for name in ("config.json", "benepar_model.bin")):
        return dict(details, status="unavailable", reason="Local model files absent.")
    try:
        details["version"] = version("benepar")
        parsed = constituency_parser(str(model))(doc)
        trees = [sent._.parse_string for sent in parsed.sents]
        nodes = [
            {"labels": list(s._.labels), "span": coordinates(s), "text": s.text,
             "children": [coordinates(child) for child in s._.children],
             "coordination": any(child.root.pos_ == "CCONJ" for child in s._.children)}
            for sentence in parsed.sents for s in sentence._.constituents if s._.labels
        ]
        return dict(details, status="available", trees=trees, constituents=nodes,
                    scope="single preferred parse")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return dict(details, status="unavailable", reason=f"{type(exc).__name__}: {exc}")


def coordinates(span):
    return {"char_start": span.start_char, "char_end": span.end_char,
            "token_start": span.start, "token_end": span.end}


def map_source(doc, phrase):
    spans = []
    for match in re.finditer(r"(?<!\w)" + re.escape(phrase.strip()) + r"(?!\w)", doc.text, re.I):
        span = doc.char_span(*match.span(), alignment_mode="strict")
        if span is not None:
            spans.append(span)
    return spans


def aggregate(values):
    return False if False in values else True if values and all(v is True for v in values) else None


def clause_shape(span):
    verbs = [t.text for t in span if t.pos_ in VERBAL]
    subjects = [t.text for t in span if t.dep_ in {"nsubj", "nsubjpass", "csubj"}]
    return {"verb_tokens": verbs, "subject_tokens": subjects}


def preferred_coordinations(doc):
    for right in doc:
        if right.dep_ != "conj":
            continue
        left = right.head
        markers = [cc for cc in (*left.children, *right.children)
                   if cc.dep_ == "cc" and left.i < cc.i < right.i]
        for cc in markers:
            yield left, cc, right


def reading_structure(doc, text):
    # Quotes asserted as structural spans are verified literally. Explicitly
    # labeled paraphrase material is retained in the reading but excluded here.
    structural = re.split(r"(?:^|[.;。；\n])\s*(?:paraphrase|meaning|语义转述|意译)\s*[:：]", text, maxsplit=1, flags=re.I)[0]
    mentions, annotations = [], []
    for hit in QUOTES.finditer(structural):
        quote = next(g for g in hit.groups() if g is not None)
        prefix = structural[:hit.start()]
        explicit = re.search(r"(?:原文|原句|source text|verbatim)\s*[:：]?\s*$", prefix, re.I)
        is_label = re.fullmatch(r"(?:NP|VP|PP|ADVP|S|SBAR)(?:\s+node)?", quote)
        translated = re.search(r"[\u3400-\u9fff]", quote) and not re.search(r"[\u3400-\u9fff]", doc.text)
        if not explicit and (translated or is_label) and not map_source(doc, quote):
            annotations.append({"text": quote, "role": "structure_label" if is_label else "explanation"})
        else:
            mentions.append((hit.start(), hit.end(), quote))
    metadata = {"non_source_annotations": annotations}
    sources = {}
    for _, _, quote in mentions:
        # Brackets may mark constituents. Every enclosed word must still
        # survive alignment, including words in optional-looking brackets.
        unmarked = re.sub(r"[\[\]]", "", quote).strip()
        sources[quote] = map_source(doc, quote)
        if not sources[quote]:
            sources[quote] = map_source(doc, unmarked) or map_source(doc, unmarked.rstrip(".,;:!?"))
    attached = ATTACH.search(structural)
    if attached:
        before = [q for _, end, q in mentions if end <= attached.start()]
        after = [q for start, _, q in mentions if start >= attached.end()]
        if before and after:
            alternatives = len(set(before)) != 1 or len(set(after)) != 1 or bool(
                re.search(r"或|也可|\bor\b", QUOTES.sub("", structural[attached.end():]), re.I))
            return dict(metadata, kind="attachment", constituent=before[0] if len(set(before)) == 1 else None,
                        attachment_target=None if alternatives else after[0],
                        target_mentions=after, ambiguous=alternatives), sources
        free = re.search(r"^\s*(.+?)\s+(?:attaches|attached|modifies)\s+(?:to\s+)?(.+?)\s*[.;]?$",
                         structural, re.I)
        if free:
            alternative = bool(re.search(r"\bor\b|或", free[2], re.I))
            candidate = dict(metadata, kind="attachment", constituent=free[1], ambiguous=alternative,
                             attachment_target=None if alternative else free[2])
            # Unquoted names are structural descriptions, not claimed quotations.
            return candidate, sources
    if CLAUSE.search(structural) and CONNECT.search(structural):
        return dict(metadata, kind="clause_coordination"), sources
    if CONNECT.search(structural) or re.search(r"并列项|并列宾语|并列成分", structural):
        return dict(metadata, kind="coordination"), sources
    return dict(metadata, kind="unresolved"), sources


def instrumental_with(doc, part, subject):
    """License both readings in a narrow perception + direct object + tool frame."""
    if part[0].lower_ != "with":
        return None
    tool = next((t for t in part if t.dep_ == "pobj" and t.head == part[0]), None)
    if tool is None or tool.lemma_.casefold() not in {"telescope", "binoculars", "microscope", "camera"}:
        return None
    for obj in doc:
        verb = obj.head
        if (obj.dep_ in {"dobj", "obj"} and obj.pos_ in NOMINAL and
            verb.lemma_.casefold() in {"see", "observe", "inspect", "view", "watch"} and
            verb.i < obj.i < part.start and part.root.head in {verb, obj}):
            if subject == verb:
                return "perception_event_instrument"
            if subject == obj:
                return "observed_object_has_or_carries_instrument"
    return None


@lru_cache(maxsize=64)
def verb_frames(lemma):
    """Log attested lexical frames without treating the list as exhaustive."""
    try:
        import nltk
        from nltk.corpus import wordnet

        local = Path(__file__).resolve().parents[3] / "resources/nltk_data"
        if str(local) not in nltk.data.path:
            nltk.data.path.insert(0, str(local))
        entries = [
            {"sense": sense.name(), "gloss": sense.definition(), "examples": sense.examples(),
             "frames": candidate.frame_strings()}
            for sense in wordnet.synsets(lemma, pos="v") for candidate in sense.lemmas()
            if candidate.name() == lemma
        ]
        return {"source": "Princeton WordNet", "version": wordnet.get_version(),
                "lemma": lemma, "status": "hit" if entries else "no_hit", "entries": entries}
    except (ImportError, LookupError, OSError) as exc:
        return {"source": "Princeton WordNet", "lemma": lemma,
                "status": "unavailable", "reason": type(exc).__name__}


def check_attachment(doc, structure, syntax):
    if structure.get("ambiguous"):
        return None, None, None, ["Multiple or underspecified attachment targets; no preferred target assumed."]
    part = map_source(doc, structure["constituent"])
    target = map_source(doc, structure["attachment_target"])
    if len(part) != 1 or len(target) != 1:
        return None, None, None, ["Cannot uniquely align both attachment constituents."]
    part, target = part[0], target[0]
    pp = part[0].pos_ == "ADP" and part[0].tag_ in {"IN", "TO"}
    subject = target.root
    part_type = "PP" if pp else "ADVP" if part.root.pos_ == "ADV" else None
    parent_type = "NP" if subject.pos_ in NOMINAL else "VP" if subject.pos_ in VERBAL else None
    relation = f"{part_type} → {parent_type}" if part_type and parent_type else None
    preferred = part.root.head == subject and not (target.start <= part.start < target.end)
    tree_support = [node for node in syntax.get("constituents", [])
                    if node["span"] == coordinates(part) and part_type in node["labels"]]
    tree_parents = [node for node in syntax.get("constituents", [])
                    if coordinates(part) in node["children"]]
    structure.update(attachment_relation=relation, phrase_structure={
        "constituent_type": part_type, "parent_type": parent_type, "constituent": coordinates(part),
        "attachment_target": coordinates(target), "target_head": subject.text,
        "preferred_dependency_edge": preferred, "preferred_constituents": tree_support,
        "preferred_tree_parents": tree_parents,
    })
    ground = True if relation else None
    if not relation:
        return None, ground, None, ["Attachment recognized, but this structural type lacks an independent rule."]
    if pp and not any(t.pos_ in NOMINAL for t in part[1:]):
        return None, ground, None, ["PP nominal complement could not be independently identified."]
    if parent_type == "VP":
        structure["phrase_structure"]["verb_valency"] = verb_frames(subject.lemma_.casefold())
    if pp and parent_type == "VP" and part[0].lower_ == "of" and not preferred:
        return None, ground, None, [
            f"No positive valency or adjunct evidence for {subject.lemma_} + of-PP in this construction.",
            "A preferred parse cannot rule out all alternative verbal attachments.",
        ]
    # Independent witnesses for V [object] [PP] versus V [object PP].
    # The tree and the dependency edge can license different readings.
    if (pp and tree_support and part[0].lower_ == "with" and part.root.dep_ == "prep"
            and any(t.dep_ == "pobj" and t.head == part.root for t in part)):
        obj = part.root.head
        verb = obj.head
        if (obj.dep_ in {"dobj", "obj"} and verb.pos_ == "VERB"
                and verb.i < obj.i < part.start and subject in (verb, obj)
                and not any(t.dep_ in {"cc", "conj"} for t in doc[verb.i:part.end])
                and any("VP" in node["labels"] and node["span"]["token_start"] == verb.i
                        and any(ch["token_start"] <= obj.i < ch["token_end"] for ch in node["children"])
                        for node in tree_parents)):
            structure["pp_frame"] = dict(verb=coordinates(doc[verb.i:verb.i+1]),
                                         object=coordinates(doc[obj.i:obj.i+1]), pp=coordinates(part))
            structure["attachment_basis"] = "VP child" if subject == verb else "nominal dependency"
    role = instrumental_with(doc, part, subject) if pp else None
    if role:
        structure["interpretation_relation"] = role
        key = ("attachment", part.start, part.end, subject.i, parent_type, target.start, target.end)
        return True, ground, key, ["Licensed by the narrow perception/direct-object/tool frame."]
    if "pp_frame" in structure:
        key = ("attachment", part.start, part.end, subject.i, parent_type, target.start, target.end)
        return True, ground, key, ["Aligned PP with direct object and verb: " + structure["attachment_basis"]]
    if preferred and (syntax["status"] != "available" or (
        tree_support and any(parent_type in node["labels"] for node in tree_parents)
    )):
        key = ("attachment", part.start, part.end, subject.i, parent_type, target.start, target.end)
        return True, ground, key, ["Source-aligned structural relation agrees with the preferred dependency edge."]
    return None, ground, None, ["Alternative attachment has no corroborating rule or parser evidence."]


def check_coordination(doc, structure, sources, text):
    options = list(preferred_coordinations(doc))
    markers = [t for t in doc if t.pos_ == "CCONJ"]
    if len(markers) > 1:
        anchored = {t.i for spans in sources.values() if len(spans) == 1
                    for t in spans[0] if t.pos_ == "CCONJ"}
        if len(anchored) != 1:
            return None, None, None, ["Multiple coordinators without a unique source anchor."]
        options = [(l,c,r) for l,c,r in options if c.i in anchored]
    if len(options) > 1:
        claims = [s for spans in sources.values() for s in spans]
        options = [(l, c, r) for l, c, r in options
                   if any(s.start <= c.i < s.end for s in claims)]
    if len(options) != 1:
        return None, None, None, ["Could not resolve a unique source coordination."]
    left, cc, right = options[0]
    left_part = doc[left.left_edge.i:cc.i]
    right_part = doc[right.left_edge.i:right.right_edge.i+1]
    # Keep a trailing nominal PP in the surface right segment when inspecting
    # the alleged clause; its attachment can still be shared or underspecified.
    following = doc[right_part.end:next((t.i for t in doc[right_part.end:] if t.is_punct or t.pos_ == "CCONJ"), len(doc))]
    if (len(following) and following[0].pos_ == "ADP"
            and not any(t.pos_ in VERBAL for t in following)):
        right_part = doc[right_part.start:following.end]
    clause = structure["kind"] == "clause_coordination"
    # Keep the asserted scope separate from the parser's preferred conjuncts.
    spans = [s for group in sources.values() for s in group]
    lhs = {(s.start,s.end) for s in spans if s.end == cc.i}
    rhs = {(max(s.start,cc.i+1),s.end) for s in spans
           if s.start in (cc.i,cc.i+1) and s.end > cc.i+1}
    if len(lhs) > 1 or len(rhs) > 1:
        return None, None, None, ["Multiple competing conjunct spans."]
    complete = bool(lhs and rhs and not clause)
    structure["complete_relation"] = complete
    if complete:
        claimed_left = doc[slice(*next(iter(lhs)))]
        claimed_right = doc[slice(*next(iter(rhs)))]
        parent = claimed_left.root.head
        structure["claimed_coordination"] = {
            "left": coordinates(claimed_left), "right": coordinates(claimed_right),
            "group": coordinates(doc[claimed_left.start:claimed_right.end]),
            "level_head": claimed_left.root.text,
            "governor": coordinates(doc[parent.i:parent.i+1]), "target": parent.text}
        if claimed_left != left_part or claimed_right != right_part:
            structure.update(attachment_target=parent.text, constituent=claimed_right.text,
                             phrase_structure=structure["claimed_coordination"])
            return None, None, None, ["Claimed conjunct scope differs from preferred parse; alternative unverified."]
    part_types = [t.pos_ for t in (left, right)]
    parallel = all(p in NOMINAL for p in part_types) or all(p in VERBAL for p in part_types)
    group = "NP" if all(p in NOMINAL for p in part_types) else "VP" if parallel else None
    structure.update(constituent=right_part.text, attachment_target=left.head.text,
                     attachment_relation="S ↔ S" if clause else f"{group} ↔ {group}" if group else None,
                     phrase_structure={"coordinator": coordinates(doc[cc.i:cc.i+1]),
                         "left": {"text": left_part.text, "span": coordinates(left_part),
                                  "clause_shape": clause_shape(doc[:cc.i])},
                         "right": {"text": right_part.text, "span": coordinates(right_part),
                                   "clause_shape": clause_shape(right_part)},
                         "heads": [left.text, right.text], "head_pos": part_types})
    if clause and group == "NP" and not clause_shape(right_part)["verb_tokens"]:
        return False, True, None, [
            "The alleged right independent clause is a nominal conjunct without a predicate.",
            "The source has one selecting predicate and coordinated noun phrases; no independent-clause ellipsis is identified.",
        ]
    if clause or not group:
        return None, True, None, ["This alternative clause structure or ellipsis could not be verified."]
    if not any(s.start <= cc.i < s.end or s.start <= right.i < s.end
               for spans in sources.values() for s in spans):
        return None, None, None, ["Reading does not explicitly anchor the relevant coordinator or right conjunct."]
    if group == "VP":
        trailing = [t for t in right.children if t.dep_ in {"prep", "advmod", "advcl", "oprd"} and t.i > right.i]
        clarified = any(any(s.start <= child.i < s.end and s.start <= right.i for spans in sources.values()
                            for s in spans) for child in trailing)
        structure["phrase_structure"]["modifier_scope"] = (
            "right_conjunct_claim" if clarified else "underspecified" if trailing else "none"
        )
        if trailing and not clarified:
            return True, True, None, [
                "Shared-subject predicate coordination is licensed; the reading does not fix trailing modifier scope."
            ]
    key = ("coordination", group, left_part.start, left.i, cc.i, right.i, right_part.end, left.head.i) if complete else None
    return True, True, key, ["Parallel source conjuncts align with the selecting frame."]


def compare(left, right, left_key, right_key, *_legacy):
    a, b = (row["structured_parse"] for row in (left, right))
    same = left_key is not None and left_key == right_key
    roles = [a.get("interpretation_relation"), b.get("interpretation_relation")]
    opposite_roles = set(roles) == {
        "perception_event_instrument", "observed_object_has_or_carries_instrument",
    }
    same_part = bool(left_key and right_key and left_key[:3] == right_key[:3])
    if opposite_roles and same_part:
        distinct, reason = True, "The same PP changes from a perception-event instrument to an observed entity modifier."
    elif (same_part and a.get("pp_frame") and a["pp_frame"] == b.get("pp_frame")
          and {a.get("attachment_basis"),b.get("attachment_basis")} == {"VP child","nominal dependency"}):
        distinct, reason = True, "The same PP modifies the event versus its direct object."
    elif same and all(s.get("complete_relation") for s in (a,b)):
        distinct, reason = False, "Canonical source relations coincide."
    elif (same and all(s.get("kind") == "attachment" and s.get("phrase_structure")
                                    for s in (a,b))
          and normalize(left["original_text"]) == normalize(right["original_text"])):
        distinct, reason = False, "Both source-licensed readings make the same normalized structural claim."
    else:
        distinct, reason = None, (
            "Missing comparable source relations." if not (left_key and right_key) else
            "Current evidence does not establish two distinct source-licensed interpretations."
        )
    distinct = distinct_if(bool(left_key and right_key), same_part, distinct is True, distinct is False)
    comparison = {}
    if "graph" in a and "graph" in b:
        from .syntax_graph import contrast
        distinct, comparison = contrast(a,b)
        if left_key and right_key and left_key[0] == right_key[0] == "attachment" and not same_part:
            distinct = None
            comparison.update(reason="Conflicting modifier source keys",semantic_state="unknown")
        elif left_key and right_key and left_key[0] != right_key[0]:
            distinct = None
            comparison.update(reason="Incompatible source keys",semantic_state="unknown")
        reason = comparison['reason']
        roles = comparison['semantics']
    return distinct, {
        "graph_comparison": comparison,
        "reading_pair": [left["reading_id"], right["reading_id"]],
        "tree_difference": {"candidate_phrase_structures": [a["phrase_structure"], b["phrase_structure"]],
                            "full_candidate_trees_available": False},
        "attachment_difference": {"relations": [a["attachment_relation"], b["attachment_relation"]],
                                  "targets": [a["attachment_target"], b["attachment_target"]]},
        "structural_difference": comparison.get("structure_changed") if comparison else (None if left_key is None or right_key is None else left_key != right_key),
        "interpretation_difference": roles if distinct is True else False if distinct is False else None,
        "distinctness": DIMENSION_STATES[distinct], "evidence": reason,
    }


def inspect_syntactic(requirement, parsed, items, evidence, parser):
    detail = evidence.setdefault("independent", {})
    trigger = parsed.get("Minimal Trigger Span", "").strip().strip('"“”')
    detail.update(trigger_span=trigger, readings=[], pairwise_distinctness=[])
    ps, keys = [], []
    doc = None
    syntax = {"status": "not_run", "source": "benepar"}
    try:
        nlp = parser()
        doc = nlp(requirement)
        detail["dependencies"] = [
            {"text": t.text, "index": t.i, "char_start": t.idx, "char_end": t.idx + len(t),
             "pos": t.pos_, "head": t.head.i, "dependency": t.dep_} for t in doc
        ]
        detail["parser"] = {"source": "spaCy", "version": version("spacy"),
                            "model_version": nlp.meta["version"], "scope": "single preferred parse"}
        syntax = local_constituency(doc)
    except (ImportError, OSError, ValueError) as exc:
        detail["resource_error"] = f"{type(exc).__name__}: {exc}"
    detail["constituency"] = syntax
    if doc is not None:
        spans = map_source(doc, trigger) if trigger else []
        if len(spans) == 1:
            span = spans[0]
            detail["trigger_coordinates"] = coordinates(span)
            # Existence of the model span is grounding evidence, not a
            # demonstration that these words are all required for the contrast.
            evidence["anchors"] = [{"text": span.text, "start": span.start_char,
                                    "end": span.end_char, "role": "context"}]
    for i, item in enumerate(items, 1):
        text = item["text"]
        structure = {"kind": "unresolved"} if doc is None else None
        sources = {}
        p = g = key = None
        notes = ["Source parse unavailable."]
        if doc is not None:
            structure, sources = reading_structure(doc, text)
            if structure["kind"] == "attachment":
                p, g, key, notes = check_attachment(doc, structure, syntax)
            elif structure["kind"] in {"coordination", "clause_coordination"}:
                p, g, key, notes = check_coordination(doc, structure, sources, text)
            else:
                notes = ["No supported structural assertion extracted from this description."]
            absent = [q for q, spans in sources.items() if not spans and
                      not re.search(r"(?<!\w)" + re.escape(q.strip()) + r"(?!\w)", requirement, re.I)]
            unaligned = [q for q, spans in sources.items() if not spans and q not in absent]
            if unaligned and g is True:
                g = None
                notes.append("Quotation found but not aligned to source token boundaries: " + ", ".join(unaligned))
            if absent:
                g = False
                if p is True and structure["kind"] == "coordination":
                    p = None
                    notes.append("A source coordination exists, but cannot certify the reading's absent argument.")
                notes.append("Claimed source quotation absent: " + ", ".join(absent))
        for field in ("constituent", "attachment_target", "attachment_relation", "phrase_structure"):
            structure.setdefault(field, None)
        local = p
        p = plausible_if(g is True, structure.get("phrase_structure"), p is True,
                         refuted=p is False, unresolved=structure.get("ambiguous") or
                         (structure.get("phrase_structure") or {}).get("modifier_scope") == "underspecified")
        refs = [{"quotation": q, "coordinates": [coordinates(s) for s in spans]}
                for q, spans in sources.items()]
        structure.update(structural_conflict_node=parsed.get("Structural Conflict Node"),
                         interpretation=text, source_evidence=refs)
        if doc is not None:
            from .syntax_graph import audit
            p, notes = audit(doc,text,trigger,syntax,structure,sources,local,i)
        row = {"reading_id": f"E{i}", "original_text": text, "structured_parse": structure,
               "plausibility": DIMENSION_STATES[p],
               "evidence": refs, "diagnostics": notes}
        detail["readings"].append(row)
        item.setdefault("reading_evidence", {})["syntactic_verification"] = row
        ps.append(p)
        keys.append(key)
    ds = []
    for i, j in combinations(range(len(items)), 2):
        distinct, pair = compare(detail["readings"][i], detail["readings"][j], keys[i], keys[j])
        ds.append(distinct)
        detail["pairwise_distinctness"].append(pair)
    evidence["checks"].update(plausibility=aggregate(ps), distinctness=aggregate(ds))
    from .pd import finish
    finish(evidence)
