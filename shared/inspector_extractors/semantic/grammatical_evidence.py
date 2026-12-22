"""Grammatical pattern evidence grounded in source tokens and typed rules."""
import re
from importlib.metadata import version
from itertools import combinations
from .pd import plausible_if, distinct_if

from mechanisms.mechanism_1.interpretation_validation import DIMENSION_STATES, normalize
from mechanisms.mechanism_1.syntactic_evidence import coordinates, local_constituency, map_source, preferred_coordinations

PATTERN = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Pattern\s+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M)
SIDE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?(Grouping(?:/Mapping)?|Mapping|Agent|Completion|Subtype|Source Quote)\s+([A-Z]+|\d+)(?:\*\*)?\s*[:：](?:\*\*)?\s*(.+)$", re.I)
TYPES = {"passive-agency", "modifier-target", "noun-compound-boundary", "phrase-boundary", "ellipsis-completion", "other"}
PATIENT = {"nsubjpass", "nsubj:pass", "csubjpass", "csubj:pass"}
PASSIVE = {"auxpass", "aux:pass"}
NOMINAL = {"NOUN", "PROPN", "PRON"}
SUBORDINATORS = {"when", "if", "unless", "before", "after", "while"}


def extract_items(parsed):
    content = parsed.get("Pattern Readings", "")
    matches = list(PATTERN.finditer(content))
    fields = {}
    for name, text in parsed.items():
        if not isinstance(text, str) or not text:
            continue
        for line in [f"{name}: {text.splitlines()[0]}", *text.splitlines()]:
            found = SIDE.match(line)
            if found:
                field, label, value = found.groups()
                bucket = fields.setdefault(label.upper(), {}).setdefault(field.casefold(), [])
                if value.strip() not in bucket:
                    bucket.append(value.strip())
    items = []
    for i, match in enumerate(matches):
        label = match[1].upper()
        end = matches[i+1].start() if i+1 < len(matches) else len(content)
        body = "\n".join(line for line in content[match.end():end].splitlines() if not SIDE.match(line)).strip()
        items.append({"text": body, "reading_evidence": {"label": label, "fields": fields.get(label, {})}})
    return items


def span_record(span):
    return {"text": span.text, **coordinates(span)}


def unit(token):
    return span_record(token.doc[token.i:token.i+1])


def subtree(token):
    return token.doc[token.left_edge.i:token.right_edge.i+1]


def passive_structures(doc):
    result = []
    for verb in doc:
        aux = sorted((t for t in verb.children if t.dep_ in PASSIVE | {"aux"}), key=lambda t: t.i)
        patients = [t for t in verb.children if t.dep_ in PATIENT]
        if not any(t.dep_ in PASSIVE and t.lemma_ == "be" for t in aux):
            continue
        agents = [t for t in verb.children if t.dep_ in {"agent", "obl:agent"}]
        result.append({
            "verb": verb, "patient_tokens": patients, "agent_tokens": agents,
            "record": {
                "predicate": unit(verb), "predicate_chain": span_record(doc[aux[0].i:verb.i+1]),
                "auxiliaries": [unit(t) for t in aux],
                "past_participle": unit(verb) if verb.tag_ == "VBN" else None,
                "patients": [span_record(subtree(t)) for t in patients],
                "agents": [span_record(subtree(t)) for t in agents], "agent_omitted": not agents,
                "aspect": "progressive" if any(t.lower_ == "being" for t in aux) else "other",
                "structure_supported": bool(patients and verb.tag_ == "VBN"),
            },
        })
    return result


def comparable(text):
    return re.sub(r"^(?:(?:automatically )?by |the |an? )+", "", normalize(text))


def candidate_agent(value, passive, context):
    candidate = comparable(value)
    if not candidate or candidate in {"someone", "somebody", "unspecified", "unknown", "whom"}:
        return {"claim": value, "kind": "unknown_agent"}
    for agent in passive["agent_tokens"]:
        if candidate == comparable(subtree(agent).text):
            return {"claim": value, "kind": "explicit_agent", "source": "requirement", "span": span_record(subtree(agent))}
    if context is not None:
        def patient_key(node):
            return tuple(t.lemma_.casefold() for t in subtree(node) if t.pos_ in {"NOUN", "PROPN", "ADJ"})
        patients = {patient_key(t) for t in passive["patient_tokens"]}
        for verb in context:
            if verb.lemma_ != passive["verb"].lemma_:
                continue
            if any(patient_key(obj) in patients for obj in verb.children if obj.dep_ in {"dobj", "obj"}):
                for actor in verb.children:
                    if actor.dep_ == "nsubj" and comparable(subtree(actor).text) == candidate:
                        return {"claim": value, "kind": "inferable_agent", "source": "supplied_context",
                                "span": span_record(subtree(actor)), "matching_action": unit(verb)}
    return {"claim": value, "kind": "hypothetical_agent"}


def passive_check(passives, trigger, fields, text, context):
    hits = [p for p in passives if p["verb"].text.casefold() in normalize(trigger).split()]
    selected = hits[0] if len(hits) == 1 else passives[0] if len(passives) == 1 else None
    if not selected:
        return None, {}, ["No unique passive predicate can be aligned."]
    record = selected["record"]
    claims = list(fields.get("agent", []))
    for mapping in fields.get("grouping/mapping", []) + fields.get("mapping", []):
        parts = re.findall(r"\[([^\]]+)\]", mapping)
        for i, part in enumerate(parts):
            if selected["verb"].text.casefold() not in normalize(part).split():
                continue
            if i > 0 and comparable(parts[i-1]) not in {comparable(p["text"]) for p in record["patients"]}:
                claims.append(parts[i-1])
            if i+1 < len(parts) and re.search(r"\bby\b", parts[i+1], re.I):
                claims.append(parts[i+1])
    claims += re.findall(r"\bby\s+([A-Za-z][\w /-]+?)(?:[.,;]|$)", text, re.I)
    agents = [candidate_agent(v.strip(), selected, context) for v in dict.fromkeys(
        p.strip() for claim in claims for p in re.split(r"/|\s+or\s+", claim, flags=re.I))]
    if not agents:
        agents = [{"claim": None, "kind": "unknown_agent"}]
    supported = bool(record["structure_supported"] and all(
        a["kind"] in {"explicit_agent", "inferable_agent"} for a in agents))
    return True if supported else None, {"grammatical_relation": "passive patient–predicate",
        "agent_information": agents, "structured_parse": record,
        "source_alignment": {"explicit": [record["predicate_chain"], *record["patients"], *record["agents"]],
                             "inferable": [a for a in agents if a["kind"] == "inferable_agent"],
                             "hypothesized": [a for a in agents if a["kind"] == "hypothetical_agent"]},
        "structure_identity": ["passive", selected["verb"].i]}, [
            "Passive structure has independent auxiliary/participle and patient evidence." if record["structure_supported"]
            else "Passive structure not fully corroborated.",
            "The proposed agent is not established by the source or supplied context." if not supported
            else "The proposed agent has a matching explicit or supplied-context action.",
        ]


def coordination_conditions(doc):
    for left, cc, right in preferred_coordinations(doc):
        if left.pos_ != "VERB" or right.pos_ != "VERB" or cc.lower_ != "and":
            continue
        conditioners = [t for t in doc if t.dep_ == "advcl" and t.head in {left, right}]
        for cond in conditioners:
            condition = subtree(cond)
            if condition.start <= right.i or not any(t.dep_ in {"mark", "advmod"} and t.lower_ in SUBORDINATORS for t in condition):
                continue
            if any(not any(c.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"} for c in verb.children) for verb in (left, right)):
                continue
            if not any(t.dep_ == "nsubj" for t in condition):
                continue
            left_span = doc[left.left_edge.i:cc.i]
            right_span = doc[right.left_edge.i:condition.start]
            if not len(right_span):
                continue
            yield left_span, right_span, condition, cc, cond.head.i


def condition_check(doc, text, mapping):
    frames = list(coordination_conditions(doc))
    if len(frames) != 1:
        return None, {}, ["Could not establish a complete two-clause coordination with one trailing adjunct."]
    left, right, cond, cc, preferred = frames[0]
    core = doc[left.start:right.end]
    quoted = [normalize(p) for p in re.findall(r"\[([^\]]+)\]", " ".join(mapping))]
    right_claim = bool(re.search(r"(?:second|right)(?: conjunct| clause)|第[二2]个?分句|只修饰第二", text, re.I))
    wide_claim = bool(re.search(r"(?:whole|entire) coordination|both (?:clauses|conjuncts)|整个并列", text, re.I))
    part_key = normalize(cond.text)
    # A complete grouped target can identify scope even when the explanation is translated.
    right_claim |= part_key in quoted and normalize(right.text) in quoted
    wide_claim |= part_key in quoted and normalize(core.text) in quoted
    left_only_mapping = part_key in quoted and any(
        q and q in normalize(left.text) and q not in normalize(right.text) for q in quoted if q != part_key
    ) and not (right_claim or wide_claim)
    scope = "whole_coordination" if wide_claim and not right_claim else "right_conjunct" if right_claim and not wide_claim else None
    covered = [span_record(left), span_record(right)] if scope == "whole_coordination" else [span_record(right)] if scope else []
    return True if scope else None, {
        "structured_parse": {"left": span_record(left), "right": span_record(right),
                             "adjunct": span_record(cond), "coordinator": unit(cc),
                             "preferred_head_token": preferred},
        "grammatical_relation": "temporal or conditional adjunct",
        "candidate_attachment": {"scope": scope, "governed_clauses": covered},
        "structure_identity": ["trailing_adjunct", cond.start, scope] if scope else None,
        "source_alignment": {"explicit": [span_record(left), span_record(right), span_record(cond)]},
    }, ["Both clauses have independent subjects and predicates; the final adjunct may license local or coordinated scope."
        if scope else "The reading does not uniquely support a right-only or whole-structure attachment.",
        * (["The mapping names the left conjunct; its relationship to the adjunct is unexplained."] if left_only_mapping else [])]


def grouped_attachment(mapping, text):
    """Read the smallest enclosing mapping, retaining every word of either side."""
    def flat(part):
        return " ".join(re.sub(r"[\[\]()]", " ", part).split()).strip(' "“”')

    claims = set()
    for line in mapping:
        stack, groups = [], []
        for pos, ch in enumerate(line):
            if ch in "[(":
                stack.append(pos)
            elif ch in "])":
                if not stack or (line[stack[-1]], ch) not in (("[", "]"), ("(", ")")):
                    return None
                groups.append((stack.pop(), pos))
        if stack:
            return None
        arrows = list(re.finditer(r"->|<-|→|←|\battaches to\b|\bmodifies\b", line, re.I))
        if len(arrows) > 1:
            return None
        if arrows:
            arrow = arrows[0]
            start, end = next(((a,b) for a,b in groups if a < arrow.start() < b), (-1,len(line)))
            left, right = flat(line[start+1:arrow.start()]), flat(line[arrow.end():end])
            claims.add((right,left) if arrow[0] in ("<-","←") else (left,right))
        else:
            # Nested trailing modifier, explicitly identified in the reading.
            for start,end in groups:
                tail = re.fullmatch(r"([^\[\]]+)\[([^\[\]]+)\]\s*", line[start+1:end])
                if tail and re.search(r'[「“"]'+re.escape(tail[2])+r'[」”"]\s*(?:仅|只)?(?:修饰|modifies)', text, re.I):
                    claims.add((flat(tail[2]), flat(tail[1])))
    if not mapping:
        for match in re.finditer(r'[\["“]([^\]"”]+)[\]"”]\s*(->|<-|→|←|attaches to|modifies)\s*[\["“]([^\]"”]+)[\]"”]', text, re.I):
            claims.add((match[3],match[1]) if match[2] in ("<-","←") else (match[1],match[3]))
    return next(iter(claims)) if len(claims) == 1 else None


def attachment_check(doc, text, mapping, const, subtype):
    attach = grouped_attachment(mapping, text)
    if not attach or not all(attach):
        return None, {}, ["No explicit modifier and target claim recovered."]
    modifier, target = (
        [doc[t.i:t.i+1] for t in doc if t.is_punct and t.text == group]
        if not any(char.isalnum() for char in group) else map_source(doc, group)
        for group in attach
    )
    if len(modifier) != 1 or len(target) != 1:
        return None, {}, ["Modifier or target cannot be uniquely mapped to source tokens."]
    modifier, target = modifier[0], target[0]
    labels = [n["labels"] for n in const.get("constituents", []) if n["span"] == coordinates(modifier)]
    structured = {"candidate_attachment": {"modifier": span_record(modifier), "target": span_record(target),
                                            "preferred_constituent_labels": labels},
                  "source_alignment": {"explicit": [span_record(modifier), span_record(target)]},
                  "grammatical_relation": modifier.root.dep_}
    if target.root.is_punct:
        return False, structured, ["Punctuation is not a grammatical attachment head."]
    if target.start <= modifier.start and modifier.end <= target.end:
        return None, structured, ["The described target already includes the modifier; scope is underspecified."]
    # For a trailing temporal PP, the right VP and the two coordinated
    # clauses are distinct scopes. Require two overt subjects and predicates.
    if (modifier[0].lower_ == "during" and modifier.root.dep_ == "prep"
            and any("PP" in label for label in labels)
            and any(t.dep_ == "pobj" and t.head == modifier.root for t in modifier)
            and all(t.is_punct for t in doc[modifier.end:])):
        frames = [(l, cc, r) for l, cc, r in preferred_coordinations(doc)
                  if cc.lower_ == "and" and modifier.root.head == r
                  and l.dep_ == "ROOT" and l.pos_ == r.pos_ == "VERB"
                  and all(any(c.dep_ in {"nsubj", "nsubjpass"} for c in verb.children)
                          for verb in (l,r))]
        if len(frames) == 1:
            left, cc, right = frames[0]
            clauses = [doc[left.left_edge.i:cc.i], doc[right.left_edge.i:modifier.start]]
            wide = target.start == clauses[0].start
            if (target.start in {x.start for x in clauses} and target.end == modifier.start
                    and clauses[1].start == cc.i+1 and right.i < modifier.start
                    and all(t.dep_ not in {"neg","advcl","relcl","ccomp"} for t in doc[:modifier.start])):
                scope = "whole_coordination" if wide else "right_conjunct"
                structured["candidate_attachment"].update(scope=scope, governed_clauses=[
                    span_record(span) for span in (clauses if wide else clauses[1:])])
                structured["structure_identity"] = ["trailing_adjunct", modifier.start, scope]
                return True, structured, ["Two overt coordinated clauses and a final temporal PP license " + scope]
    if modifier.root.head == target.root:
        if subtype == "phrase-boundary" and not (
            labels or subtree(modifier.root).start == modifier.start and subtree(modifier.root).end == modifier.end
        ):
            return None, structured, ["The proposed phrase boundary lacks independent constituent or subtree support."]
        structured["structure_identity"] = ["attachment", modifier.start, modifier.end, target.root.i,
                                            target.start, target.end]
        return True, structured, ["A typed source dependency independently supports the stated attachment."]
    return None, structured, ["Alternative attachment lacks positive evidence in the supported fragment."]


def compound_check(doc, text, mapping, const):
    grouped = re.findall(r"\[([^\[\]]+)\]", " ".join([text, *mapping]))
    spans = []
    for phrase in grouped:
        hits = map_source(doc, phrase)
        if len(hits) == 1 and len(hits[0]) >= 2:
            spans.append(hits[0])
    if len({(s.start, s.end) for s in spans}) != 1:
        return None, {}, ["A unique contiguous inner noun group could not be established."]
    span = spans[0]
    structured = {"structured_parse": {"inner_group": span_record(span)},
                  "grammatical_relation": "noun-compound inner group",
                  "source_alignment": {"explicit": [span_record(span)]}}
    if any(t.pos_ in {"VERB", "AUX"} and t.tag_ not in {"VBG", "VBN"} for t in span):
        return False, structured, ["The asserted noun compound includes a finite verbal component."]
    nodes = [n for n in const.get("constituents", []) if n["span"] == coordinates(span) and {"NP", "NML", "NX"}.intersection(n["labels"])]
    chain = (all(t.pos_ in NOMINAL for t in span)
             and all(t.dep_ == "compound" and span.start <= t.head.i < span.end for t in span if t != span.root))
    structured["structured_parse"].update(preferred_np=nodes, dependency_compound=chain)
    grouped = nodes and span.root.pos_ in NOMINAL and all(t.pos_ in NOMINAL | {"ADJ"} for t in span)
    dependency_only = const["status"] != "available" and chain and span.root.dep_ == "compound"
    if grouped or dependency_only:
        structured["structure_identity"] = ["inner_compound", span.start, span.end]
        return True, structured, ["Source dependencies or a preferred NP support the proposed inner group."]
    return None, structured, ["Alternative grouping or semantic composition is unconfirmed."]


def ellipsis_check(doc, text, fields):
    completions = fields.get("completion", [])
    if not completions:
        match = re.search(r"\bcomplet(?:e|ion)\s*[:：]\s*(.+)", text, re.I)
        completions = [match[1]] if match else []
    cues = [t for t in doc if t.lemma_ == "do" and (
        any(c.lower_ == "so" for c in t.children)
        or t.i+1 < len(doc) and doc[t.i+1].lower_ == "so" and doc[t.i+1].pos_ == "ADV"
    )]
    if not cues:
        return None, {"implicit_components": completions}, ["No supported do-so anaphoric completion was identified."]
    cue = cues[0]
    antecedents = [t for t in doc[:cue.i] if t.pos_ == "VERB" and t.lemma_ != "do" and not t.is_stop]
    expected = antecedents[-1] if len(antecedents) == 1 else None
    if not expected or len(completions) != 1:
        return None, {"implicit_components": completions}, ["The antecedent action or explicit completion is not unique."]
    objects = [c for c in expected.children if c.dep_ in {"dobj", "obj"}]
    if len(objects) != 1:
        return None, {"implicit_components": completions}, ["Antecedent VP cannot be reduced to a unique supported verb and object."]
    vp = doc[expected.i:objects[0].right_edge.i+1]
    source = {"implicit_components": [{"claim": completions[0], "antecedent": span_record(vp)}],
              "structured_parse": {"cue": unit(cue), "antecedent_vp": span_record(vp)},
              "grammatical_relation": "do-so VP anaphora",
              "source_alignment": {"explicit": [unit(cue), span_record(vp)]}}
    if normalize(completions[0]) == normalize(vp.text):
        source["structure_identity"] = ["do_so", cue.i, vp.start, vp.end]
        return True, source, ["Completion repeats the sole source VP antecedent."]
    return None, source, ["The asserted addition is not licensed by the identified antecedent VP."]


def grounding_for_reading(doc, record, fields):
    alignment = record["source_alignment"]
    explicit = alignment.get("explicit", [])
    for claim in fields.get("source quote", []):
        quote = claim.strip(' "“”')
        if quote and quote not in doc.text:
            return False, "The reading explicitly quotes text absent from the source."
        if not quote or not map_source(doc, quote):
            return None, "The claimed quotation could not be mapped to token boundaries."
    if not explicit or not all(doc.text[r["char_start"]:r["char_end"]] == r["text"] for r in explicit):
        return None, "The asserted structure was not mapped to source text."
    if alignment.get("hypothesized") or any(a["kind"] == "unknown_agent" for a in record["agent_information"]):
        return None, "A passive scaffold alone does not ground a proposed agent."
    attachment = record["candidate_attachment"] or {}
    if "scope" in attachment and not attachment["scope"]:
        return None, "Source clauses are located, but the reading's attachment remains unresolved."
    if record["ambiguity_subtype"] == "ellipsis-completion" and not record["structure_identity"]:
        return None, "The source antecedent does not independently ground this completion."
    return True, "The asserted structure has source-aligned spans and no unresolved agent or completion."


def compare_grammatical(left, right):
    a, b = left["structure_identity"], right["structure_identity"]
    eligible = a is not None and b is not None
    if not eligible:
        value, reason = None, "Missing comparable structural identities."
    elif a == b and a[0] == "passive" and left.get("agent_information") != right.get("agent_information"):
        value, reason = None, "Same passive scaffold does not settle the proposed agents."
    elif a == b and not (left.get("source_alignment",{}).get("explicit")
                         and left["source_alignment"] == right.get("source_alignment")):
        value, reason = None, "Matching identifiers without matching source arguments."
    elif a == b:
        value, reason = False, "Both readings use the same source structure; a different passive agent is not a new parse."
    elif a[0] == b[0] == "trailing_adjunct" and a[1] == b[1]:
        def governed(record):
            return {(s["token_start"], s["token_end"])
                    for s in record["candidate_attachment"]["governed_clauses"]}
        left_scope, right_scope = governed(left), governed(right)
        if left_scope < right_scope or right_scope < left_scope:
            value, reason = True, "The same source adjunct governs an additional independent clause in one valid reading."
        else:
            value, reason = None, "The condition scopes did not establish a strict clause-coverage contrast."
    else:
        value, reason = None, "The available structural differences do not establish a supported meaning contrast."
    value = distinct_if(eligible, eligible, value is True, value is False)
    return value, {"reading_pair": [left["reading_id"], right["reading_id"]],
                   "eligible": eligible, "structures": [a, b], "distinctness": DIMENSION_STATES[value],
                   "reason": reason}


def aggregate(values):
    return False if False in values else True if values and all(v is True for v in values) else None


def inspect_grammatical(requirement, parsed, items, evidence, parser, context=""):
    detail = evidence.setdefault("independent", {})
    trigger = parsed.get("Minimal Trigger Span", "").strip('\"“” ')
    declared = parsed.get("Syntax Ambiguity Category", "")
    detail.update(readings=[], pairs=[], trigger_span=trigger, declared_subtype=declared)
    try:
        nlp = parser()
        doc = nlp(requirement)
        context_doc = nlp(context) if context else None
        const = local_constituency(doc)
    except (ImportError, LookupError, OSError, ValueError) as exc:
        detail["resource_error"] = f"{type(exc).__name__}: {exc}"
        from .pd import unavailable
        return unavailable(evidence, items, "pairs")
    passives = passive_structures(doc)
    detail.update(parser={"spacy": version("spacy"), "model": nlp.meta["version"], "scope": "preferred structures"},
                  constituency=const,
                  tokens=[dict(unit(t), pos=t.pos_, tag=t.tag_, dependency=t.dep_, head=t.head.i) for t in doc],
                  passive=[p["record"] for p in passives],
                  coordination=[{"left": unit(l), "coordinator": unit(c), "right": unit(r)}
                                for l, c, r in preferred_coordinations(doc)],
                  modifiers=[dict(unit(t), dependency=t.dep_, head=unit(t.head))
                             for t in doc if t.dep_ in {"amod", "advmod", "compound", "acl", "relcl", "advcl"}],
                  arguments=[dict(unit(t), dependency=t.dep_, predicate=unit(t.head))
                             for t in doc if t.dep_ in PATIENT | {"nsubj", "dobj", "obj", "iobj"}],
                  prepositional_phrases=[span_record(subtree(t)) for t in doc if t.dep_ in {"prep", "agent"}],
                  subordinate_clauses=[span_record(subtree(t)) for t in doc if t.dep_ in {"advcl", "ccomp", "relcl", "acl"}],
                  trigger_coordinates=[span_record(s) for s in map_source(doc, trigger)] if trigger else [])
    values, grounds = [], []
    labels = [i.get("reading_evidence", {}).get("label") for i in items]
    for index, item in enumerate(items, 1):
        meta = item.setdefault("reading_evidence", {})
        fields = meta.get("fields", {}) if labels.count(labels[index-1]) == 1 else {}
        text = item["text"]
        mapping = fields.get("grouping/mapping", []) + fields.get("mapping", []) + fields.get("grouping", [])
        subtypes = {s for s in TYPES if s in (" ".join(fields.get("subtype", [])) or declared).casefold()}
        if "phrase-boundary" in subtypes and list(coordination_conditions(doc)):
            chosen = "phrase-boundary"
            outcome, extra, notes = condition_check(doc, text, mapping)
        elif len(subtypes) == 1:
            chosen = next(iter(subtypes))
            if chosen == "passive-agency":
                outcome, extra, notes = passive_check(passives, trigger, fields, text, context_doc)
            elif chosen in {"modifier-target", "phrase-boundary"}:
                outcome, extra, notes = attachment_check(doc, text, mapping, const, chosen)
            elif chosen == "noun-compound-boundary":
                outcome, extra, notes = compound_check(doc, text, mapping, const)
            elif chosen == "ellipsis-completion":
                outcome, extra, notes = ellipsis_check(doc, text, fields)
            else:
                outcome, extra, notes = None, {}, ["No implemented rule matches the declared subtype."]
        else:
            chosen = "other"
            outcome, extra, notes = None, {}, ["No unique supported subtype could be established."]
        record = {"reading_id": f"E{index}", "label": labels[index-1], "original_interpretation": text,
                  "ambiguity_subtype": chosen, "declared_subtypes": sorted(subtypes), "trigger_span": trigger,
                  "structured_parse": {}, "grammatical_relation": None, "candidate_attachment": None,
                  "implicit_components": [], "agent_information": [], "source_alignment": {},
                  "structure_identity": None, **extra,
                  "plausibility": DIMENSION_STATES[outcome], "evidence": extra.get("source_alignment", {}),
                  "diagnostics": notes}
        grounded, why = grounding_for_reading(doc, record, fields)
        outcome = plausible_if(grounded is True, record["grammatical_relation"] or
                               record["structure_identity"], outcome is True,
                               refuted=outcome is False, unresolved=grounded is False or
                               any("unexplained" in note for note in notes))
        record.update(plausibility=DIMENSION_STATES[outcome], grounding_reason=why)
        grounds.append(grounded)
        meta["grammatical_verification"] = record
        detail["readings"].append(record)
        values.append(outcome)
    differences = []
    for left, right in combinations(detail["readings"], 2):
        value, pair = compare_grammatical(left, right)
        differences.append(value)
        detail["pairs"].append(pair)
    grounding = aggregate(grounds)
    if grounding is True:
        spans = detail["readings"][0]["source_alignment"]["explicit"]
        evidence["anchors"] = [{"text": span["text"], "start": span["char_start"],
                                "end": span["char_end"], "role": "context"} for span in spans]
    evidence["checks"].update(plausibility=aggregate(values), 
                              distinctness=aggregate(differences))
    from .pd import finish
    finish(evidence)
