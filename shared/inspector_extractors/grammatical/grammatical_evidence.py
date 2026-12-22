"""Grammatical pattern evidence grounded in source tokens and typed rules."""
import re
from importlib.metadata import version
from itertools import combinations

from mechanisms.mechanism_1.interpretation_validation import DIMENSION_STATES, normalize
from mechanisms.mechanism_1.syntactic_evidence import coordinates, local_constituency, map_source, preferred_coordinations

PATTERN = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Pattern\s+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M)
SIDE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?(Grouping(?:/Mapping)?|Mapping|Subject|Predicate|Object|Patient|Agent|Completion|Subtype|Source Quote)\s+([A-Z]+|\d+)(?:\*\*)?\s*[:：](?:\*\*)?\s*(.+)$", re.I)
TYPES = {"condition", "coordination", "passive-agency", "modifier-target", "noun-compound-boundary", "phrase-boundary", "ellipsis-completion", "other"}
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
    if context is not None and not passive["agent_tokens"]:
        def patient_key(node):
            return tuple(t.lemma_.casefold() for t in subtree(node) if t.pos_ in {"NOUN", "PROPN", "ADJ"})
        patients = {patient_key(t) for t in passive["patient_tokens"]}
        for verb in context:
            if verb.lemma_ != passive["verb"].lemma_ or any(t.dep_ == "neg" or t.tag_ == "MD" for t in verb.children):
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
    claims.extend(name for role, name, _ in role_claims(text) if role == "agent")
    for mapping in fields.get("grouping/mapping", []) + fields.get("mapping", []):
        parts = re.findall(r"\[([^\]]+)\]", mapping)
        for i, part in enumerate(parts):
            if not re.search(r"\b" + re.escape(selected["verb"].text) + r"\b", part, re.I):
                continue
            if i > 0 and not (i+1 < len(parts) and re.search(r"\bby\b", parts[i+1], re.I)) and comparable(parts[i-1]) not in {comparable(p["text"]) for p in record["patients"]}:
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
    explicit = grouped_attachment(mapping, text)
    if explicit and normalize(explicit[0]) == normalize(cond.text):
        right_claim |= normalize(explicit[1]) == normalize(right.text)
        wide_claim |= normalize(explicit[1]) == normalize(core.text)
    part_key = normalize(cond.text)
    # A complete grouped target can identify scope even when the explanation is translated.
    right_claim |= not explicit and part_key in quoted and normalize(right.text) in quoted
    wide_claim |= not explicit and part_key in quoted and normalize(core.text) in quoted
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
                if tail and (re.search(r'[「“"]'+re.escape(tail[2])+r'[」”"]\s*(?:仅|只)?(?:修饰|modifies)', text, re.I) or len(groups) > 1 and re.search(r"\band\b", line, re.I)):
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
    # Only an intact final time phrase with two overt finite clauses licenses both scopes.
    temporal = modifier[0].lower_ in {"during", "when", "while", "before", "after"}
    if temporal and modifier.root.dep_ in {"prep", "advcl"} and not any(not t.is_punct for t in doc[modifier.end:]):
        frames = list(preferred_coordinations(doc))
        if len(frames) == 1:
            left, cc, right = frames[0]
            clauses = [doc[left.left_edge.i:cc.i], doc[cc.i+1:modifier.start]]
            def complete(v, clause):
                return (v.pos_ == "VERB" and v in clause and
                        any(t.dep_ in PATIENT | {"nsubj"} and t in clause for t in v.children))
            if (cc.lower_ == "and" and modifier.root.head in {left, right}
                    and all(complete(v, c) for v, c in zip((left, right), clauses))
                    and target.start in {c.start for c in clauses} and target.end == modifier.start
                    and subtree(modifier.root) == modifier
                    and not any(t.dep_ in {"neg", "relcl", "advcl", "ccomp"} for t in doc[:modifier.start])):
                wide = target.start == clauses[0].start
                scope = "whole_coordination" if wide else "right_conjunct"
                structured["candidate_attachment"].update(scope=scope, governed_clauses=[
                    span_record(c) for c in (clauses if wide else clauses[1:])])
                structured["structure_identity"] = ["trailing_adjunct", modifier.start, scope]
                structured["source_alignment"]["explicit"].extend(map(span_record, clauses))
                return True, structured, ["Final temporal adjunct and two separate subject-predicate clauses license " + scope]
            if cc in target:
                return None, structured, ["Shared scope lacks two independent clause frames."]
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
    if len(cues) != 1:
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


ROLE_NAMES = dict(zip(("主语", "谓词", "谓语", "宾语", "施事", "受事"),
                      ("subject", "predicate", "predicate", "object", "agent", "patient")))
ROLE = r"subject|predicate|object|agent|patient|主语|谓词|谓语|宾语|施事|受事"


def role_claims(text):
    """Recover role assertions separately from the preferred source parse."""
    for chunk in re.split(r"[.;，。；,\n]|\s+and\s+(?=(?:the )?(?:agent|patient|subject|object)\b)", text, flags=re.I):
        m = re.search(r"([\w-]+)\s*是\s*([a-zA-Z-]+)\s*的\s*("+ROLE+r")", chunk)
        if m:
            yield ROLE_NAMES.get(m[3], m[3]), m[1], m[2]
            continue
        m = re.search(r"(?:^|\bthe\s+|\b)("+ROLE+r")s?\s*(?:is\b|are\b|是|[:=：])\s*(.+)", chunk, re.I)
        if m:
            yield ROLE_NAMES.get(m[1], m[1].lower()), m[2].strip(' []"'), None
            continue
        m = re.search(r"([\w -]+?)\s*(?:\bis\b|\bare\b|是|作为)\s*(?:the |an? )?("+ROLE+r")s?(?:\s+of\s+(\w+))?", chunk, re.I)
        if m:
            yield ROLE_NAMES.get(m[2], m[2].lower()), m[1].strip(), m[3]


def audit_reading(doc, row, fields, mapping, passives, context):
    checks, roles = [], {}
    text = row["original_interpretation"]
    def add(kind, claim, value, spans, reason):
        checks.append(dict(kind=kind, claim=claim, status=DIMENSION_STATES[value],
                           spans=spans, reason=reason))

    frames = {}
    for verb in doc:
        if verb.pos_ not in {"VERB", "AUX"} or verb.dep_ in PASSIVE | {"aux"}:
            continue
        args = {"predicate": [verb]}
        for t in verb.children:
            if t.dep_ in PATIENT | {"nsubj"}:
                args.setdefault("subject", []).append(t)
                args.setdefault("patient" if t.dep_ in PATIENT else "agent", []).append(t)
            if t.dep_ in {"dobj", "obj"}:
                args.setdefault("object", []).append(t)
                args.setdefault("patient", []).append(t)
            if t.dep_ == "agent":
                args.setdefault("agent", []).extend(c for c in t.children if c.dep_ == "pobj")
        frames[verb.i] = args
    row["source_roles"] = {str(i): {k: [unit(t) for t in ts] for k, ts in a.items()}
                           for i, a in frames.items()}
    selected = row.get("structure_identity") or []
    default = selected[1] if selected[:1] == ["passive"] else next(iter(frames)) if len(frames) == 1 else None
    claims = list(role_claims(text))
    for key in ("subject", "predicate", "object", "patient", "agent"):
        claims.extend((key, v, None) for v in fields.get(key, []))
    for line in mapping:
        for segment in re.split(r"[;；,，]", line):
            claims.extend(role_claims(re.sub(r"[\[\]]", "", segment)))
        parts = re.findall(r"\[([^\[\]]+)\]", line)
        if not parts and not list(role_claims(line)) and not grouped_attachment([line], text):
            add("mapping", line, None, [], "Unparsed grouping")
        if line.count("[") != line.count("]") or line.count("(") != line.count(")"):
            add("mapping", line, None, [], "Unbalanced grouping")
        for j, part in enumerate(parts):
            hits = map_source(doc, part)
            add("group", part, True if len(hits) == 1 else None,
                [span_record(h) for h in hits], "Unique source group" if len(hits)==1 else "Missing or ambiguous group")
            if len(hits) != 1:
                continue
            h = hits[0]
            for i, args in frames.items():
                if not h.start <= i < h.end:
                    continue
                for role, nodes in args.items():
                    for node in nodes:
                        if node in h and (role != "agent" or any(t.dep_ in PASSIVE for t in doc[i].children)):
                            claims.append((role, node.text, doc[i].text))
                if (selected[:1] == ["passive"] and j and j+1 < len(parts) and i == default
                        and len(re.findall(r"->|→", line)) >= 2):
                    if not re.search(r"\bby\b", parts[j+1], re.I):
                        claims.extend([("agent", parts[j-1], doc[i].text),
                                       ("patient", parts[j+1], doc[i].text)])
    for quote in fields.get("source quote", []):
        hits = map_source(doc, quote.strip(' "“”'))
        add("quote", quote, True if len(hits)==1 else False if not hits else None,
            [span_record(h) for h in hits], "Literal quotation")
    for a in row["agent_information"]:
        if a["claim"]:
            claims.append(("agent", a["claim"], None))
    for phrase in re.findall(r'["“「]([a-zA-Z][^"”」]*)["”」]', text):
        hits = map_source(doc, phrase)
        add("mention", phrase, True if len(hits)==1 else None, [span_record(h) for h in hits],
            "Quoted mention" if hits else "Unmapped quoted mention")
    if re.search(r"(?:可能是|也许是|可能由|名册|might be|could be|possibly)\s*.*[a-zA-Z]", text, re.I):
        add("identity", text, None, [], "Speculative identity is not established")
    if re.search(r"施事|受事|主语|谓词|(?<!并列)谓语|宾语|\b(?:agent|patient|subject|predicate|object)s?\b", text, re.I) and not list(role_claims(text)):
        add("role", text, None, [], "Unresolved role wording")
    for role, name, pred in dict.fromkeys(claims):
        matches = [i for i in frames if pred and doc[i].lower_ == pred.lower()]
        i = (matches[0] if len(matches)==1 else None) if pred else default
        args = frames.get(i, {})
        hits = map_source(doc, name) or [doc[t.i:t.i+1] for t in doc if t.lower_ == name.casefold()]
        spans = [span_record(h) for h in hits]
        if i is not None:
            spans.append(unit(doc[i]))
        p = next((p for p in passives if p["verb"].i == i), None)
        val, reason = None, "Missing or ambiguous role mapping"
        node = hits[0].root if len(hits)==1 else None
        if role == "agent" and p:
            a = candidate_agent(name, p, context)
            reason = a["kind"]
            if a["kind"] in {"explicit_agent", "inferable_agent"}:
                val = True
                spans.append(dict(a["span"], source=a["source"]))
            elif node is not None and node in args.get("patient", []):
                val, reason = False, "Passive patient asserted as agent"
            elif a["kind"] == "unknown_agent" and p["record"]["agent_omitted"]:
                val, reason = True, "No explicit agent asserted"
            elif p["agent_tokens"] and (node is not None or a["kind"] == "unknown_agent"):
                val, reason = False, "Conflicts with explicit agent"
        elif node is not None and node in args.get(role, []):
            val, reason = True, "Matches source dependency"
        elif args and node is not None and (args.get(role) or node in sum(args.values(), [])):
            val, reason = False, "Conflicts with source role"
        elif role in {"subject", "predicate", "object"} and not hits:
            val, reason = False, "Asserted surface component absent"
        if i is not None and node is not None:
            roles.setdefault(f"{i}:{role}", set()).add(node.i)
        add(role, name, val, spans, reason)
    att = row.get("candidate_attachment") or {}
    if att.get("scope"):
        wide = bool(re.search(r"整个并列|both clauses|whole coordination", text, re.I))
        narrow = bool(re.search(r"(?:仅|只)修饰第二|only the second clause", text, re.I))
        if (wide and att["scope"] != "whole_coordination") or (narrow and att["scope"] != "right_conjunct"):
            add("scope", text, False, att["governed_clauses"], "Prose and grouping disagree")
    if row["ambiguity_subtype"] == "ellipsis-completion":
        for item in row.get("implicit_components", []):
            if isinstance(item, dict):
                add("completion", item["claim"], True if selected else None,
                    [item["antecedent"]], "VP antecedent comparison")
    row.update(claim_audit=checks, role_map={k: sorted(v) for k, v in roles.items()})
    return aggregate([True]+[{"supported":True,"contradicted":False,"unknown":None}[c["status"]] for c in checks])


def compare_grammatical(left, right):
    a, b = left["structure_identity"], right["structure_identity"]
    value, reason = None, "Missing or incomparable structural mapping"
    x, y = [r.get("role_map", {}) for r in (left, right)]
    delta = sorted(k for k in x.keys() & y.keys() if len(x[k]) == len(y[k]) == 1 and x[k] != y[k])
    def coverage(r):
        return {(s["token_start"], s["token_end"]) for s in
                (r.get("candidate_attachment") or {}).get("governed_clauses", [])}
    def incomplete(r):
        return any(c["status"] == "unknown" or c["reason"] == "No explicit agent asserted"
                   for c in r.get("claim_audit", [])) or any(
            a["kind"] in {"unknown_agent", "hypothetical_agent"} for a in r.get("agent_information", []))
    if a and b and a[0] == b[0] == "trailing_adjunct" and a[1] == b[1] and coverage(left) and coverage(right) and coverage(left) != coverage(right):
        value, reason = True, "Different clauses governed by the same adjunct"
    elif delta and a and b and a[:2] == b[:2]:
        value, reason = True, "Different source-aligned role assignments"
    elif a and b and a[0] == b[0] == "attachment" and a[1:3] == b[1:3] and a[3] != b[3]:
        value, reason = True, "Different modifier heads"
    elif a and b and a[0] == b[0] == "inner_compound" and max(a[1], b[1]) < min(a[2], b[2]) and a != b:
        value, reason = True, "Overlapping compound boundaries differ"
    elif a and a == b and x == y and not any(len(v)>1 for v in x.values()) and not any(map(incomplete, (left,right))) and left.get("source_alignment",{}).get("explicit") and left["source_alignment"] == right.get("source_alignment") and coverage(left)==coverage(right):
        value, reason = False, "Same anchored grammatical relation and role mapping"
    return value, dict(reading_pair=[left["reading_id"], right["reading_id"]], eligible=True,
                       structures=[a,b], role_delta=delta, distinctness=DIMENSION_STATES[value], reason=reason)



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
        return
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
        if (subtypes & {"phrase-boundary", "condition", "coordination"}) and list(coordination_conditions(doc)):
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
        local = outcome
        audit = audit_reading(doc, record, fields, mapping, passives, context_doc)
        grounded, why = grounding_for_reading(doc, record, fields)
        # A stated omission with a verified patient asserts no specific actor.
        if (chosen == "passive-agency" and record["structured_parse"].get("structure_supported")
                and any(c["kind"] == "patient" and c["status"] == "supported" for c in record["claim_audit"])
                and any(c["reason"] == "No explicit agent asserted" for c in record["claim_audit"])
                and audit is True and grounded is not False):
            outcome = True
            grounded, why = True, "Confirmed patient and explicit statement of agent omission."
        outcome = aggregate([outcome, grounded, audit])
        record.update(local_status=DIMENSION_STATES[local], plausibility=DIMENSION_STATES[outcome])
        notes.extend(c["reason"] for c in record["claim_audit"] if c["status"] != "supported")
        record.update(groundedness=DIMENSION_STATES[grounded], grounding_reason=why)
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
    evidence["checks"].update(plausibility=aggregate(values), groundedness=grounding,
                              distinctness=aggregate(differences))
