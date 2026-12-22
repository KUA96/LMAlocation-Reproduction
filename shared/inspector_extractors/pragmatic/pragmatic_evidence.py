"""Source-aligned evidence for pragmatic antecedent plausibility."""
from functools import lru_cache
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
import re

from mechanisms.mechanism_1.interpretation_validation import DIMENSION_STATES, normalize

LABEL = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?(?:Context|Reading)\s+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M)
SIDE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?(Referent|Antecedent|Contextual Support|Source Quote|Assumption|Difference From Other Reading)\s+([A-Z]+|\d+)(?:\*\*)?\s*[:：](?:\*\*)?\s*(.+)$", re.I)
PRONOUNS = {"it", "its", "they", "them", "their", "theirs", "he", "him", "his", "she", "her", "hers", "this", "that", "these", "those"}
ADPOSITION_ROLES = {"agent", "prep", "obl"}
ACTION_PRIOR = {"send", "receive", "create", "process", "generate", "store", "validate", "read", "write", "run", "compute", "record", "forward", "deliver"}
# Narrow predicate/argument profiles. Unlisted cases abstain.
ACTIVITY_OBJECT = {"try", "attempt", "repeat", "resume"}
PROPOSITION_OBJECT = {"believe", "doubt", "confirm", "deny", "verify"}
TECHNICAL_ACTION = {"create", "generate", "write", "record", "compute", "process", "send", "forward"}
SURFACE_HEAD = {"road", "street", "pavement", "path", "sidewalk", "surface", "runway", "driveway"}
TEMPERATURE_CHANGE = {"freeze", "thaw"}
SURFACE_TREATMENT = {"treat", "salt", "grit", "clear", "plow"}


def extract_items(parsed):
    content = parsed.get("Possible Contexts", "")
    labels = list(LABEL.finditer(content))
    sides = {}
    for field, value in parsed.items():
        if not isinstance(value, str) or not value:
            continue
        for line in [f"{field}: {value.splitlines()[0]}", *value.splitlines()]:
            match = SIDE.match(line)
            if match:
                key, label, text = match.groups()
                sides.setdefault(label.upper(), {}).setdefault(key.casefold(), []).append(text.strip())
    return [
        {"text": "\n".join(line for line in content[m.end():labels[i+1].start() if i+1 < len(labels)
                                                   else len(content)].splitlines() if not SIDE.match(line)).strip(),
         "reading_evidence": {"label": m[1].upper(), "fields": {
             key: list(dict.fromkeys(values)) for key, values in sides.get(m[1].upper(), {}).items()}}}
        for i, m in enumerate(labels)
    ]


def position(span, sentence):
    return {"text": span.text, "sentence": sentence, "char_start": span.start_char,
            "char_end": span.end_char, "token_start": span.start, "token_end": span.end}


@lru_cache(maxsize=256)
def noun_classes(lemma):
    try:
        import nltk
        from nltk.corpus import wordnet

        local = str(Path(__file__).resolve().parents[3] / "resources/nltk_data")
        if local not in nltk.data.path:
            nltk.data.path.insert(0, local)
        return sorted({s.lexname() for s in wordnet.synsets(lemma, pos="n")})
    except (LookupError, ImportError, OSError):
        return []


def candidates_for(doc, reference, sentences):
    candidates = []
    for span in doc.noun_chunks:
        root = span.root
        if root.i >= reference.i or root.pos_ not in {"NOUN", "PROPN"} or span.end > reference.i:
            continue
        # Proper noun roots such as component names retain their surrounding NP.
        candidates.append(dict(position(span, sentences[root.i]), kind="nominal", lemma=root.lemma_.casefold(),
                               number=root.morph.get("Number"), head=root.text, dep=root.dep_,
                               governor=root.head.lemma_, head_index=root.i,
                               syntactic_relation="same_sentence" if root.sent == reference.sent else "preceding_sentence"))
    # Keep the complete partitive NP even if the parser drops a label.
    for c in candidates:
        head = doc[c["head_index"]]
        c["sentence_relation"] = c["syntactic_relation"]
        c["governor_index"] = head.head.i
        if c["lemma"] == "member":
            match = re.match(r"\s+of\s+((?:the\s+)?(?:team|group|unit)\s+[\w-]+)\b",
                             doc.text[head.idx+len(head):reference.idx], re.I)
            if match:
                span = doc.char_span(c["char_start"], head.idx+len(head)+match.end())
                if span is not None:
                    c.update(position(span, c["sentence"]), collective=match[1])
        if c["dep"] in {"dobj", "obj"} and not any(t.dep_=="neg" for t in head.head.children):
            subjects = [x for x in candidates if x["dep"]=="nsubj"
                        and doc[x["head_index"]].head == head.head]
            if len(subjects)==1 and not any(list(doc[x["head_index"]].conjuncts) for x in [c,*subjects]):
                c["agent"] = subjects[0]["text"]
    for token in doc[:reference.i]:
        if token.pos_ != "VERB" or token == reference.head or token.dep_ not in {"ROOT", "advcl", "ccomp", "xcomp", "conj"}:
            continue
        objects = [child for child in token.children if child.dep_ in {"obj", "dobj", "attr", "oprd"}
                   and child.right_edge.i < reference.i]
        end = max([token.i+1, *(obj.right_edge.i+1 for obj in objects)])
        span = doc[token.i:end]
        candidates.append(dict(position(span, sentences[token.i]), kind="event", head=token.text,
                               lemma=token.lemma_.casefold(), head_index=token.i, dep=token.dep_,
                               syntactic_relation="predicate_event"))
    for sentence in doc.sents:
        if sentence.end <= reference.i and sentence.root.pos_ in {"VERB", "AUX"}:
            candidates.append(dict(position(sentence, sentences[sentence.start]), kind="proposition",
                                   head=sentence.root.text, lemma=sentence.root.lemma_.casefold(),
                                   head_index=sentence.root.i, dep="ROOT", syntactic_relation="preceding_clause"))
    for c in candidates:
        c["candidate_id"] = f'{c["kind"]}:{c["head_index"]}'
    return candidates


def clean_target(text):
    return re.sub(r"^(?:(?:the|an?|some) )+", "", normalize(text))


def resolve_target(target, candidates):
    phrase = clean_target(target)
    members = [c for c in candidates if c.get("collective") and clean_target(c["collective"]) == phrase]
    if members:
        return members
    # A reduced passive must match both arguments of an overt source predicate.
    passive = re.fullmatch(r"(.+?) ([a-z]+ed) by (.+)", phrase)
    if passive:
        obj, verb, agent = passive.groups()
        return [c for c in candidates if c.get("agent") and clean_target(c["text"]) == obj
                and clean_target(c["agent"]) == clean_target(agent)
                and verb == c["governor"].lower().removesuffix("e")+"ed"]
    exact = [c for c in candidates if clean_target(c["text"]) == phrase]
    if exact:
        return exact
    nicknames = [c for c in candidates if c["kind"] == "nominal" and phrase in {
        clean_target(c["head"]), c["lemma"]}]
    if nicknames:
        return nicknames
    if re.fullmatch(r"(?:preceding|previous|prior|foregoing) (?:event|activity|action|proposition|statement|sentence)", phrase):
        kind = "proposition" if re.search(r"(?:proposition|statement|sentence)$", phrase) else "event"
        possible = [c for c in candidates if c["kind"] == kind]
        if possible:
            preceding = max(c["sentence"] for c in possible)
            return [c for c in possible if c["sentence"] == preceding]
    return [c for c in candidates if c["kind"] == "event" and phrase in {
        f'{form}{suffix}' for form in (c["lemma"], c["lemma"]+"ing", c["lemma"].removesuffix("e")+"ing")
        for suffix in ("", " activity", " event", " action")
    }]


def binding_pattern(ref):
    return (rf"(?<![A-Za-z0-9_]){re.escape(ref)}[\"'”’」]?[ \t]*"
            r"(?:=|->|→|—|refers to\b|denotes\b|stands for\b|points to\b|"
            r"指代|指向|所指为|的先行词是|代表|是指)\s*(?:最近的|前文中的|前文的)?"
            r"""(?:["“「']([^"”」'\n]+)["”」']|([^\n.;；。，,]+))""")


MENTION = re.compile(r"(?:原(?:句|文)(?:中)?(?:明确)?(?:提到|提及|列出)的|(?:the )?explicitly mentioned)\s*", re.I)


def binding_claims(text, fields, ref):
    values = [value for k in ("referent", "antecedent", "先行词", "指代对象")
              for value in fields.get(k, [])]
    for m in re.finditer(binding_pattern(ref), text, re.I):
        if re.search(r"(?:并非|不是|不|是否|可能|not|might|may)\s*[“\"']?$", text[:m.start()], re.I):
            continue
        value = (m[1] or m[2]).strip()
        if re.match(r"\s*(?:或|还是|和|、|or\b|and\b|[?？])", text[m.end():], re.I):
            # Do not select the first quoted alternative as a unique claim.
            return [], None
        values.append(MENTION.sub("", value, count=1) if MENTION.match(value) else value)
    inferred = None
    # Preserve the original wording. A description of what the listener
    # should try can independently identify the predicate's object.
    if not values and ref.casefold() == "it":
        inferred = re.search(r"\b(?:listener|you)\s+should\s+try\s+([a-z]+ing)\b", text, re.I)
    values = [MENTION.sub("",v,count=1) if MENTION.match(v) else v for v in values]
    return list(dict.fromkeys(v.strip(' \"\'“”‘’') for v in values if v.strip())), inferred[1] if inferred else None


def antecedent_compatibility(ref, candidate):
    number = candidate.get("number", [])
    form = ref.lower_
    if candidate["kind"] != "nominal":
        return (True, "Singular neuter reference permits abstract antecedents.") if form in {"it", "this", "that"} else (
            None, "Cannot establish compatibility with this abstract antecedent.")
    if form in {"it", "its", "he", "him", "his", "she", "her", "hers", "this", "that"} and "Plur" in number:
        return False, "Singular pronoun conflicts with an explicitly plural nominal."
    if form in {"these", "those"} and "Sing" in number:
        return False, "Plural demonstrative conflicts with a singular nominal."
    if form in {"they", "them", "their", "theirs"} and "Plur" not in number:
        if "Sing" in number and candidate["lemma"] in {"pressure","temperature","voltage","humidity"}:
            return False, "A singular physical quantity is not a singular personal they."
        return None, "Plural agreement is not confirmed; singular they is possible."
    if form in {"he", "him", "his", "she", "her", "hers"}:
        genders = {"male": {"father", "brother", "son", "man", "boy"},
                   "female": {"mother", "sister", "daughter", "woman", "girl"}}
        expected = "male" if form in {"he", "him", "his"} else "female"
        matched = next((gender for gender, terms in genders.items() if candidate["lemma"] in terms), None)
        if matched and matched != expected:
            return False, "Explicit kinship or gender conflicts with the pronoun."
        if matched != expected:
            return None, "Gender or personal reference needs additional corroboration."
    if not number and form in {"it", "its", "this", "that"}:
        return None, "Nominal number was not established."
    if candidate["sentence_relation"] == "same_sentence" and ref.dep_ in {"dobj", "obj"}:
        if candidate["head_index"] == next((t.i for t in ref.head.children if t.dep_ == "nsubj"), -1):
            return False, "A direct object locally coreferential with this subject requires a reflexive."
    return True, "Third-person form, number and position are compatible in this construction."


def predicate_roles(ref, sentences):
    pred = ref.head.head if ref.dep_ == "det" else ref.head
    args = []
    for child in pred.children:
        if child.dep_ in {"nsubj", "nsubjpass", "dobj", "obj", "iobj", "attr", "oprd"} | ADPOSITION_ROLES:
            segment = ref.doc[child.left_edge.i:child.right_edge.i+1]
            role = "agent_or_experiencer" if child.dep_ == "nsubj" else (
                "patient_or_theme" if child.dep_ in {"nsubjpass", "dobj", "obj"} else child.dep_)
            args.append(dict(position(segment, sentences[child.i]), role=role, dependency=child.dep_,
                             head_index=child.i))
    role = next((a["role"] for a in args if a["head_index"] == (ref.head.i if ref.dep_=="det" else ref.i)), ref.dep_)
    passive = bool(any(t.dep_ in {"auxpass", "nsubjpass", "aux:pass", "nsubj:pass"} for t in pred.children))
    return {"predicate": pred.lemma_.casefold(), "voice": "passive" if passive else "active_or_unmarked", "predicate_position": position(ref.doc[pred.i:pred.i+1], sentences[pred.i]),
            "reference_role": role, "arguments": args}


def conjunct_head(token):
    while token.dep_ == "conj" and token.head != token:
        token = token.head
    return token


def additive_conjuncts(left, right):
    """Check a positive conjunction, leaving alternative/disjunctive groups unknown."""
    if left == right or conjunct_head(left) != conjunct_head(right):
        return False
    doc = left.doc
    first, last = sorted((left.i, right.i))
    coordinators = [t for t in doc[first+1:last] if t.dep_ == "cc"]
    return bool(coordinators and all(t.lower_ == "and" for t in coordinators))


def role_compatibility(candidate, pred, ref, sentences):
    verb = pred["predicate"]
    if ref.dep_ == "det" and ref.head.lemma_ == candidate["lemma"]:
        ref = ref.head
    classes = noun_classes(candidate["lemma"]) if candidate["kind"] == "nominal" else []
    details = {"lexical_classes": classes, "resource": "local Princeton WordNet (noun lexnames) + limited predicate profiles"}
    if candidate["kind"] != "nominal":
        if ref.dep_ in {"dobj", "obj"} and ((verb in ACTIVITY_OBJECT and candidate["kind"] == "event")
                                          or (verb in PROPOSITION_OBJECT and candidate["kind"] == "proposition")):
            return True, dict(details, reason="The selecting predicate licenses this kind of abstract complement.")
        return None, dict(details, reason="Abstract antecedent type is not independently licensed for this predicate.")
    if ref.dep_ == "nsubj" and verb == "rest" and candidate.get("collective"):
        return True, dict(details, reason="Briefing participants can rest as individual members.") if (
            candidate["governor"] == "brief" and candidate["dep"] in {"nsubj","dobj","obj"}
        ) else (None, dict(details, reason="Member activity unconfirmed."))
    if ref.dep_ == "nsubj" and verb == "freeze" and candidate["lemma"] in {"vehicle","truck","car","bus","van"}:
        return True, dict(details, reason="A physical vehicle can freeze; no mechanical failure is inferred.")
    if ref.dep_ == "nsubj" and verb in TEMPERATURE_CHANGE and candidate["lemma"] in SURFACE_HEAD:
        token = ref.doc[candidate["head_index"]]
        if token.dep_ in {"obj", "dobj"} and token.head.lemma_ in SURFACE_TREATMENT:
            return True, dict(details, reason="A treated exterior surface can be the theme of temperature change.",
                              supporting_predicate=position(ref.doc[token.head.i:token.head.i+1], sentences[token.head.i]),
                              source_role="theme_of_change")
    if ref.dep_ == "nsubj" and verb in TECHNICAL_ACTION:
        token = ref.doc[candidate["head_index"]]
        subject = conjunct_head(token)
        if (subject.dep_ == "nsubj" and subject.head.lemma_ in ACTION_PRIOR
                and (token == subject or additive_conjuncts(subject, token))):
            return True, dict(details, reason="The entity is an explicit active subject or its additive conjunct.",
                              supporting_predicate=position(ref.doc[subject.head.i:subject.head.i+1],
                                                            sentences[subject.head.i]))
        if classes and set(classes) <= {"noun.communication", "noun.act"}:
            return None, dict(details, reason="The source presents an informational object, with no independent evidence it acts as an executor.")
    return None, dict(details, reason="Existing selectional evidence does not independently license this role.")


def conflicts(doc, ref, targets, text, fields):
    """Explicit mention claims concern the whole source, not just antecedents."""
    errors = []
    for claim in [text, *fields.get("contextual support", []), *fields.get("assumption", [])]:
        for m in re.finditer(MENTION.pattern + r"""["“']?((?:(?:the|a|an) )?[\w-]+)""", claim, re.I):
            if " "+clean_target(m[1])+" " not in " "+normalize(doc.text)+" ":
                errors.append(dict(kind="false_explicit_mention", claim=m[0]))
    if ref is None:
        return errors
    for group in targets:
        if len(group)!=1 or group[0]["kind"]!="nominal":
            continue
        c = group[0]
        grammar, why = antecedent_compatibility(ref,c)
        if grammar is False:
            errors.append(dict(kind="agreement",claim=c["text"],reason=why))
        slot = ref.head if ref.dep_=="det" else ref
        if slot.dep_ != "nsubj":
            continue
        # Restrict polarity to a complete, unconditional statement about the same predicate.
        for i,sent in enumerate(doc.sents,1):
            pattern = r"(only )?(?:the )?([\w-]+) (cannot|can not|must not|shall not|never|do not|does not|can|may) "+re.escape(slot.head.lemma_.lower())
            m = re.fullmatch(pattern, normalize(sent.text))
            if not m:
                continue
            same = m[2] == clean_target(c["text"])
            exclusive = m[1] and m[3] in {"can","may"} and any(
                x.lower_==m[2] and x.head.i==c["governor_index"] and x.dep_ in {"dobj","nsubj"}
                and x.dep_ != c["dep"] for x in doc[:ref.i])
            if (same and not m[1] and m[3] not in {"can","may"}) or exclusive:
                errors.append(dict(kind="excluded_role",claim=c["text"],source=position(sent,i)))
    return errors


def context_check(candidate, fields, text, nlp, source, inferable, reference=None, targets=()):
    provenance = {"explicit_context": [candidate] if candidate else [],
                  "inferable_context": [inferable] if inferable else [],
                  "external_assumption": [], "unsupported_assumption": []}
    for claim in fields.get("contextual support", []) + fields.get("assumption", []):
        if normalize(claim) and f" {normalize(claim)} " in f" {normalize(source.text)} ":
            for sent in source.sents:
                if f" {normalize(claim)} " in f" {normalize(sent.text)} ":
                    provenance["explicit_context"].append({
                        "claim": claim, "evidence": sent.text, "char_start": sent.start_char,
                        "char_end": sent.end_char, "token_start": sent.start, "token_end": sent.end,
                        "sentence": next(i for i, s in enumerate(source.sents, 1) if s.start == sent.start),
                    })
        else:
            provenance["external_assumption"].append(claim)
    source_actions = {t.lemma_ for t in source if t.pos_ == "VERB"}
    source_nouns = {t.lemma_.casefold() for t in source if t.pos_ in {"NOUN", "PROPN"}}
    prose = re.sub(r"^\s*[\w'\"]+\s*(?:=|refers to|denotes|stands for|points to).+?(?:[.;。]|$)", "", text, count=1, flags=re.I)
    parsed_prose = nlp(prose) if prose.strip() else []
    # Track unsupported additional asserted actions and new proper names.
    for token in parsed_prose:
        if token.pos_ == "VERB" and token.dep_ in {"ROOT", "conj", "advcl", "ccomp", "xcomp"} and token.lemma_ not in (
            source_actions | {"refer", "denote", "mean", "suggest", "imply"}
        ):
            provenance["unsupported_assumption"].append({"text": token.text, "kind": "unanchored_action"})
        if token.pos_ == "PROPN" and f" {normalize(token.text)} " not in f" {normalize(source.text)} ":
            provenance["unsupported_assumption"].append({"text": token.text, "kind": "unanchored_entity"})
        elif (token.pos_ == "NOUN" and token.dep_ in {"nsubj", "nsubjpass", "obj", "dobj"}
              and token.lemma_.casefold() not in source_nouns | {"listener", "speaker", "activity", "event", "proposition"}
              and token.head.lemma_ not in {"refer", "denote", "mean", "suggest", "imply"}):
            provenance["unsupported_assumption"].append({"text": token.text, "kind": "unanchored_nominal_argument"})
    for match in re.finditer(r"\b(?:daily|weekly|monthly|immediately|overnight|yesterday|tomorrow|every (?:day|week|month))\b", prose, re.I):
        if f" {normalize(match[0])} " not in f" {normalize(source.text)} ":
            provenance["unsupported_assumption"].append({"text": match[0], "kind": "unanchored_timing"})
    status = True if candidate and not (provenance["external_assumption"] or provenance["unsupported_assumption"]) else None
    errors = conflicts(source, reference, targets, text, fields)
    provenance["counterevidence"] = errors
    return False if errors else status, provenance


def binding_grounding(doc, reference, candidate, grammar, contextual, claims, inferred, fields):
    refs = []
    for claim in fields.get("source quote", []):
        quote = claim.strip(' \"“”')
        hits = [doc.char_span(*match.span(), alignment_mode="strict")
                for match in re.finditer(re.escape(quote), doc.text)] if quote else []
        if quote and not hits:
            return False, refs, "An explicitly declared source quotation is absent."
        if hits and not any(span is not None for span in hits):
            return None, refs, "A declared source quote is present but cannot be token-aligned."
        refs.extend(position(span, next(i for i, sent in enumerate(doc.sents, 1)
                                        if sent.start <= span.start < sent.end))
                    for span in hits if span is not None)
    if reference is None or candidate is None or not (claims or inferred):
        return None, refs, "No unique source-anchored referential reading."
    span = doc[candidate["token_start"]:candidate["token_end"]]
    if span.text != candidate["text"] or span.end > reference.i or grammar is not True:
        return None, refs, "Span, antecedent order or grammatical link is unconfirmed."
    refs.append(candidate)
    if contextual is False:
        return False, refs, "Explicit conflict with the source."
    if contextual is not True:
        return None, refs, "The binding is anchored but its additional claims are unverified."
    return True, refs, "The reading links a specific source pronoun to a traceable, compatible antecedent."


def proposition_binding(text, claims, reference, candidate):
    """Represent a grounded binding in the unchanged source proposition.

    Unrestricted consequences are left unverified. A separate restatement is
    accepted here only if it matches the source with the claimed substitution.
    """
    if not claims or candidate is None:
        return None
    source = reference.sent.text
    slot = reference.head if reference.dep_ == "det" else reference
    rel_start = reference.idx - reference.sent.start_char
    replacement = candidate["text"]
    substituted = source[:rel_start] + replacement + source[slot.idx-reference.sent.start_char+len(slot):]
    binding = re.match(r"""^\s*["'“‘]?""" + binding_pattern(reference.doc[reference.i:slot.i+1].text), text, re.I)
    tail = text[binding.end():].lstrip(" \t,，.;；。:：") if binding else text.strip()
    if tail and (candidate["kind"] != "nominal" or normalize(tail) != normalize(substituted)):
        return None
    return {"predicate": slot.head.lemma_.casefold(), "slot": slot.dep_,
            "reference_token": reference.i, "predicate_token": slot.head.i,
            "source_template": normalize(source), "bound_argument": replacement,
            "nominal_substitution": substituted if candidate["kind"] == "nominal" else None,
            "antecedent_kind": candidate["kind"], "antecedent_id": candidate["candidate_id"]}


def compare_readings(left, right, doc):
    ca, cb = left["candidate"], right["candidate"]
    a, b = left["resolved_proposition"], right["resolved_proposition"]
    same = ca["candidate_id"] == cb["candidate_id"] if ca and cb else None

    slots = ("predicate", "slot", "reference_token", "predicate_token", "source_template")
    same_slot = all(a[k] == b[k] for k in slots) if a and b else None
    distinct = None
    semantic_difference = None
    reason = "Unresolved source argument or proposition."
    if same_slot and same:
        distinct = semantic_difference = False
        reason = "The same antecedent fills the same predicate argument in an unchanged source proposition."
    elif same_slot and same is False:
        x, y = doc[ca["head_index"]], doc[cb["head_index"]]
        separate = (ca["kind"] == cb["kind"] == "nominal" and ca["lemma"] != cb["lemma"]
                    and additive_conjuncts(x, y))
        if ca["kind"] == cb["kind"] == "event" and x.lemma_ != y.lemma_ and additive_conjuncts(x, y):
            # Require distinct overt affected objects as well as separate actions.
            objects = [{t.lemma_ for t in head.children if t.dep_ in {"obj", "dobj"}} for head in (x, y)]
            separate = bool(all(objects) and objects[0].isdisjoint(objects[1]))
        if ca["kind"] == cb["kind"] == "nominal":
            # Independent physical types and opposite roles in one source event.
            vehicles = {"truck","bus","vehicle","car","van"}
            heads = {ca["lemma"],cb["lemma"]}
            if (heads & vehicles and heads & SURFACE_HEAD and x.head == y.head
                    and {x.dep_,y.dep_} == {"nsubj","dobj"} and x.head.lemma_ in SURFACE_TREATMENT
                    and a["predicate"] in TEMPERATURE_CHANGE and a["slot"]=="nsubj"):
                separate = True
            if ca.get("collective") or cb.get("collective"):
                separate = False
        if separate:
            distinct = semantic_difference = True
            reason = "Independently differentiated source arguments change the participant or event of the same predicate."
        else:
            reason = "Different mention IDs alone do not show different entities, events or propositions."
    else:
        reason = "An unchanged predicate proposition cannot be confirmed for both readings."
    return distinct, {"reading_pair": [left["reading_id"], right["reading_id"]],
                      "comparison_executed": True, "same_mention": same,
                      "same_antecedent": True if same else False if distinct else None,
                      "antecedent_kinds": [c["kind"] if c else None for c in (ca, cb)],
                      "same_predicate_role": same_slot, "proposition_difference": semantic_difference,
                      "distinctness": DIMENSION_STATES[distinct], "reason": reason}


def aggregate(values):
    return False if False in values else True if values and all(v is True for v in values) else None


def inspect_reference(requirement, parsed, items, evidence, parser, context=""):
    result = evidence.setdefault("independent", {})
    result.update(readings=[], pronouns=[], pairwise_eligibility=[])
    try:
        nlp = parser()
        doc = nlp(f"{context}\n{requirement}" if context else requirement)
    except (ImportError, OSError, ValueError) as exc:
        result["resource_error"] = f"{type(exc).__name__}: {exc}"
        return
    sentence_ids = {t.i: i for i, sent in enumerate(doc.sents, 1) for t in sent}
    references = [t for t in doc if t.lower_ in PRONOUNS and t.pos_ in {"PRON", "DET"}
                  and t.dep_ in {"nsubj", "nsubjpass", "dobj", "obj", "pobj", "poss", "det"}
                  and (not context or t.idx > len(context))]
    declared = {field: str(parsed.get(field) or "").strip('"“” ')
                for field in ("Reference Term", "Minimal Trigger Span")}
    selected = []
    selection_method = "No unique reference"
    for field, claim in declared.items():
        matches = [t for t in references if t.text.casefold() == claim.casefold() or (t.dep_ == "det" and normalize(doc[t.i:t.head.i+1].text) == normalize(claim))]
        if matches:
            selected = matches
            selection_method = field
            break
    unspecified = all(v.casefold() in {"", "n/a", "none", "未指定"} for v in declared.values())
    if not selected and unspecified and len(references) == 1:
        selected = references
        selection_method = "Unique eligible source pronoun"
    reference = selected[0] if len(selected) == 1 else None
    candidate_lists = {}
    for ref in references:
        source_pos = position(doc[ref.i:ref.i+1], sentence_ids[ref.i])
        proposals = candidates_for(doc, ref, sentence_ids)
        for candidate in proposals:
            candidate["sentence_relation"] = "same_sentence" if candidate["sentence"] == sentence_ids[ref.i] else "preceding_sentence"
        candidate_lists[ref.i] = proposals
        result["pronouns"].append(dict(source_pos, dependency=ref.dep_, morphology=ref.morph.to_dict(),
                                      nominal_candidates=[c for c in proposals if c["kind"] == "nominal"],
                                      event_candidates=[c for c in proposals if c["kind"] == "event"],
                                      proposition_candidates=[c for c in proposals if c["kind"] == "proposition"]))
    result["source_document"] = doc.text
    result["coordinate_system"] = {"source": "context + newline + requirement" if context else "requirement",
                                   "sentence_index_base": 1, "requirement_char_offset": len(context)+1 if context else 0,
                                   "token_and_character_ranges": "zero-based half-open"}
    result["parser"] = {"spacy": version("spacy"), "model": nlp.meta["version"],
                        "srl": "not used; dependency-derived roles and local selectional profiles"}
    result["reference_selection"] = {"declared": declared, "token_index": reference.i if reference is not None else None,
                                      "reason": selection_method if reference is not None else
                                               "Declared focus does not match a source pronoun." if not selected and not unspecified else
                                               "Reference not uniquely resolved from supplied fields."}
    labels = [item.get("reading_evidence", {}).get("label") for item in items]
    states, grounds = [], []
    for i, item in enumerate(items, 1):
        meta = item.setdefault("reading_evidence", {})
        fields = meta.get("fields", {}) if labels.count(labels[i-1]) == 1 else {}
        text = item["text"]
        candidate = None
        targets = []
        claims, derived = [], None
        role = {}
        grammar, semantic, contextual, alignment = (None,) * 4
        grammar_reason = "No unique source-aligned binding."
        semantic_basis = {"reason": grammar_reason}
        if reference is not None:
            role = predicate_roles(reference, sentence_ids)
            focus = reference.text
            if reference.dep_ == "det":
                phrase = doc[reference.i:reference.head.i+1].text
                if re.search(binding_pattern(phrase), text, re.I):
                    focus = phrase
            claims, derived = binding_claims(text, fields, focus)
            targets = [resolve_target(value, candidate_lists[reference.i]) for value in claims or ([derived] if derived else [])]
            if targets and all(len(group) == 1 for group in targets) and len(
                {group[0]["candidate_id"] for group in targets}
            ) == 1:
                candidate = targets[0][0]
                alignment = True
                grammar, grammar_reason = antecedent_compatibility(reference, candidate)
                semantic, semantic_basis = role_compatibility(candidate, role, reference, sentence_ids)
        contextual, provenance = context_check(candidate, fields, text, nlp, doc, derived, reference, targets)
        resolved = proposition_binding(text, claims, reference, candidate) if reference is not None else None
        if claims and not candidate:
            provenance["unsupported_assumption"].append({"targets": claims, "kind": "unresolved_antecedent_claim"})
        elif claims and resolved is None:
            # An explicit binding does not certify additional propositions,
            # even when their words all occur in the original.
            contextual = None
            provenance["unsupported_assumption"].append({"kind": "unverified_proposition_restatement"})
        errors = provenance["counterevidence"]
        if errors:
            contextual = False
            # Retain the independently testable proposition when the tail only
            # asserts a source exclusion. Unverified consequences stay opaque.
            parts = re.split("[，,]", text, maxsplit=1)
            if (candidate and len(parts)==2 and re.fullmatch(
                    r"\s*原(?:句|文)(?:明确)?(?:排除|禁止|只允许)了?\s*[\w-]+?"
                    r"(?:\s*并(?:排除|禁止|只允许)了?\s*[\w-]+)?[。.]?",parts[1])):
                resolved = proposition_binding(parts[0], claims, reference, candidate)
        if fields.get("assumption") and provenance["external_assumption"]:
            resolved = None
        if reference is not None and reference.dep_ == "det" and candidate:
            if reference.head.lemma_ != candidate["lemma"]:
                resolved = None
                contextual = None if not errors else False
        checks = {"antecedent_compatibility": grammar, "semantic_role_compatibility": semantic,
                  "contextual_support": contextual, "source_alignment": alignment}
        ground, ground_refs, ground_reason = binding_grounding(
            doc, reference, candidate, grammar, contextual, claims, derived, fields)
        if errors:
            ground, ground_reason = False, str(errors)
        # A proven fictitious quotation invalidates the reading's contextual evidence.
        if ground is False:
            checks["contextual_support"] = False
        # A unique continuing subject supplies structural evidence independently
        # of the limited predicate lexicon. Selection-sensitive verbs abstain.
        continuation = False
        if candidate and semantic is None and resolved and candidate["kind"]=="nominal":
            token = doc[candidate["head_index"]]
            continuation = (reference.dep_ == token.dep_ == "nsubj"
                            and reference.head.dep_ == "advcl" and reference.head.head == token.head
                            and not list(token.conjuncts)
                            and reference.head.lemma_ in {"restart","stop","start","continue","move","return","remain"}
                            and not any(c["kind"]=="nominal" and c!=candidate
                                        and c.get("number")==candidate.get("number")
                                        for c in candidate_lists[reference.i]))
        supported = [v for key,v in checks.items()
                     if not (key=="semantic_role_compatibility" and continuation)]
        status = False if False in supported else True if all(x is True for x in supported) else None
        explanations = {
            "antecedent_compatibility": grammar_reason,
            "semantic_role_compatibility": semantic_basis,
            "contextual_support": ground_reason if ground is False else
                                  "Source-grounded binding with no detected extra claims." if contextual else
                                  "Context is unconfirmed or contains additional unverified claims.",
            "source_alignment": "Antecedent claim maps uniquely to a source candidate." if alignment else
                                "No explicit or independently recoverable unique source binding for this reading.",
        }
        reading = {"reading_id": f"E{i}", "label": labels[i-1], "original_reading": text,
                   "subject_continuity": continuation, "explicit_claims": claims, "counterevidence": errors,
                   "target_map": [{"claim": v, "matches": [c["candidate_id"] for c in g]}
                                  for v,g in zip(claims or [derived],targets)], "inferred_target": derived, "candidate": candidate,
                   "source_predicate_roles": role, "contextual_evidence": provenance,
                   "checks": {name: DIMENSION_STATES[value] for name, value in checks.items()},
                   "reasons": explanations, "plausibility": DIMENSION_STATES[status],
                   "groundedness": DIMENSION_STATES[ground], "grounding_evidence": ground_refs,
                   "grounding_reason": ground_reason, "resolved_proposition": resolved}
        meta["pragmatic_verification"] = reading
        meta["explicit_referents"] = [candidate["text"]] if candidate and claims else []
        result["readings"].append(reading)
        states.append(status)
        grounds.append(ground)
    result["explicit_binding_candidates"] = [item["reading_evidence"]["explicit_referents"] for item in items]
    result["eligible_reading_ids"] = [r["reading_id"] for r in result["readings"] if r["plausibility"] == "supported"]
    differences = []
    for left, right in combinations(result["readings"], 2):
        distinct, pair = compare_readings(left, right, doc)
        result["pairwise_eligibility"].append(pair)
        differences.append(distinct)
    groundedness = aggregate(grounds)
    if groundedness is True and reference is not None:
        # The shared validator checks coordinates against requirement, not the
        # combined context document. Antecedent spans stay in per-reading logs.
        offset = len(context)+1 if context else 0
        start = reference.idx - offset
        evidence["anchors"] = [{"text": reference.text, "start": start,
                                "end": start+len(reference), "role": "context"}]
    evidence["checks"].update(plausibility=aggregate(states), distinctness=aggregate(differences),
                              groundedness=groundedness)

# Only the pragmatic branch imports these local specialist modules.
from . import pragmatic_temporal, pragmatic_conditional, pragmatic_actor, pragmatic_implicit

SPECIALISTS = {
    "temporal": pragmatic_temporal,
    "conditional": pragmatic_conditional,
    "actor responsibility": pragmatic_actor,
    "implicit assumption": pragmatic_implicit,
}


def inspect_pragmatic(requirement, parsed, items, evidence, parser, context=""):
    label = str(parsed.get("Contextual Uncertainty Type") or "Reference").strip()
    kind = " ".join(label.casefold().split())
    result = evidence.setdefault("independent", {})
    result["uncertainty_type"] = label
    if kind == "reference":
        return inspect_reference(requirement, parsed, items, evidence, parser, context)
    module = SPECIALISTS.get(kind)
    source = (context + "\n" if context else "") + requirement
    result.update(source_document=source, readings=[], pairwise_eligibility=[])
    states, differences = [], []
    for i,item in enumerate(items,1):
        text = item["text"]
        p, facts, why = module.inspect(source,text) if module else (None,{}, "Unknown uncertainty type")
        meta = item.setdefault("reading_evidence",{})
        row = dict(reading_id=f"E{i}", label=meta.get("label"), original_reading=text,
                   plausibility=DIMENSION_STATES[p], specialist=label, relation=facts,
                   checks={"relation":DIMENSION_STATES[p]}, reasons={"relation":why})
        meta["pragmatic_verification"] = row
        result["readings"].append(row)
        states.append(p)
    for a,b in combinations(result["readings"],2):
        d,why = module.compare(a["relation"],b["relation"]) if module else (None,"Unknown type")
        result["pairwise_eligibility"].append(dict(
            reading_pair=[a["reading_id"],b["reading_id"]],comparison_executed=True,
            distinctness=DIMENSION_STATES[d], reason=why))
        differences.append(d)
    evidence["checks"].update(plausibility=aggregate(states), distinctness=aggregate(differences),
                              groundedness=None)
