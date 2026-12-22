"""Conservative first-order evidence for source-aligned semantic readings."""
from itertools import combinations, product
from .pd import plausible_if, distinct_if
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import re

from mechanisms.mechanism_1.interpretation_validation import DIMENSION_STATES, source_spans

LABEL = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Reading\s+([A-Z]+|\d+)(?:\*\*)?\s*[:：](?:\*\*)?[ \t]*", re.I | re.M)
SIDE = re.compile(r"^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?(Logic Sketch|Logical Form|Logic Formula|Formula|FOL)"
                  r"[ \t]+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*(.*)$", re.I)
READING_OR_SIDE = re.compile(f"(?:{LABEL.pattern})|(?:{SIDE.pattern})", re.I | re.M)
START = re.compile(r"^(?:[∀∃¬~¬]|-(?=\s*(?:\(|[A-Z]|exists|all))|(?:all|exists)\s+[a-z]\w*\s*\.|\(*\s*[A-Z]\w*\s*\()", re.I)
SYMBOLS = str.maketrans({"∧": "&", "∨": "|", "→": "->", "↔": "<->", "¬": "-", "≠": "!=", "＝": "="})
UNSUPPORTED = re.compile(r"∃\s*!|[□◇λ∈≤≥⊕⇒]|\b(?:lambda|count)\b|\\(?:forall|exists|land|neg)\b", re.I)
# A field, explicit closing Markdown delimiter, or a prose separator at
# depth zero can bound a formula. An unknown character never ends a formula.
PROSE_SEPARATOR = re.compile(
    r"(?<=\))[ \t]*(?=[\u3400-\u9fff]{2})|[，。；]|\s+[—–]\s+|"
    r"(?:\s+|(?<=\)))(?:说明|解释|注|即|note|explanation|meaning)\s*[:：]|"
    r"\s+(?:means\s+|#|//|--\s+)", re.I)
CONTINUATION = re.compile(r"(?:[∧∨→↔⇒&|=≠<>≤≥∈⊆+*/]|->|<->|and\b|or\b)", re.I)
PAIRS = {"(": ")", "[": "]", "{": "}", "（": "）"}


def formula_boundary(text, labeled):
    """Return a verbatim slice, or None when a labeled field is ambiguous."""
    stack = []
    for pos, char in enumerate(text):
        if char in PAIRS:
            stack.append((PAIRS[char], pos))
        elif char in PAIRS.values():
            if not stack or stack[-1][0] != char:
                return None if labeled else text
            _, opening = stack.pop()
            if not stack:
                tail = text[pos+1:].lstrip()
                if CONTINUATION.match(tail):
                    continue
                # A parenthetical inside a conjunction is never a cutoff.
                prefix = text[:opening].rstrip()
                note = text[opening+1:pos].strip()
                marked = re.match(r"(?:note|explanation|meaning|说明|注)\s*[:：]", note, re.I)
                after_call = prefix.endswith((")", "]", "}"))
                annotation = marked or (
                    (char == "）" or after_call) and re.search(r"[\u3400-\u9fff]", note)
                ) or (after_call and re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+)+[.]?", note))
                if prefix and annotation and re.fullmatch(r"[。.]?|[\u3400-\u9fff][^∧∨→↔∀∃]*", tail):
                    return prefix
                if labeled and re.match(r"^(?:[?？]|[a-z]+\s+[a-z]+)", tail, re.I) and not re.match(
                        r"means\b|(?:note|meaning|explanation)\s*:", tail, re.I):
                    return None
        elif not stack and PROSE_SEPARATOR.match(text, pos):
            rest = text[pos+1:].lstrip()
            # A binder or set restriction can be followed by its body,
            # including a Chinese predicate or a cardinality constraint.
            if char in "，；" and (CONTINUATION.match(rest) or re.match(r"[∀∃¬]|\w+\s*\(", rest)):
                continue
            return text[:pos].rstrip()
    if labeled and (stack or re.search(r"(?:∧|∨|→|↔|->|&)\s*$", text)):
        return None
    return text


def formula_text(text, *, labeled=False):
    text = text.strip()
    explicit = re.match(r"(?:FOL|Formula|Logical Form)\s*[:：]\s*", text, re.I)
    if explicit:
        text = text[explicit.end():].lstrip()
    fence = re.match(r"`{3,}[^\n]*\n", text)
    if fence:
        text = text[fence.end():].split("```", 1)[0].strip()
    elif text.startswith("`"):
        text = text[1:].split("`", 1)[0].strip()
    special = labeled and re.match(
        r"(?:\|\s*(?:\{|\w+\s*\|)|(?:Most|Few|Frequently|Often)\s+\w+\s*(?:[∈(:\[⊆∀∃]|\.))", text, re.I)
    if labeled and not special and re.search(r"[∀∃∈∧∨→⊆]", text):
        special = re.match(r"(?:\w+\s*[∈⊆]|(?:Most|Few|Frequently)\b)", text, re.I)
    if not explicit and not special and not START.match(text) and not UNSUPPORTED.match(text) and not re.match(
        r"^\(\s*(?:[∀∃¬]|all\b|exists\b)", text, re.I
    ):
        return ""
    return formula_boundary(text, labeled)


def extract_items(parsed):
    content = parsed.get("Readings", "")
    matches = list(LABEL.finditer(content))
    by_label = {}
    for key, value in parsed.items():
        if not isinstance(value, str):
            continue
        header = SIDE.match(f"{key}: {value.splitlines()[0]}") if value else None
        if header:
            name, label, _ = header.groups()
            by_label.setdefault(label.upper(), {}).setdefault(name.lower(), []).append(value)
        elif key == "Readings":
            boundaries = list(READING_OR_SIDE.finditer(value))
            for i, boundary in enumerate(boundaries):
                side = SIDE.match(boundary[0])
                if side:
                    name, label, first = side.groups()
                    end = boundaries[i+1].start() if i+1 < len(boundaries) else len(value)
                    by_label.setdefault(label.upper(), {}).setdefault(name.lower(), []).append(
                        (first + value[boundary.end():end]).strip())
    items = []
    for i, match in enumerate(matches):
        label = match[1].upper()
        block = content[match.end():matches[i+1].start() if i+1 < len(matches) else len(content)]
        side_start = next((m.start() for m in re.finditer(r"(?m)^.*$", block)
                           if SIDE.match(m[0])), len(block))
        body = block[:side_start].strip()
        items.append({"text": body, "reading_evidence": {"label": label,
                      "raw_reading_block": block, "fields": by_label.get(label, {})}})
    return items


def select_formula(item, ambiguous_label):
    meta = item["reading_evidence"]
    body = item["text"]
    choices = []
    lines = iter(body.splitlines(keepends=True))
    for line in lines:
        if not formula_text(line) and not line.lstrip().startswith("```"):
            continue
        if line.lstrip().startswith("```"):
            for continuation in lines:
                line += continuation
                if continuation.lstrip().startswith("```"):
                    break
        else:
            while (sum(line.count(c) for c in "([{") > sum(line.count(c) for c in ")]}")
                   or re.search(r"(?:∧|∨|→|↔|->|&|[∀∃]\s*[a-z]\d*\.?)\s*$", line)):
                continuation = next(lines, "")
                if not continuation:
                    break
                line += continuation
        fragment = formula_text(line)
        if fragment:
            choices.append(("reading", fragment, line))
    if not ambiguous_label:
        for name in ("logic sketch", "logical form", "logic formula", "formula", "fol"):
            for value in meta["fields"].get(name, []):
                fragment = formula_text(value, labeled=True)
                if fragment is None:
                    meta["formula_input_text"] = value
                    return "", "unknown", body, "Uncertain formula boundary in labeled field."
                if fragment:
                    choices.append((name.replace(" ", "_"), fragment, value))
    if ambiguous_label and not choices and meta["fields"]:
        meta["formula_input_text"] = meta["fields"]
        return "", "unknown", body, "Repeated reading label prevents unique assignment."
    if not choices:
        return "", "missing", body, "No formal expression found in the reading or its labeled fields."
    source, raw, line = choices[0]
    same_priority = {f for label, f, _ in choices if label == source}
    if len(same_priority) > 1:
        meta["formula_input_text"] = [v for name, _, v in choices if name == source]
        return "", "unknown", body, "Multiple different formulas at the same reading priority."
    meta["formula_input_text"] = line
    prose = body.replace(line, "", 1).strip() if source == "reading" else body
    tail = line[line.find(raw)+len(raw):].strip(" `\n.，,：:;；")
    tail = re.sub(r"^(?:(?:即|释|说明|解释)\s*[:：]?\s*|means\s+|meaning\s*[:：]?\s*)", "", tail, flags=re.I)
    if source == "reading" and tail and not line.lstrip().startswith("```"):
        prose = " ".join(filter(None, (tail, prose)))
    if not prose and not ambiguous_label:
        sketches = meta["fields"].get("logic sketch", [])
        if len(sketches) == 1 and not formula_text(sketches[0]):
            prose = sketches[0]
    return raw, source, prose, ""


def normalize_formula(raw, doc=None):
    """Only normalize unambiguous notation. Do not weaken a quantifier."""
    value = raw.translate(str.maketrans({"⇒": "→", "⇔": "↔"}))
    notes = []
    if value != raw:
        notes.append("Logical symbol aliases normalized.")
    if doc is not None:
        speakers = [t for t in doc if t.text == "I" and t.pos_ == "PRON" and t.dep_ == "nsubj"]
        # Every I must be the first argument of the overt speaker's verb.
        if len(speakers) == 1 and not re.search(r"\bspeaker_constant\b", value):
            verb = speakers[0].head
            positions = {m.start() for m in re.finditer(r"\bI\b", value)}
            linked = {m.start(2) for m in re.finditer(r"\b(\w+)\s*\(\s*(I)\s*[,)]", value)
                      if m[1].casefold() in {verb.lower_, verb.lemma_.casefold()}}
            if positions and positions == linked:
                value = re.sub(r"\bI\b", "speaker_constant", value)
                notes.append("First-person subject I aligned to predicate " + verb.text)
    # One explicitly parenthesized flat body. No nested binders, shadowing
    # or predicate substitution. Fresh variables avoid capturing outer terms.
    unique = list(re.finditer(r"∃\s*!\s*([a-z]\d*)\s*\.?\s*\(", value))
    if len(unique) == 1:
        m = unique[0]
        name = m[1]
        depth = 1
        for end in range(m.end(), len(value)):
            depth += (value[end] == "(") - (value[end] == ")")
            if not depth:
                body = value[m.end():end]
                atom = r"[A-Z]\w+\s*\(\s*\w+(?:\s*,\s*\w+)*\s*\)"
                if (re.fullmatch(rf"\s*{atom}(?:\s*[∧&]\s*{atom})*\s*", body)
                        and re.search(rf"\b{name}\b", body)):
                    used = set(re.findall(r"\w+", value))
                    other = next(f"z{k}" for k in range(len(used)+1) if f"z{k}" not in used)
                    rival = re.sub(rf"\b{name}\b", other, body)
                    expanded = f"(∃{name}(({body}) ∧ ∀{other}(({rival}) → ({other} = {name}))))"
                    value = value[:m.start()] + expanded + value[end+1:]
                    notes.append("Unique existence expanded with fresh witness " + other)
                break
    return value, notes


def parse_formula(raw):
    from nltk.sem import logic

    if not raw:
        return {"parse_status": "missing"}, None
    if UNSUPPORTED.search(raw) or re.search(r"[\[\]{}]|\b(?:Most|Frequently|Few|Often)\b", raw, re.I):
        return {"parse_status": "unsupported", "reason": "Notation outside the supported first-order subset."}, None
    translated = re.sub(r"([∀∃])\s*([a-z]\w*)\s*\.?", lambda m:
                        ("all " if m[1] == "∀" else "exists ") + m[2] + ".", raw)
    translated = translated.translate(SYMBOLS)
    if re.search(r"[^\w\s(),.&|=!<>~-]", translated):
        return {"parse_status": "unsupported", "reason": "Unrecognized logical symbol."}, None
    try:
        expression = logic.Expression.fromstring(translated)
    except (ValueError, logic.LogicalExpressionException) as exc:
        balance = 0
        broken = False
        for char in translated:
            balance += (char == "(") - (char == ")")
            broken |= balance < 0
        malformed = broken or balance != 0 or bool(re.search(
            r"(?:->|<->|[&|,])\s*(?:$|\))|\b(?:all|exists)\s*\.|\(\s*\)", translated
        ))
        return {"parse_status": "malformed" if malformed else "unsupported",
                "reason": str(exc), "translated": translated}, None
    record = {"parse_status": "parsed", "parsed": str(expression), "translated": translated,
              "free": sorted(str(v) for v in expression.free()), "quantifiers": [], "negations": [],
              "atoms": [], "free_occurrences": [], "equalities": [], "unsupported_nodes": []}

    def variable(term, scope, path):
        if isinstance(term, logic.AbstractVariableExpression):
            name = term.variable.name
            if isinstance(term, logic.ConstantExpression):
                return ("constant", name)
            for bound, binder in reversed(scope):
                if bound == name:
                    return ("bound", binder)
            record["free_occurrences"].append({"variable": name, "ast_path": path})
            return ("free", name)
        record["unsupported_nodes"].append({"path": path, "node": type(term).__name__})
        return ("unsupported", str(term))

    def walk(node, scope=(), path="root"):
        if isinstance(node, (logic.AllExpression, logic.ExistsExpression)):
            quant = "forall" if isinstance(node, logic.AllExpression) else "exists"
            name = node.variable.name
            record["quantifiers"].append({"kind": quant, "variable": name, "ast_path": path,
                                         "body": path + ".term", "shadows_outer": any(v == name for v, _ in scope)})
            return (quant, path, walk(node.term, scope + ((name, path),), path+".term"))
        if isinstance(node, logic.NegatedExpression):
            record["negations"].append({"ast_path": path, "body": path+".term"})
            return ("not", walk(node.term, scope, path+".term"))
        if isinstance(node, logic.ApplicationExpression):
            predicate, args = node.uncurry()
            arguments = tuple(variable(arg, scope, f"{path}.args[{i}]") for i, arg in enumerate(args))
            if not isinstance(predicate, logic.ConstantExpression):
                record["unsupported_nodes"].append({"path": path, "node": "nonconstant predicate"})
            record["atoms"].append({"predicate": str(predicate), "arguments": arguments, "ast_path": path})
            return ("atom", str(predicate), arguments)
        if isinstance(node, logic.EqualityExpression):
            terms = tuple(variable(t, scope, f"{path}.{key}") for t, key in
                          ((node.first, "first"), (node.second, "second")))
            record["equalities"].append({"arguments": terms, "ast_path": path})
            return ("equal", *terms)
        types = {logic.AndExpression: "and", logic.OrExpression: "or", logic.ImpExpression: "implies",
                 logic.IffExpression: "iff"}
        if type(node) in types:
            return (types[type(node)], walk(node.first, scope, path+".first"),
                    walk(node.second, scope, path+".second"))
        record["unsupported_nodes"].append({"path": path, "node": type(node).__name__})
        return ("unsupported", str(node))

    return record, walk(expression)


@lru_cache(maxsize=256)
def known_noun(word):
    try:
        import nltk
        from nltk.corpus import wordnet

        local = str(Path(__file__).resolve().parents[3] / "resources/nltk_data")
        if local not in nltk.data.path:
            nltk.data.path.insert(0, local)
        return bool(wordnet.synsets(word, pos="n"))
    except (ImportError, LookupError, OSError):
        return None


def frame(doc):
    if len(list(doc.sents)) != 1:
        return None
    roots = [t for t in doc if t.dep_ == "ROOT" and t.pos_ == "VERB"]
    if len(roots) != 1:
        return None
    verb = roots[0]
    subject = next((t for t in verb.children if t.dep_ in {"nsubj", "nsubjpass"}), None)
    obj = next((t for t in verb.children if t.dep_ in {"dobj", "obj"}), None)
    if obj is None and subject is not None and subject.dep_ == "nsubjpass":
        obj = next((x for p in verb.children if p.dep_ == "prep" for x in p.children if x.dep_ == "pobj"), None)
    if subject is None or obj is None or any(
        t.dep_ in {"conj", "advcl", "ccomp", "xcomp", "relcl", "advmod"} and t.head == verb for t in doc
    ):
        return None
    qualifiers = []
    omitted = []
    for role, token in (("subject", subject), ("object", obj)):
        modifiers = [t for t in token.children if t.dep_ in {"amod", "compound"}
                     and t.lower_ not in {"unique", "single"}]
        if modifiers:
            qualifiers.append((role, {t.lemma_.lower() for t in modifiers}))
        for child in token.children:
            if child.dep_ == "prep":
                heads = {t.lemma_.lower() for t in child.children if t.dep_ == "pobj"}
                if heads:
                    qualifiers.append((role, heads))
                else:
                    omitted.append(child.text)
            elif child.dep_ in {"relcl", "acl", "appos", "conj", "cc", "quantmod"}:
                omitted.append(child.text)
    if omitted or any(t.lower_ in {"only", "unless", "together", "collectively"} for t in doc):
        return None
    quantifiers = [t for t in (*subject.children, *obj.children) if t.lower_ in
                   {"all", "every", "each", "no", "a", "an", "some", "one", "unique", "single", "their"}]
    has = {t.lower_ for t in quantifiers}
    neg = "no" in has or any(t.dep_ == "neg" for t in verb.children)
    return {"subject": subject, "object": obj, "verb": verb, "quantifiers": quantifiers,
            "universal": bool(has & {"all", "each", "every"}), "negative": neg,
            "subject_no": any(t.lower_ == "no" for t in subject.children),
            "unique": bool(has & {"unique", "single", "one"}), "possessive": "their" in has,
            "qualifiers": qualifiers, "object_known": known_noun(obj.lemma_),
            "simple_scope": not (qualifiers or neg or has & {"unique", "single", "their", "one"})}


def key_text(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def and_parts(tree):
    if tree[0] == "and":
        return and_parts(tree[1]) + and_parts(tree[2])
    return [tree]


def formula_profile(tree, record, src):
    subject, obj, verb = (src[k] for k in ("subject", "object", "verb"))
    sbj = {key_text(subject.lemma_), key_text(subject.text)}
    if subject.lower_ == "one" and src["negative"]:
        sbj |= {"person", "human", "individual"}
    obj_words = {key_text(obj.lemma_), key_text(obj.text)}
    action = {key_text(verb.lemma_), key_text(verb.text)}
    action |= {"has", "had"} if verb.lemma_ == "have" else set()
    atoms = record["atoms"]
    arity = {}
    for atom in atoms:
        arity.setdefault(atom["predicate"], set()).add(len(atom["arguments"]))
    conflicts = sorted(name for name, lengths in arity.items() if len(lengths) > 1)
    if conflicts:
        return None, False, ["Inconsistent predicate arity: " + ", ".join(conflicts)]
    action_atoms = [a for a in atoms if key_text(a["predicate"]) in action and len(a["arguments"]) == 2]
    if not action_atoms:
        binary = any(len(atom["arguments"]) == 2 for atom in atoms)
        return None, None if binary else False, [
            "No binary predicate could be independently aligned to the core source relation." if binary else
            "The required binary source relation is absent from the formula."
        ]
    core = next((a for a in action_atoms if not any(
        eq["ast_path"].rsplit(".", 1)[0] in a["ast_path"] for eq in record["equalities"]
    )), action_atoms[0])
    x, y = core["arguments"]
    unary = [a for a in atoms if len(a["arguments"]) == 1]
    def names(term):
        return {key_text(a["predicate"]) for a in unary if a["arguments"][0] == term}
    sx, oy = names(x), names(y)
    if not (sx & sbj and oy & obj_words) and not (
        any(any(name.endswith(word) for word in sbj) for name in sx)
        and any(any(name.endswith(word) for word in obj_words) for name in oy)
    ):
        flipped = bool(sx & obj_words and oy & sbj and sbj.isdisjoint(obj_words))
        return None, False if flipped else None, [
            "Subject and object roles are reversed." if flipped else
            "Could not align the subject and object types to the core predicate arguments."
        ]
    if src["object_known"] is not True:
        return None, None, ["Object lemma has no independently confirmed local noun sense."]
    q = {entry["ast_path"]: entry["kind"] for entry in record["quantifiers"]}
    a, b = (q.get(term[1]) if term[0] == "bound" else None for term in (x, y))
    profile = {"roles": {"subject": x, "object": y, "predicate": core["predicate"],
                         "predicate_path": core["ast_path"]},
               "scope": None, "polarity": "negative" if sum(
                   core["ast_path"].startswith(neg["body"]) for neg in record["negations"]
               ) % 2 else "positive", "unique": False, "possessive": False}
    # Require qualifiers to attach to the corresponding variable, rather than
    # accepting a predicate solely because its name happens to occur.
    missing = []
    for role, words in src["qualifiers"]:
        typed = sx if role == "subject" else oy
        missing.extend(word for word in words if not any(key_text(word) in label for label in typed))
    if src["negative"] and not src["subject_no"]:
        return profile, None, ["This negative source construction needs a dedicated scope grammar."]
    if src["negative"] != (profile["polarity"] == "negative"):
        return profile, False, ["The core relation has the wrong polarity for this source."]
    # Analyze the two ordinary quantified structures without instantiating expected formulas.
    def has_atom(branch, term, vocabulary):
        return (branch[0] == "atom" and branch[2] == (term,) and
                any(key_text(branch[1]).endswith(word) for word in vocabulary))
    def subject_implication(branch):
        return branch[0] == "implies" and any(has_atom(node, x, sbj) for node in and_parts(branch[1]))
    if a == "forall" and b == "exists":
        if y[1].startswith(x[1]+".term") and tree[0] == "forall" and subject_implication(tree[2]):
            tail = tree[2][2]
            if tail[0] == "exists" and tail[1] == y[1]:
                profile["scope"] = "forall-exists"
        elif x[1].startswith(y[1]+".term") and tree[0] == "exists":
            if any(node[0] == "forall" and subject_implication(node[2]) for node in and_parts(tree[2])):
                profile["scope"] = "exists-forall"
    if src["negative"]:
        if tree[0] == "not" and tree[1][0] == "exists" and a == b == "exists":
            profile["scope"] = "no-subject-event"
        elif (tree[0] == "forall" and a == "forall" and b == "exists"
              and subject_implication(tree[2]) and tree[2][2][0] == "not"
              and tree[2][2][1][0] == "exists"):
            profile["scope"] = "no-subject-event"
        elif tree[0] == "exists":
            return profile, False, ["The sentence negates the subject event; the formula asserts an existential subject or object outside that negation."]
    # Structural verification of exactly-one witnesses is limited to an
    # equality consequent, guarded by the same object class and core relation.
    witness_parts = (and_parts(tree[2][2][2]) if profile["scope"] == "forall-exists"
                     else and_parts(tree[2]) if profile["scope"] == "exists-forall" else [])
    for eq in record["equalities"]:
        terms = eq["arguments"]
        if y not in terms:
            continue
        other = next((term for term in terms if term != y), None)
        if other is None or other[0] != "bound" or q.get(other[1]) != "forall":
            continue
        if eq["ast_path"] != other[1]+".term.second":
            continue
        guard = other[1]+".term.first"
        competitors = [a for a in action_atoms if a["arguments"] == (x, other)
                       and (a["ast_path"] == guard or a["ast_path"].startswith(guard+"."))]
        type_guard = any(a["arguments"] == (other,) and key_text(a["predicate"]) in oy and
                         (a["ast_path"] == guard or a["ast_path"].startswith(guard+".")) for a in unary)
        expected_guard = {("atom", a["predicate"], a["arguments"]) for a in competitors}
        expected_guard |= {("atom", a["predicate"], a["arguments"]) for a in unary
                           if a["arguments"] == (other,) and key_text(a["predicate"]) in oy}
        guarded_constraint = any(
            successor[0] == "forall" and successor[1] == other[1]
            and successor[2][0] == "implies"
            and set(and_parts(successor[2][1])) == expected_guard
            for subtree in witness_parts
            for successor in ([subtree] if subtree[0] != "forall" or subtree[1] != x[1]
                              else and_parts(subtree[2][2]) if subtree[2][0] == "implies" else [])
        )
        if competitors and type_guard and guarded_constraint:
            profile["unique"] = True
            break
    issues = ["Missing or misbound source qualifier: " + ", ".join(sorted(missing))] if missing else []
    if src["unique"] and not profile["unique"]:
        if not record["equalities"]:
            issues.append("Required uniqueness has no equality-based witness constraint; an existential or unary label alone does not express it.")
            profile["unique"] = None
            return profile, False if missing else None, issues
        profile["unique"] = None
        issues.append("Uniqueness scope or competitor restriction could not be verified.")
        return profile, False if missing else None, issues
    if missing:
        return profile, False, issues
    if src["qualifiers"]:
        return profile, None, ["Qualifier names align, but this source needs compositional modifier-role verification."]
    if (sx - sbj or oy - obj_words) and not src["qualifiers"]:
        return profile, None, ["Additional unary properties on the source roles were not independently grounded."]
    if src["possessive"]:
        poss = [a for a in atoms if key_text(a["predicate"]) in {"own", "possess", "belongsto", "has"}]
        profile["possessive"] = any(
            a["arguments"] == ((y, x) if key_text(a["predicate"]) == "belongsto" else (x, y))
            for a in poss
        )
        if poss and not profile["possessive"]:
            return profile, False, ["Possessive predicate binds the source roles in the wrong order or scope."]
        if not profile["possessive"]:
            return profile, None, ["The formula does not independently encode possession or contextual coreference."]
    if not profile["scope"] or not (src["universal"] or src["negative"]):
        return profile, None, ["Source quantifier/operator structure is outside the confirmed scope fragment."]
    if profile["scope"] == "no-subject-event":
        def negative_atoms(branch):
            if branch[0] == "exists":
                return negative_atoms(branch[2])
            if branch[0] == "and":
                return negative_atoms(branch[1]) + negative_atoms(branch[2])
            return [branch]

        if tree[0] == "not":
            positive = negative_atoms(tree[1])
        else:
            positive = and_parts(tree[2][1]) + negative_atoms(tree[2][2][1])
        if (len(positive) != 3 or any(node[0] != "atom" for node in positive)
                or not any(has_atom(node, x, sbj) for node in positive)
                or not any(has_atom(node, y, obj_words) for node in positive)
                or len(record["quantifiers"]) != 2 or len(record["negations"]) != 1):
            return profile, None, ["Nested negation operators or role restrictions need independent scope verification."]
    known = {key_text(core["predicate"])} | sx | oy
    known |= {key_text(v["predicate"]) for v in atoms if len(v["arguments"]) == 1
              and key_text(v["predicate"]) in oy}
    if src["possessive"]:
        known |= {"own", "possess", "belongsto", "has"}
    if any(key_text(a["predicate"]) not in known for a in atoms):
        return profile, None, ["Additional conditions could not be traced to the requirement."]
    if src["simple_scope"]:
        # For the supported unmodified source, constrain the whole formula,
        # including connectives and atomic argument roles.
        expected_tail = (tree[2][2][2] if profile["scope"] == "forall-exists"
                         else next(n[2][2] for n in and_parts(tree[2]) if n[0] == "forall"))
        expected_atoms = [node for node in and_parts(expected_tail) if node[0] == "atom"]
        if len(expected_atoms) != len(and_parts(expected_tail)) or not any(
            key_text(node[1]) in action and node[2] == (x, y) for node in expected_atoms
        ):
            return profile, None, ["The quantified action is not in the supported conjunctive scope."]
        if (len(atoms) != 3 or record["equalities"] or record["negations"]
                or not sx & sbj or not oy & obj_words):
            return profile, None, ["The scope alternation contains additional logical conditions."]
        if not any(has_atom(node, y, obj_words) for node in
                   (and_parts(expected_tail) if profile["scope"] == "forall-exists" else and_parts(tree[2]))):
            return profile, None, ["The object type does not restrict its existential witness."]
    return profile, True, ["Source roles, qualifiers, polarity and scoped witnesses are independently aligned."]


def canonical(tree, binders=()):
    def term(value):
        if value[0] == "bound":
            return ("bound", len(binders) - binders.index(value[1]) - 1)
        return value

    op = tree[0]
    if op in {"forall", "exists"}:
        return op, canonical(tree[2], binders + (tree[1],))
    if op == "not":
        child = tree[1]
        if child[0] in {"forall", "exists"}:
            flipped = "exists" if child[0] == "forall" else "forall"
            return canonical((flipped, child[1], ("not", child[2])), binders)
        if child[0] == "not":
            return canonical(child[1], binders)
        return op, canonical(child, binders)
    if op in {"and", "or"}:
        def parts(subtree):
            if subtree[0] == op:
                return parts(subtree[1]) + parts(subtree[2])
            return [canonical(subtree, binders)]
        return op, tuple(sorted(parts(tree)))
    if op == "atom":
        return op, tree[1], tuple(map(term, tree[2]))
    if op == "equal":
        return op, tuple(sorted(map(term, tree[1:])))
    return (op, *(canonical(child, binders) for child in tree[1:]))


def finite_witness(left, right, atoms):
    """Find a countermodel over at most two objects with a bounded search."""
    signatures = sorted({(a["predicate"], len(a["arguments"])) for a in atoms})

    def evaluate(tree, domain, env, relations):
        op = tree[0]
        if op in {"forall", "exists"}:
            values = (evaluate(tree[2], domain, {**env, tree[1]: x}, relations) for x in domain)
            return all(values) if op == "forall" else any(values)
        if op == "not":
            return not evaluate(tree[1], domain, env, relations)
        if op == "atom":
            args = tuple(env[value[1]] for value in tree[2])
            return (tree[1], args) in relations
        if op == "equal":
            return env[tree[1][1]] == env[tree[2][1]]
        a, b = (evaluate(subtree, domain, env, relations) for subtree in tree[1:])
        return {"and": a and b, "or": a or b, "implies": not a or b, "iff": a == b}[op]

    def closed_terms(tree):
        if tree[0] == "atom":
            return all(term[0] == "bound" for term in tree[2])
        if tree[0] == "equal":
            return all(term[0] == "bound" for term in tree[1:])
        return all(closed_terms(child) for child in (tree[2:] if tree[0] in {"forall", "exists"} else tree[1:]))

    if not (closed_terms(left) and closed_terms(right)):
        return None
    for n in (1, 2):
        domain = range(n)
        if sum(n**arity for _, arity in signatures) > 12:
            break
        cells = [(name, args) for name, arity in signatures for args in product(domain, repeat=arity)]
        for mask in range(1 << len(cells)):
            present = {cell for i, cell in enumerate(cells) if mask & (1 << i)}
            # Do not attest a source contrast solely by empty role classes.
            if any(arity == 1 and not any(p == name for p, _ in present)
                   for name, arity in signatures):
                continue
            results = [evaluate(t, domain, {}, present) for t in (left, right)]
            if results[0] != results[1]:
                return {"domain": list(domain), "true_atoms": sorted(present), "truth_values": results}
    return None


def aggregate(states):
    return False if False in states else True if states and all(v is True for v in states) else None



def scope_key(tree):
    # ¬∃x(A ∧ ¬B) ≡ ∀x(A → B). Only rewrite this exact guarded shape.
    if tree[0] == "not" and tree[1][0] == "exists":
        _, x, body = tree[1]
        if body[0] == "and":
            for guard, neg in (body[1:], body[1:][::-1]):
                if guard[0] == "atom" and neg[0] == "not":
                    return canonical(("forall", x, ("implies", guard, neg[1])))
    return canonical(tree)


def english_scope(text, nlp):
    # Require a complete clause. Capture all three roles, including passive order.
    if not nlp or not text or not text.isascii():
        return None
    line = " ".join(t.lemma_.lower() for t in nlp(text)).removesuffix(" .")
    sub, obj, verb = ("(?P<" + name + ">[a-z]+)" for name in ("subject", "object", "verb"))
    each, some = "(?:every|each|all)", "(?:a|an|some)"
    local = f"{each} {sub} {verb} {some} {obj}"
    patterns = [
        ("local", local),
        ("local", f"for {each} {sub} there be {some} {obj} (?:it|they) {verb}"),
        ("no-lack", f"no {sub} lack {some} {obj} (?:it|they) {verb}"),
        ("negative", f"no {sub} {verb} any {obj}"),
        ("shared", f"(?:one|a) (?:common|shared) {obj} be {verb} by all {sub}"),
        ("conflict", local + " and no (?P=subject) (?P=verb) any (?P=object)"),
    ]
    for kind, pattern in patterns:
        match = re.fullmatch(pattern, line)
        if match:
            return dict(scope=kind, **match.groupdict())
    return None


def match_scope(tree, record, roles):
    # Match the complete alpha-normalized AST, including argument indices.
    # Do not manufacture or parse a replacement Logic Sketch.
    if not roles:
        return None, None, "No complete controlled English role and scope match."
    def predicate(role, arity):
        names = {a["predicate"] for a in record["atoms"]
                 if len(a["arguments"]) == arity and a["predicate"].lower() == roles[role]}
        return next(iter(names)) if len(names) == 1 else None
    sub, obj, verb = predicate("subject", 1), predicate("object", 1), predicate("verb", 2)
    if not all((sub, obj, verb)) or sub == obj:
        return None, None, "Predicate identities or entity types unresolved."
    inner, outer = ("bound", 0), ("bound", 1)
    def atom(name, *args):
        return ("atom", name, args)
    def both(a, b):
        return ("and", tuple(sorted((a, b))))
    def guarded(tail):
        return ("forall", ("implies", atom(sub, inner), tail))
    event = ("exists", both(atom(obj, inner), atom(verb, outer, inner)))
    absent = ("forall", ("not", event[1]))  # canonical pushes negation through quantifiers
    shapes = {
        "local": guarded(event),
        "negative": guarded(absent),
        "shared": ("exists", both(atom(obj, inner), guarded(atom(verb, inner, outer)))),
        "conflict": guarded(both(event, absent)),
    }
    kind = next((k for k, shape in shapes.items() if scope_key(tree) == shape), None)
    if not kind:
        return None, None, "Unverified binding, scope or additional formula conditions."
    expected = "local" if roles["scope"] == "no-lack" else roles["scope"]
    return kind == expected, kind, f"Complete roles and argument bindings checked. Reading {expected}, AST {kind}."


def compare_readings(left, right, a, b):
    # D1 uses only correspondence and AST usability, never P or P2.
    rows = (left, right)
    checks = ["reading_alignment"]
    if not (a and b and all(row["prose_alignment"] == "supported" and
                            not row["formula"]["free"] for row in rows)):
        return None, None, checks, "D1 incomplete. Both closed formulas need verified Reading alignment."
    checks.append("canonical_equivalence")
    if scope_key(a) == scope_key(b):
        return False, None, checks, "Equivalent by alpha, conjunction or guarded negation normalization."
    atoms = [row["formula"]["atoms"] for row in rows]
    def signature(group):
        return {(x["predicate"], len(x["arguments"])) for x in group}
    if signature(atoms[0]) != signature(atoms[1]):
        return None, None, checks, "Predicate signatures differ. Naming alone is insufficient."
    checks.append("finite_countermodel")
    model = finite_witness(a, b, atoms[0] + atoms[1])
    if model and set(model["truth_values"]) == {True, False}:
        return True, model, checks, "Different truth values in a shared finite interpretation."
    return None, None, checks, "Bounded search inconclusive. No equivalence proof."


def inspect_semantic(requirement, parsed, items, evidence, parser):
    detail = evidence.setdefault("independent", {})
    detail.update(forms=[], pairs=[], readings=[], trigger_span=parsed.get("Minimal Trigger Span", ""))
    try:
        detail["logic_tool"] = {"nltk": version("nltk")}
        nlp = parser()
        doc = nlp(requirement)
        detail["source_tools"] = {"spacy": version("spacy"), "pipeline": nlp.meta["version"],
                                  "noun_inventory": "local Princeton WordNet"}
        src = frame(doc)
    except (ImportError, OSError, ValueError) as exc:
        detail["resource_error"] = f"{type(exc).__name__}: {exc}"
        nlp = src = None
    if src:
        role_tokens = [src[k] for k in ("subject", "object", "verb")] + src["quantifiers"]
        detail["source_frame"] = {
            "roles": {k: src[k].text for k in ("subject", "object", "verb")},
            "qualifiers": [[role, sorted(words)] for role, words in src["qualifiers"]],
            "quantifiers": [t.text for t in src["quantifiers"]],
            "object_known": src["object_known"],
            "coordinates": [sp for token in role_tokens for sp in source_spans(requirement, token.text)
                            if sp["char_start"] == token.idx],
        }
        evidence["anchors"] = [{"text": t.text, "start": t.idx, "end": t.idx+len(t), "role": "context"}
                               for t in role_tokens]
    ids = [item["reading_evidence"]["label"] for item in items]
    states, trees, profiles = [], [], []
    for i, item in enumerate(items, 1):
        label = item["reading_evidence"]["label"]
        raw, source, prose, extraction_note = select_formula(item, ids.count(label) > 1)
        warnings = [extraction_note] if extraction_note else []
        try:
            normalized, conversions = normalize_formula(raw, doc if nlp is not None else None)
            if source == "unknown":
                record, tree = {"parse_status": "unknown"}, None
            else:
                record, tree = parse_formula(normalized)
        except ImportError as exc:
            record, tree = {"parse_status": "unavailable", "reason": str(exc)}, None
        record.update(reading_id=f"E{i}", label=label, source=raw, formula_source=source, structure=tree,
                      normalized_input=normalized, conversions=conversions)
        if record.get("reason"):
            warnings.append(record["reason"])
        record["original_field_text"] = item["reading_evidence"].get("formula_input_text")
        record["extraction_status"] = ("extracted" if raw else source)
        grounded = aligned = profile = roles = None
        p1 = "No usable formula. " + record["parse_status"]
        p2 = "Source frame or usable formula unavailable."
        if tree and record["unsupported_nodes"]:
            p1 = "Unsupported AST nodes or undefined higher-order predicate."
            tree = None
        if tree:
            roles = english_scope(prose, nlp)
            aligned, _, p1 = match_scope(tree, record, roles)
            if record["free"]:
                aligned, p1 = False, "The supplied formula contains free variables."
            if src:
                profile, grounded, notes = formula_profile(tree, record, src)
                p2 = " ".join(notes)
                # Confirm an unmodified positive source independently of P1.
                source = english_scope(requirement, nlp)
                if source and source["scope"] == "local" and src["simple_scope"] and src["object_known"]:
                    source_match, shape, why = match_scope(tree, record, source)
                    if source_match is True and grounded is not False:
                        grounded, p2 = True, "Distributive source verified. " + why
                    elif shape == "conflict":
                        grounded, p2 = False, "Same subject requires and excludes an identical witness."
                    elif shape == "negative":
                        grounded, p2 = False, "Negative event conflicts with positive source."
                if roles and roles["scope"] == "conflict" and source and source["scope"] == "local":
                    grounded, p2 = False, "Reading requires and excludes the same event per subject."
        if ids.count(label) > 1 and aligned is not False:
            aligned, p1 = None, "Duplicate Reading label."
        warnings.extend([p1, p2])
        plausible = plausible_if(grounded is True, tree is not None, aligned is True,
                                 refuted=aligned is False or grounded is False)
        infos = {"reading_id": f"E{i}", "label": label, "original_reading": item["text"],
                 "prose": prose, "formula": record, "semantic_profile": profile,
                 "source_role_and_scope_alignment": DIMENSION_STATES[grounded],
                 "prose_alignment": DIMENSION_STATES[aligned], "plausibility": DIMENSION_STATES[plausible],
                 "diagnostics": warnings, "P1_reason": p1, "P2_reason": p2, "reading_roles": roles}
        detail["readings"].append(infos)
        detail["forms"].append(record)
        item["reading_evidence"]["semantic_verification"] = infos
        item["scope_order"] = profile["scope"] if profile else None
        states.append(plausible)
        trees.append(tree)
        profiles.append(profile)
    pairs = []
    for i, j in combinations(range(len(items)), 2):
        a, b = trees[i], trees[j]
        status, model, checks, notes = compare_readings(detail["readings"][i], detail["readings"][j], a, b)
        pairs.append(status)
        detail["pairs"].append({"reading_pair": [f"E{i+1}", f"E{j+1}"],
                                "distinctness": DIMENSION_STATES[status], "countermodel": model, "reason": notes,
                                "checks_executed": checks})
    evidence["checks"].update(plausibility=aggregate(states), distinctness=aggregate(pairs))
    if (src and src["simple_scope"] and pairs and all(pairs) and all(states)
            and all(profiles) and {p["scope"] for p in profiles} == {"forall-exists", "exists-forall"}):
        universal = next((t for t in src["quantifiers"] if t.lower_ in {"all", "every", "each"}), None)
        indefinite = next((t for t in src["quantifiers"] if t.lower_ in {"a", "an"}), None)
        if universal is not None and indefinite is not None and universal.i < indefinite.i:
            left, right = universal.idx + len(universal), indefinite.idx
            while left < right and requirement[left].isspace():
                left += 1
            while right > left and requirement[right-1].isspace():
                right -= 1
            def anchor(start, end, role):
                return {"text": requirement[start:end], "start": start, "end": end, "role": role}
            evidence["anchors"] = [
                anchor(universal.idx, universal.idx+len(universal), "trigger"),
                anchor(left, right, "connector"),
                anchor(indefinite.idx, indefinite.idx+len(indefinite), "trigger"),
            ]
            evidence["representation"] = "contiguous"
            evidence["difference"] = "Source-supported quantifier order with a finite countermodel."
    from .pd import finish
    finish(evidence)
