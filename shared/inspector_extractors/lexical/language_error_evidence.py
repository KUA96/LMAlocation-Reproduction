"""Validate existing Language Error readings with local tools and source roles."""
from difflib import SequenceMatcher
from importlib.metadata import version
from itertools import combinations
from .pd import plausible_if, distinct_if
import json
import os
import subprocess
from pathlib import Path
import re
from functools import lru_cache

from mechanisms.mechanism_1.interpretation_validation import DIMENSION_STATES, normalize, source_spans

FIX = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?Fix\s+([A-Z]+|\d+)(?:\*\*)?[ \t]*[:：](?:\*\*)?[ \t]*", re.I | re.M)
QUOTES = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
FOCUS = {"only", "just", "solely"}


def extract_items(parsed):
    raw = parsed.get("Fix Candidates", "")
    labels = list(FIX.finditer(raw))
    return [
        {"text": raw[m.end():labels[i+1].start() if i+1 < len(labels) else len(raw)].strip(),
         "reading_evidence": {"label": m[1].upper()}}
        for i, m in enumerate(labels)
    ]


def match_type(rule_id, category, issue):
    if issue == "misspelling" or "TYPOS" in category:
        return "spelling"
    if "AGREEMENT" in rule_id or rule_id in {
        "MANY_NN", "A_NNS", "PLURAL_VERB_AFTER_THIS",
        "NON3PRS_VERB", "HE_VERB_AGR", "CC_NNP_VBP",
    }:
        return "agreement"
    if "PUNCTUATION" in category or rule_id in {"DOUBLE_PUNCTUATION", "UNPAIRED_BRACKETS"}:
        return "punctuation"
    if any(term in rule_id for term in ("ARTICLE", "A_VS_AN", "PREPOSITION")):
        return "preposition-article"
    if "WORD_ORDER" in rule_id:
        return "word-order"
    if "MISSING_WORD" in rule_id:
        return "missing-word"
    if any(term in rule_id for term in ("TENSE", "VOICE")):
        return "tense-voice"
    return None


@lru_cache(maxsize=128)
def tool_matches(text):
    root = Path(__file__).resolve().parents[3] / "resources/runtime"
    directory = Path(os.environ.get("LTP_JAR_DIR_PATH") or
                     Path(os.environ.get("LTP_PATH") or root / "languagetool") / "LanguageTool-6.4")
    jar = directory / "languagetool-commandline.jar"
    runtimes = sorted(root.glob("java/*/bin/java.exe"))
    java = str(runtimes[0]) if runtimes else "java"
    if not jar.is_file():
        return {"status": "unavailable", "reason": "Existing local LanguageTool JAR unavailable.", "matches": []}
    try:
        proc = subprocess.run(
            [java, "-jar", str(jar), "-l", "en-US", "-c", "UTF-8", "--json", "-"],
            input=text, capture_output=True, encoding="utf-8", errors="replace",
            timeout=20, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        raw = json.loads(proc.stdout)
        result = []
        # Java offsets are UTF-16 code-unit offsets.
        def char_offset(offset):
            return len(text.encode("utf-16-le")[:2*offset].decode("utf-16-le", errors="ignore"))
        for m in raw["matches"]:
            rule = m["rule"]
            category = rule["category"]["id"]
            issue = rule["issueType"]
            left, right = char_offset(m["offset"]), char_offset(m["offset"] + m["length"])
            result.append({"rule": rule["id"], "category": category, "issue": issue,
                           "kind": match_type(rule["id"], category, issue),
                           "text": text[left:right], "char_start": left, "char_end": right,
                           "coordinates": [s for s in source_spans(text, text[left:right])
                                           if s["char_start"] == left] if right > left else [],
                           "message": m["message"], "replacements": [v["value"] for v in m["replacements"]]})
        return {"status": "available", "engine": raw["software"], "source": str(jar), "matches": result}
    except FileNotFoundError as exc:
        return {"status": "unavailable", "reason": str(exc), "matches": []}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        return {"status": "query_failed", "reason": f"{type(exc).__name__}: {exc}",
                "stderr": getattr(exc, "stderr", None), "matches": []}


def coords(token):
    return {"text": token.text, "char_start": token.idx, "char_end": token.idx+len(token),
            "token_start": token.i, "token_end": token.i+1}


def dependencies(doc):
    return [dict(coords(t), lemma=t.lemma_, pos=t.pos_, tag=t.tag_, dependency=t.dep_,
                 morphology=t.morph.to_dict(), head=t.head.i) for t in doc]


def rules(doc):
    definite, cautions = [], []
    for t in doc:
        if t.tag_ == "VBZ" and any(c.dep_ == "nsubj" and "Plur" in c.morph.get("Number") for c in t.children):
            definite.append(dict(coords(t), kind="agreement", rule="plural_subject_singular_present"))
        if t.pos_ == "NOUN" and t.tag_ == "NN" and any(
            c.lower_ in {"few", "many", "several", "both"} for c in t.children
        ):
            definite.append(dict(coords(t), kind="agreement", rule="plural_quantifier_singular_noun"))
        if t.lower_ == "their" and t.dep_ == "poss":
            cautions.append(dict(coords(t), kind="agreement", rule="possessive_number_unresolved",
                                 reason="Singular they and an external possessor cannot be excluded from morphosyntax alone."))
    return definite, cautions


def proposition(doc):
    sentences = list(doc.sents)
    if len(sentences) != 1:
        return None
    root = sentences[0].root
    if root.pos_ not in {"VERB", "AUX"}:
        return None

    def noun(t):
        modifiers = tuple(sorted(c.lemma_.casefold() for c in t.children if c.dep_ in {"amod", "compound", "nummod", "det"}
                                 and c.lower_ not in {"a", "an", "the", "own"}))
        possession = tuple(c.lower_ for c in t.children if c.dep_ == "poss")
        return {"lemma": t.lemma_.casefold(), "surface": t.text, "modifiers": modifiers, "possession": possession,
                "number": t.morph.get("Number"), "coordinates": coords(t)}

    subjects = [noun(t) for t in root.children if t.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}]
    objects = [noun(t) for t in root.children if t.dep_ in {"obj", "dobj"}]
    if len(subjects) != 1:
        return None
    passive = any(t.dep_ in {"auxpass", "aux:pass", "nsubjpass", "nsubj:pass"} for t in root.children)
    roles = {}
    for adp in root.children:
        if adp.dep_ in {"prep", "agent"}:
            for t in adp.children:
                if t.dep_ == "pobj":
                    roles.setdefault(adp.lemma_.lower(), []).append(noun(t))
    return {"subject": subjects[0], "action": root.lemma_.casefold(), "action_coordinates": coords(root),
            "agent": (roles.get("by") or [None])[0] if passive else subjects[0],
            "patient": subjects[0] if passive else objects[0] if len(objects) == 1 else None,
            "objects": objects, "prepositional_roles": roles, "voice": "passive" if passive else "active",
            "tense": sorted({tense for t in [root, *root.children] if t == root or t.dep_ in {"aux", "auxpass"}
                             for tense in t.morph.get("Tense")}),
            "focus": [{"word": t.lower_, "head": t.head.lemma_.casefold(), "attachment": t.head.dep_}
                      for t in doc if t.lower_ in FOCUS],
            "negation": any(t.dep_ == "neg" for t in doc),
            "conditions": [t.text for t in doc if t.dep_ in {"advcl", "ccomp", "mark", "conj"}],
            "extra_adverbs": [t.lower_ for t in root.children if t.dep_ == "advmod" and t.lower_ not in FOCUS]}


def role_key(role):
    return (role["lemma"], tuple(role["modifiers"])) if role else None


def proposition_key(p):
    if not p:
        return None
    return {"subject": role_key(p["subject"]), "agent": role_key(p["agent"]), "patient": role_key(p["patient"]),
            "action": p["action"], "relations": {key: list(map(role_key, roles)) for key, roles in p["prepositional_roles"].items()},
            "possessors": [list(role["possession"]) for role in [p["subject"], *p["objects"]]],
            "focus": p["focus"], "negation": p["negation"], "conditions": p["conditions"],
            "voice": p["voice"], "tense": p["tense"], "adverbs": p["extra_adverbs"]}


def recover_fixes(text, nlp, source=None, positions=()):
    """Record all options. A fragment without a unique edit is not a sentence."""
    clean = re.sub(r"\*\*(.+?)\*\*|__([^_]+)__|`([^`]+)`",
                   lambda m: next(v for v in m.groups() if v), text).strip()
    options = []
    candidates = []
    def keep(value, origin, fragment, edit=None):
        value = value.strip()
        doc = nlp(value)
        meaning = proposition(doc)
        usable = bool(meaning and not re.search(r"\w/\w", value))
        options.append(dict(origin=origin, fragment=fragment, text=value, edit=edit, parsed=usable))
        if usable:
            candidates.append((value, doc, meaning))

    # Quoted substitutions in trailing commentary are not complete alternatives.
    main = re.split(r"(?<=[.!?])\s*[（(](?=[\u3400-\u9fff])", clean, maxsplit=1)[0]
    parts = re.split(r"\s+/\s+|(?<=[.!?])\s*(?:或(?:者)?|\bor\b)\s*|\n+", main, flags=re.I)
    ambiguous = len(parts) > 1
    for part in parts:
        if not part.strip():
            continue
        for hit in re.finditer(r'[（(]\s*(?:或|or\b)\s*["“]([^"”]+)["”]\s*[）)]', part, re.I):
            options.append(dict(origin="alternative_fragment", fragment=hit[0], text=hit[1], parsed=False))
            ambiguous = True
        quoted = [m[1] or m[2] for m in QUOTES.finditer(part)]
        tail = re.split(r"(?:：|得到|修正后为|corrected sentence:)\s*", part, flags=re.I)[-1].strip()
        if not re.search(r"[\u3400-\u9fff]", tail) and not re.match(
                r"(?:replace|change|substitute|use)\b", tail, re.I):
            value = tail.strip(' "“”')
            keep(value, "sentence", part)
            if options[-1]["parsed"]:
                continue
        before = len(candidates)
        for phrase in quoted:
            if re.search(r"[.!?]$|\s", phrase):
                keep(phrase, "quoted", part)
        if len(candidates) > before or source is None or len(positions) != 1:
            continue
        pos = positions[0]
        start, end = pos["char_start"], pos["char_end"]
        change = re.fullmatch(
            r'(?:将|把|replace|change)\s*["“]([^"”]+)["”]\s*(?:改为|更正为|with|to)\s*["“]([^"”]+)["”][。.]?',
            part.strip(), re.I)
        if change and change[1] == source.text[start:end]:
            replacement = change[2]
        elif re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+)*", part.strip()):
            # A bare auxiliary phrase is safe only with the identical adjacent
            # modal as a left anchor. Replace that modal and the trigger once.
            words = part.strip().split()
            idx = pos["token_start"]
            if (not idx or len(words) < 2 or source[idx-1].tag_ != "MD"
                    or source[idx-1].lower_ != words[0].lower()):
                continue
            start = source[idx-1].idx
            replacement = source[idx-1].text + " " + " ".join(words[1:])
        else:
            continue
        if re.search(r"\b(?:and|or)\b|[/或]", replacement, re.I):
            ambiguous = True
            options.append(dict(origin="unresolved_edit", fragment=part, text=replacement, parsed=False))
            continue
        keep(source.text[:start] + replacement + source.text[end:], "unique_edit", part,
             dict(char_start=start, char_end=end, before=source.text[start:end], after=replacement))
    return candidates, options, ambiguous or len(candidates) > 1


def candidate_sentences(text, nlp):
    return recover_fixes(text, nlp)[0]


def compare_source(original, revised, confirmed):
    if not original or not revised:
        return None, [], ["Complete source/candidate roles are unavailable."]
    a, b = proposition_key(original), proposition_key(revised)
    if (a["subject"] != b["subject"] or a["agent"] != b["agent"] or a["patient"] != b["patient"]
            or a["relations"] != b["relations"] or a["action"] != b["action"]):
        if "spelling" in confirmed:
            return None, [], ["Typed roles changed; spelling alignment needs independent entity-level corroboration."]
        if (a["agent"] != b["agent"] or a["patient"] != b["patient"]
                or a["action"] != b["action"] or a["relations"] != b["relations"]):
            return False, [], ["The candidate changes a source actor, action, patient or participant relationship."]
        return None, [], ["The full subject description is not independently aligned."]
    if a["negation"] != b["negation"] or a["conditions"] != b["conditions"]:
        return False, [], ["The candidate changes negation or a source condition."]
    if a["conditions"] or b["conditions"]:
        return None, [], ["Embedded or coordinated clauses need full role alignment beyond the supported main-clause fragment."]
    if a["voice"] != b["voice"] or a["tense"] != b["tense"] or a["focus"] != b["focus"] or a["adverbs"] != b["adverbs"]:
        return None, [], ["The candidate changes voice, tense, focus or modification beyond proved morphology."]
    if a["possessors"] != b["possessors"]:
        unambiguous = all(p not in {"their", "his", "her", "its"} for role in a["possessors"] for p in role)
        return False if unambiguous else None, [], ["The candidate changes a possessor binding not licensed by source evidence."]
    return True, [{"source": "requirement", "role": "subject", **original["subject"]["coordinates"]},
                  {"source": "requirement", "role": "predicate", **original["action_coordinates"]}], [
                      "The bounded role/constraint comparison preserves the source proposition."]


def focus_only(source, doc, claimed, found):
    if not source or not source["focus"] or claimed != "word-order" or found or not source["objects"]:
        return False
    root = list(doc.sents)[0].root
    subj = source["subject"]["coordinates"]["token_start"]
    obj = source["objects"][0]["coordinates"]["token_start"]
    return subj < root.i < obj and any(t.lower_ in FOCUS and t.dep_ == "advmod" and
        t.head == root and subj < t.i < root.i for t in doc)


def aligned_edits(source, candidate):
    before = [t.text.casefold() for t in source]
    after = [t.text.casefold() for t in candidate]
    return [{
        "source_tokens": list(range(lo, hi)), "candidate_tokens": list(range(left, right)),
        "before": [coords(t) for t in source[lo:hi]], "after": [coords(t) for t in candidate[left:right]],
    } for op, lo, hi, left, right in SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes() if op != "equal"]


def licensed_polarity_edit(doc, revised, source, semantics, edits, finding_list):
    """Recognize controlled present-state ambiguity in an independently flagged typo."""
    if not source or not semantics or len(edits) != 1 or source["action"] != "be":
        return None
    edit = edits[0]
    if len(edit["source_tokens"]) != 1 or len(edit["candidate_tokens"]) != 1:
        return None
    before, after = doc[edit["source_tokens"][0]], revised[edit["candidate_tokens"][0]]
    operators = {"not": "neg", "now": "advmod"}
    if after.lower_ not in operators or after.dep_ != operators[after.lower_]:
        return None
    if (before.dep_ != "advmod" or before.head.dep_ != "ROOT" or after.head.dep_ != "ROOT"
            or source["tense"] != ["Pres"] or source["negation"] or source["conditions"]
            or source["extra_adverbs"] != [before.lower_]):
        return None
    # The two repairs must leave the same overt state complement in place.
    complements = {"acomp", "oprd", "attr"}
    repair_states = [t for t in after.head.children if t.pos_ == "ADJ" and t.dep_ in complements]
    if len(repair_states) != 1:
        return None
    repair_state = repair_states[0]
    # A typo may attract the source parser's complement edge. The unchanged
    # token must still be independently aligned to the licensed state slot.
    original = doc[repair_state.i]
    if (original.text.casefold() != repair_state.text.casefold() or original.pos_ != "ADJ"
            or original.dep_ not in complements or original.head not in {before.head, before}):
        return None
    matching = next((hit for hit in finding_list if hit["kind"] == "spelling"
                     and hit["char_start"] == before.idx and hit["char_end"] == before.idx+len(before)
                     and after.lower_ in {word.casefold() for word in hit["replacements"]}), None)
    if matching is None:
        return None
    return {"position": coords(before), "asserted_state": repair_state.lemma_.casefold(),
            "replacement": after.lower_, "rule": matching["rule"]}


def polarity_contrast(left, right, a, b):
    if not left or not right or not a or not b:
        return False
    stable = lambda key: {name: value for name, value in key.items()
                          if name not in {"negation", "adverbs"}}
    return (left["position"] == right["position"]
            and left["asserted_state"] == right["asserted_state"]
            and {left["replacement"], right["replacement"]} == {"not", "now"}
            and a["negation"] != b["negation"] and stable(a) == stable(b))


def aggregate(values):
    return False if False in values else True if values and all(v is True for v in values) else None


def inspect_language_error(requirement, parsed, items, evidence, parser):
    detail = evidence.setdefault("independent", {})
    trigger = parsed.get("Minimal Trigger Span", "").strip(' "“”')
    error_category = parsed.get("Error Category", "")
    category = re.sub(r"[ _]+", "-", error_category.strip().casefold())
    positions = [s for s in source_spans(requirement, trigger) if s["token_aligned"]] if trigger else []
    detail.update(original_requirement=requirement, original_trigger=trigger, error_category=error_category,
                  interpretations=[], pairwise_distinctness=[], diagnostics=[])
    try:
        nlp = parser()
        doc = nlp(requirement)
    except (ImportError, OSError, ValueError) as exc:
        detail["diagnostics"].append(f"Parser unavailable: {exc}")
        from .pd import unavailable
        detail["resource_error"] = detail["diagnostics"][-1]
        return unavailable(evidence, items, "pairwise_distinctness")
    source = proposition(doc)
    source_tool = tool_matches(requirement)
    definite, cautions = rules(doc)
    grammar_matches = [m for m in source_tool["matches"] if m["kind"] and
                       m["issue"] in {"grammar", "misspelling", "typographical"}]
    confirmed = definite + grammar_matches
    kinds = {m["kind"] for m in confirmed}
    def at_trigger(match):
        return any(m["char_start"] < match["char_end"] and match["char_start"] < m["char_end"]
                   for m in positions)
    trigger_findings = [m for m in confirmed if at_trigger(m)]
    only_focus = focus_only(source, doc, category, trigger_findings)
    detail["parser"] = {"spacy": version("spacy"), "model": nlp.meta["version"],
                        "srl": "dependency-derived roles; no independent SRL model"}
    detail["error_evidence"] = {
        "trigger_coordinates": positions, "language_tool": source_tool, "rules": definite, "cautions": cautions,
        "at_trigger": trigger_findings, "detected_categories": sorted(kinds),
        "category_status": ("contradicted" if only_focus else
                            "supported" if any(m["kind"] == category for m in trigger_findings) else "unknown"),
        "diagnostics": (["Normal preverbal focus with independently ordered subject, verb and object."]
                        if only_focus else ["Claimed category does not match the detected trigger evidence."]
                        if trigger_findings and not any(m["kind"] == category for m in trigger_findings) else []),
    }
    detail["source_dependencies"] = dependencies(doc)
    detail["source_semantic_roles"] = source
    states, grounds, propositions, polarity_edits = [], [], [], []
    for i, item in enumerate(items, 1):
        text = item["text"]
        declared_sentence = item.get("candidate_sentence_claim")
        supplied = declared_sentence if isinstance(declared_sentence, str) and declared_sentence.strip() else text
        candidates, options, ambiguous = recover_fixes(supplied, nlp, doc, positions)
        target = candidates[0] if len(candidates) == 1 and not ambiguous else None
        provisional = None
        grounded = None
        notes = []
        edit_log, role_source, polarity_edit = [], [], None
        candidate_rules, candidate_tool = [], {"status": "not_run", "matches": []}
        if not target:
            notes.append("The response contains no unique complete candidate sentence; instructions/options were not applied.")
        else:
            revised, candidate_doc, semantics = target
            candidate_tool = tool_matches(revised)
            candidate_rules, _ = rules(candidate_doc)
            edit_log = aligned_edits(doc, candidate_doc)
            polarity_edit = licensed_polarity_edit(doc, candidate_doc, source, semantics,
                                                  edit_log, trigger_findings)
            comparison = dict(source, negation=semantics["negation"],
                              extra_adverbs=semantics["extra_adverbs"]) if polarity_edit else source
            alignment, role_source, notes = compare_source(comparison, semantics, kinds)
            # A parser assigning a different lemma to an unverified spelling
            # edit at the error locus cannot establish a new business action.
            if (alignment is False and category == "spelling" and not trigger_findings
                    and source and len(positions) == len(edit_log) == 1
                    and len(edit_log[0]["before"]) == len(edit_log[0]["after"]) == 1
                    and source["action_coordinates"]["char_start"] == positions[0]["char_start"]
                    == edit_log[0]["before"][0]["char_start"]
                    and source["action"] != semantics["action"]
                    and role_key(source["agent"]) == role_key(semantics["agent"])
                    and role_key(source["patient"]) == role_key(semantics["patient"])):
                alignment = None
                notes.append("Unconfirmed spelling edit changes the trigger lemma; action identity unresolved.")
            if polarity_edit:
                notes.append("Local spelling evidence licenses this operator while the overt state and participant stay fixed.")
            grounded = alignment if len(positions) == 1 else None
            if trigger and not positions:
                grounded = None
                notes.append("The declared trigger lacks a unique aligned source position.")
            on_target = any(
                any(span["char_start"] < pos["char_end"] and pos["char_start"] < span["char_end"]
                    for pos in positions for span in edit["before"])
                for edit in edit_log
            )
            if not on_target and not only_focus:
                if grounded is True:
                    grounded = None
                notes.append("No candidate edit was independently aligned to the declared trigger.")
            if only_focus:
                provisional = False
                notes.append("Normal preverbal focus is not evidence for the claimed word-order error.")
            elif grounded is False or candidate_rules:
                provisional = False
                if candidate_rules:
                    notes.append("Independent candidate-side grammar rules found an unresolved error.")
            elif trigger_findings and on_target and grounded is True and candidate_tool["status"] == "available":
                unrelated = [
                    edit for edit in edit_log
                    if not any(span["char_start"] < finding["char_end"] and finding["char_start"] < span["char_end"]
                               for finding in confirmed for span in edit["before"])
                    and any(normalize(token["text"]) not in {"", "own"}
                            for token in edit["before"] + edit["after"])
                ]
                unresolved = [m for m in candidate_tool["matches"] if m["kind"] and
                              m["issue"] in {"grammar", "misspelling", "typographical"}]
                if unrelated:
                    notes.append("Additional edits lack independent error evidence.")
                elif not unresolved:
                    provisional = True
                    notes.append("The candidate resolves independently detected morphology while retaining grounded roles.")
                else:
                    notes.append("Candidate-side tool findings require further verification.")
            else:
                notes.append("Insufficient positive trigger evidence, candidate grammar or source role preservation.")
        confirmed_type = any(m["kind"] == category for m in trigger_findings)
        if provisional is True and not confirmed_type:
            notes.append("The asserted error category is not verified at the edit.")
        provisional = plausible_if(
            len(positions) == 1 and grounded is True, target and confirmed_type,
            provisional is True, refuted=bool(target and provisional is False),
            unresolved=ambiguous)
        role_view = target[2] if target else None
        row = {
            "interpretation_id": f"E{i}", "original_interpretation": text,
            "candidate_sentence": target[0] if target else None,
            "candidate_sentence_options": [value for value, _, _ in candidates],
            "recovery": options, "multiple_options": ambiguous,
            "linguistic_evidence": {"candidate_language_tool": candidate_tool, "candidate_rules": candidate_rules},
            "syntactic_evidence": dependencies(target[1]) if target else [],
            "semantic_roles": role_view, "licensed_polarity_edit": polarity_edit,
            "source_alignment": {"explicit": role_source, "edits": edit_log,
                                 "hypothetical": [note for note in notes if "possessor" in note],
                                 "unsupported": [note for note in notes if "insufficient" in note.lower()]},
            "plausibility": DIMENSION_STATES[provisional],
            "evidence": notes, "diagnostics": notes,
        }
        detail["interpretations"].append(row)
        item.setdefault("reading_evidence", {})["language_error_verification"] = row
        states.append(provisional)
        grounds.append(grounded)
        propositions.append(proposition_key(role_view))
        polarity_edits.append(polarity_edit)
    differences = []
    for i, j in combinations(range(len(items)), 2):
        a, b = propositions[i], propositions[j]
        comparable = a is not None and b is not None
        eligible = comparable
        def differs(key):
            return a[key] != b[key] if comparable else None
        same = a == b if comparable else None
        positive_difference = eligible and polarity_contrast(polarity_edits[i], polarity_edits[j], a, b)
        difference = distinct_if(comparable, len(positions) == 1, positive_difference,
                                 same and not a.get("conditions"))
        reason = ("Extracted operator alternatives affirm and negate the same present state."
                  if difference is True else "Extracted candidates preserve the same bounded proposition." if difference is False else
                  "The two bounded propositions are not both available."
                  if not eligible else "Different proposition fields do not alone establish semantic non-equivalence.")
        clear_role_change = comparable and any(
            differs(key) for key in ("agent", "patient", "action", "relations", "possessors")
        )
        detail["pairwise_distinctness"].append({
            "interpretation_pair": [f"E{i+1}", f"E{j+1}"], "eligible": eligible,
            "subject_difference": differs("subject"), "agent_difference": differs("agent"),
            "patient_difference": differs("patient"), "possessor_difference": differs("possessors"),
            "relation_difference": differs("relations"), "proposition_difference": True if positive_difference or clear_role_change else False if same else None,
            "distinctness": DIMENSION_STATES[difference], "evidence": reason,
        })
        differences.append(difference)
    evidence["checks"].update(plausibility=aggregate(states), 
                              distinctness=aggregate(differences))
    if aggregate(grounds) is True and len(positions) == 1:
        anchor = positions[0]
        evidence["anchors"] = [{"text": anchor["text"], "start": anchor["char_start"],
                                "end": anchor["char_end"], "role": "context"}]
    detail["plausibility"] = DIMENSION_STATES[evidence["checks"]["plausibility"]]
    from .pd import finish
    finish(evidence)
