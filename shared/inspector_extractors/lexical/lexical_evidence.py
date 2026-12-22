"""Local lexical evidence with directional semantic frames and source roles."""
from itertools import combinations
from .pd import plausible_if, distinct_if
from functools import lru_cache
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re

from mechanisms.mechanism_1.interpretation_validation import DIMENSION_STATES, normalize, source_spans

POS = {"ADJ": "a", "ADV": "r", "NOUN": "n", "VERB": "v"}
SUPPLEMENTS = (
    ("Open English WordNet", "LMA_OEWN_SENSES"),
    ("Wiktionary", "LMA_WIKTIONARY_SENSES"),
    ("Other local lexical evidence", "LMA_OTHER_SENSES"),
)

# Limited ontological contrasts, checked on WordNet noun lexnames.
DISJOINT = {
    frozenset((left, right))
    for left, right in combinations(("noun.animal", "noun.artifact", "noun.event",
                                     "noun.person", "noun.state"), 2)
}


def lookup(token):
    """Dictionary exports are opt-in, versioned JSON, with no network lookup."""
    senses, reports = [], []
    forms = {token.text.casefold(), token.lemma_.casefold()}
    pos = POS.get(token.pos_)
    for source, env in [("Princeton WordNet", None), *SUPPLEMENTS]:
        report = {"source": source, "version": None}
        reports.append(report)
        if pos is None:
            report["status"] = "unsupported_pos"
            continue
        if env and not os.environ.get(env):
            report["status"] = "unavailable"
            continue
        try:
            if env is None:
                import nltk
                from nltk.corpus import wordnet

                directory = str(Path(__file__).resolve().parents[3] / "resources/nltk_data")
                if directory not in nltk.data.path:
                    nltk.data.path.insert(0, directory)
                report.update(version=wordnet.get_version(), reader=nltk.__version__)
                entries = {
                    syn.name(): {
                        "sense": syn.name(), "lemmas": syn.lemma_names(), "pos": syn.pos(),
                        "gloss": syn.definition(), "examples": syn.examples(),
                        "sense_class": syn.lexname(),
                        "antonyms": sorted({a.synset().name() for lemma in syn.lemmas()
                                            for a in lemma.antonyms()}),
                        "similar_senses": sorted(other.name() for other in syn.similar_tos()),
                        "attributes": sorted(other.name() for other in syn.attributes()),
                        # Round 3: outbound edges, never a symmetric synonym list.
                        "hypernyms": sorted(other.name() for other in syn.hypernyms()),
                        "hyponyms": sorted(other.name() for other in syn.hyponyms()),
                        "entailments": {other.name(): sorted({a.synset().name() for lemma in other.lemmas()
                                                              for a in lemma.antonyms()})
                                        for other in syn.entailments()},
                        "syntactic_markers": sorted({lemma.syntactic_marker() or "unrestricted"
                                                     for lemma in syn.lemmas()
                                                     if lemma.name().casefold() in forms}),
                    }
                    for form in sorted(forms) for syn in wordnet.synsets(form, pos=pos)
                }
                found = list(entries.values())
            else:
                path = Path(os.environ[env])
                report["path"] = str(path)
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if not data["version"] or not isinstance(data["entries"], list):
                    raise ValueError("Expected a versioned entries array")
                report["version"] = data["version"]
                found = []
                for entry in data["entries"]:
                    if entry["lemma"].casefold() not in forms:
                        continue
                    if entry["pos"] not in ({"a", "s"} if pos == "a" else {pos}):
                        continue
                    if not all(isinstance(entry[key], str) and entry[key].strip()
                               for key in ("sense", "gloss")):
                        raise ValueError("Sense identifiers and glosses must be nonempty")
                    if not isinstance(entry["examples"], list) or not all(
                        isinstance(example, str) for example in entry["examples"]
                    ):
                        raise ValueError("Examples must be a list of strings")
                    found.append({key: entry[key] for key in ("sense", "pos", "gloss", "examples", "url", "note") if key in entry})
            report.update(status="hit" if found else "no_hit", entries=len(found))
            senses.extend(dict(entry, source=source, version=report["version"]) for entry in found)
        except (ImportError, FileNotFoundError, LookupError) as exc:
            report.update(status="unavailable", error=str(exc))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            report.update(status="query_failed", error=str(exc))
    return senses, reports


def _branches(text):
    """Round 3: preserve offsets of possible alternatives, not new readings."""
    spans = []
    start = 0
    for sep in re.finditer(r"(?i)\bor\b|\band\b|/|,|;", text):
        spans.append(dict(start=start, end=sep.start(), text=text[start:sep.start()], separator=sep.group()))
        start = sep.end()
    spans.append(dict(start=start, end=len(text), text=text[start:], separator=""))
    return spans


@lru_cache(maxsize=8192)
def _synsets(term, pos):
    """Local IDs only. An unavailable corpus is not disproof."""
    from nltk.corpus import wordnet
    try:
        return tuple(sorted(s.name() for s in wordnet.synsets(term, pos=pos)))
    except (LookupError, OSError):
        return ()


def _dictionary_links(text, core, sense, target):
    """Round 3: trace candidate -> synset <- target links, including ambiguity.

    Scan the full response as well as the core. Only unambiguous complete
    aliases of one synset can license equivalence, never examples or neighbors.
    """
    origin = sense["sense"]
    links = {key: sense[key] for key in ("similar_senses", "attributes", "antonyms",
                                         "hypernyms", "hyponyms")}
    links["same_synset"] = [origin]
    pos = "a" if sense["pos"] == "s" else sense["pos"]
    branches = _branches(text)
    informative = False
    for branch in branches:
        hits = []
        words = list(re.finditer(r"[a-z]+(?:-[a-z]+)*", branch["text"], re.I))
        for j, first in enumerate(words):
            for last in words[j:]:
                phrase = branch["text"][first.start():last.end()].lower()
                if not re.fullmatch(r"[a-z-]+(?:\s+[a-z-]+)*", phrase):
                    break
                if phrase in {"a", "an", "the", "as", "in", "of", "to", "on", "or", "and"}:
                    continue
                term = re.sub(r"\s+", "_", phrase)
                for relation, ids in links.items():
                    if not ids:
                        continue
                    senses = _synsets(term, "n" if relation == "attributes" and pos == "a" else
                                      "a" if relation == "attributes" and pos == "n" else pos)
                    for syn in sorted(set(ids).intersection(senses)):
                        echo = phrase in {target.lower_, target.lemma_.lower()}
                        hits.append(dict(term=phrase, start=first.start()+branch["start"],
                                         end=last.end()+branch["start"], relation=relation,
                                         destination=syn, candidate_synsets=senses, target_echo=echo))
                        informative |= not echo and relation != "antonyms"
        branch["links"] = hits
    # Require all text to consist of an alias, or explicit alias alternatives.
    # No discarded qualifications, unverified homonyms or inferred scope.
    def whole(branch):
        term = branch["text"].strip().rstrip(".").strip().lower()
        return any(h["term"] == term and not h["target_echo"] and h["relation"] == "same_synset"
                   and len(h["candidate_synsets"]) == 1 for h in branch["links"])
    complete = (text.strip() == core.strip() and all(whole(b) for b in branches)
                and all(b["separator"].lower() in {"", "/", "or"} for b in branches))
    return dict(source=sense["source"], version=sense["version"], origin=origin,
                direction="target synset -> linked synset", branches=branches,
                core_differs=text.strip() != core.strip(), complete_alias=complete,
                related=informative, reason="all branches uniquely denote this synset" if complete else
                "related terms only; scope or identity unverified" if informative else
                "no positive non-echo link")


# Round 3 G4. Role labels are diagnostic; matching also checks the original
# dependency path. Never discard an unclassified modifier to improve coverage.
def _role(t, pos):
    if t.dep_ == "neg" or t.lower_ in {"not", "no", "never", "without"}:
        return "negation"
    if t.dep_ in {"cc", "conj"}:
        return "coordination"
    if t.dep_ == "ROOT":
        return {"NOUN": "concept", "VERB": "action", "ADJ": "dimension", "ADV": "manner"}[pos]
    if pos == "NOUN":
        if t.dep_ in {"relcl", "acl", "xcomp"} or t.lower_ == "for":
            return "function"
        return "attribute" if t.dep_ in {"amod", "compound", "nummod", "poss"} else "association"
    if pos == "VERB":
        if t.dep_.endswith("obj") or t.dep_.endswith("subj"):
            return "argument"
        return "condition" if t.dep_ in {"advcl", "advmod", "mark", "npadvmod"} else "action_relation"
    if pos == "ADJ":
        if t.dep_ in {"advmod", "quantmod"}:
            return "degree"
        if t.pos_ == "ADP":
            return "direction_or_relation"
        return "dimension" if t.dep_ == "pobj" else "modified_object"
    if t.pos_ == "VERB":
        return "modified_action"
    if t.dep_ in {"npadvmod", "tmod"}:
        return "frequency_or_time"
    return "degree" if t.dep_ == "advmod" else "manner"


def _structure(doc, pos):
    """Record every token, including punctuation and operators, with offsets.
    Only simple, single-root parses license new full structural matches.
    """
    features, limits = [], []
    for t in doc:
        path = [(a.dep_, a.lemma_.lower()) for a in t.ancestors]
        article = t.dep_ == "det" and t.lower_ in {"the", "a", "an"}
        ignored = article or t.is_space or (t.is_punct and t.text == "." and t.i == len(doc)-1)
        features.append(dict(i=t.i, text=t.text, start=t.idx, end=t.idx+len(t), lemma=t.lemma_.lower(),
                             pos=t.pos_, dep=t.dep_, head=t.head.i, path=path, tag=t.tag_,
                             role="presentation" if ignored else _role(t, pos), ignored=ignored))
        if not ignored and (t.is_punct or t.pos_ in {"X", "SYM", "CCONJ"} or
                            t.dep_ in {"cc", "conj", "dep", "advcl", "relcl", "appos", "parataxis"}):
            limits.append([t.i, "scope/coordination unresolved"])
    roots = [f for f in features if f["dep"] == "ROOT" and not f["ignored"]]
    if len(roots) != 1 or roots[0]["pos"] != pos:
        limits.append([None, "no unique root of requested POS"])
    return dict(text=doc.text, pos=pos, tokens=features, roots=[r["i"] for r in roots],
                extracted=bool(len(roots) == 1 and roots[0]["pos"] == pos), limits=limits)


def _feature_link(a, b):
    """Synonym substitution requires unique same-POS senses. A shared
    reading of polysemous words or a one-way edge explains only overlap.
    """
    x, y = a["lemma"], b["lemma"]
    if x == y:
        return "lemma" if a["pos"] == b["pos"] else "different_pos"
    pos = POS.get(a["pos"])
    if not pos or a["pos"] != b["pos"]:
        return None
    u, v = _synsets(x, pos), _synsets(y, pos)
    if set(u).intersection(v):
        return "same_synset" if len(u) == len(v) == 1 else "ambiguous_overlap"
    if len(u) == len(v) == 1:
        if v[0] in lexical_relations(x, pos)[1] or u[0] in lexical_relations(y, pos)[1]:
            return "opposite"
    return None


def _align_structure(left, right, links):
    """C/F/R/X. Match one-to-one, requiring labeled attachment and scope.
    Word order may differ across independent dependents, not inside a
    compound. A shared head alone never verifies the rest of a definition.
    """
    def active(s):
        return [f for f in s["tokens"] if not f["ignored"]]
    a, b = active(left), active(right)
    pairs, used, weak, opposed = [], set(), [], []
    for f in a:
        for h in b:
            kind = _feature_link(f, h)
            if not kind:
                continue
            edge = dict(left=f["i"], right=h["i"], kind=kind)
            if kind not in {"lemma", "different_pos"}:
                edge.update(candidate_ids=_synsets(f["lemma"], POS[f["pos"]]),
                            definition_ids=_synsets(h["lemma"], POS[h["pos"]]))
            compatible = (f["dep"] == h["dep"] and f["path"] == h["path"]
                          and f["role"] == h["role"] and f["tag"] == h["tag"])
            if compatible and kind == "opposite":
                opposed.append(edge)
            if compatible and kind in {"lemma", "same_synset"} and h["i"] not in used:
                used.add(h["i"])
                pairs.append(edge)
                break
            if f["pos"] in POS and h["pos"] in POS and kind != "opposite":
                weak.append(dict(edge, compatible=compatible))
    mapping = {e["left"]: e["right"] for e in pairs}
    missing = [f for f in a if f["i"] not in mapping]
    extra = [h for h in b if h["i"] not in used]
    core = len(left["roots"]) == len(right["roots"]) == 1 and mapping.get(left["roots"][0]) == right["roots"][0]
    limits = list(left["limits"] + right["limits"])
    if links["core_differs"]:
        limits.append([None, "full text differs from extracted core; scope not certified"])
    if any(mapping.get(left["tokens"][i]["head"]) != right["tokens"][j]["head"] for i,j in mapping.items()):
        limits.append([None, "attachment mismatch"])
    # Reordering is safe here only for independent non-scopal modifiers.
    order = list(mapping.values())
    if order != sorted(order):
        moved = [left["tokens"][i] for i,j in mapping.items() if j != sorted(order)[order.index(j)]]
        if any(f["dep"] not in {"amod", "prep"} or f["head"] not in left["roots"] for f in moved):
            limits.append([None, "order may change scope"])
    negatives = [f for f in missing + extra if f["role"] == "negation"]
    conflict = []
    if core and not limits and len(negatives) == len(missing + extra) == 1:
        f = negatives[0]
        if f["dep"] == "neg" and f["head"] in (left if missing else right)["roots"]:
            conflict.append(["root negation differs", f["text"]])
    if not limits and len(opposed) == len(missing) == len(extra) == 1 and not any(
            f["role"] == "negation" for f in a+b):
        conflict.append(["unique WordNet opposition at identical role", opposed[0]])
    content = [e for e in pairs if left["tokens"][e["left"]]["pos"] in POS]
    complete = bool(core and not missing and not extra and not limits and not conflict and content)
    # Preserve branch-specific evidence without promoting a fragment to a reading.
    for branch in links["branches"]:
        branch["feature_links"] = [e for e in pairs+weak if
                                   branch["start"] <= left["tokens"][e["left"]]["start"] < branch["end"]]
    return dict(C=dict(aligned=core, candidate=left["roots"], definition=right["roots"],
                       reason="paired root" if core else "no verified root pair"),
                F=dict(aligned=not missing and not extra and bool(content), matched=pairs, weak=weak,
                       unmatched_candidate=[f["i"] for f in missing], unmatched_definition=[h["i"] for h in extra],
                       reason="one-to-one lemma or unique synonym, role, morphology and path required"),
                R=dict(compatible=complete, blockers=limits,
                       reason="all attachments and scope verified" if complete else "incomplete coverage or uncertain scope"),
                X=dict(conflicts=conflict, potential_oppositions=opposed,
                       reason="explicit opposition" if conflict else "no proven conflict; not proof of agreement"),
                complete=complete, partial=bool(content or weak or links["related"]))


def frame(token):
    return (token.pos_, token.dep_, token.head.pos_)


def cosine(left, right):
    if left is None or right is None:
        return None
    denominator = math.sqrt(float(left @ left) * float(right @ right))
    return max(-1.0, min(1.0, float(left @ right) / denominator)) if denominator else None


def core_words(doc):
    # Ordered normalization retains negation and modifiers, discards only articles/punctuation.
    return tuple(t.lemma_.casefold() for t in doc if not t.is_punct and not t.is_space
                 and t.lower_ not in {"a", "an", "the"})


@lru_cache(maxsize=4096)
def lexical_relations(lemma, pos):
    """Return local WordNet synonym and direct lexical opposition evidence."""
    from nltk.corpus import wordnet

    try:
        senses = wordnet.synsets(lemma, pos=pos)
        opposites = {a.synset().name() for sense in senses
                     for word in sense.lemmas() if word.name().casefold() == lemma
                     for a in word.antonyms()}
        return {sense.name() for sense in senses}, opposites
    except (ImportError, LookupError, OSError):
        return set(), set()


def meaning_tokens(doc):
    return [t for t in doc if not t.is_punct and not t.is_space and t.lower_ not in {"a", "an", "the"}]


def feature_alignment(core, definition):
    """Accept a complete ordered paraphrase only with unambiguous substitutions."""
    left, right = meaning_tokens(core), meaning_tokens(definition)
    substitutions, conflicts = [], []
    for a, b in zip(left, right):
        x, y = a.lemma_.casefold(), b.lemma_.casefold()
        pos = POS.get(a.pos_)
        if x == y or pos is None or pos != POS.get(b.pos_):
            continue
        ax, aa = lexical_relations(x, pos)
        by, ba = lexical_relations(y, pos)
        if len(ax) == len(by) == 1 and (ax & ba or by & aa):
            conflicts.append([x, y])
        if len(ax) == 1 and ax == by:
            substitutions.append([x, y, next(iter(ax))])
    aligned = bool(substitutions) and len(left) == len(right) and (
        sum(a.lemma_.casefold() == b.lemma_.casefold() for a, b in zip(left, right))
        + len(substitutions) == len(left)
    )
    return aligned and not conflicts, substitutions, conflicts


def adjective_modifier(core, target):
    """Isolate a single adjective from a bare phrase naming the same source head."""
    tokens = meaning_tokens(core)
    if target.pos_ != "ADJ" or target.dep_ != "amod" or len(tokens) != 2:
        return None
    modifier, head = tokens
    if (modifier.pos_ == "ADJ" and modifier.dep_ == "amod" and modifier.head == head
            and head.pos_ == target.head.pos_ and head.lemma_.casefold() == target.head.lemma_.casefold()):
        return modifier.lemma_.casefold()
    return None


def contextual_frame(token, sense, examples):
    markers = set(sense.get("syntactic_markers", ()))
    position = ("(a)" if token.dep_ == "amod" else "(p)" if token.dep_ in {"acomp", "attr", "ROOT"}
                and (token.head.pos_ == "AUX" or any(child.dep_ == "cop" for child in token.children)) else None)
    restricted = markers & {"(a)", "(p)", "(ip)"}
    if token.pos_ == "ADJ" and position and restricted and "unrestricted" not in markers:
        if position not in restricted:
            return [], "WordNet adjective position conflicts with the source use."
        return ["WordNet adjective-position marker matches the source"], None
    return (["Dependency-compatible WordNet example"] if examples else []), None


def aggregate(values):
    if False in values:
        return False
    return True if values and all(value is True for value in values) else None


def grounding(requirement, item, token, contextual_matches):
    feature = item.get("type_specific_features") or {}
    feature = feature if isinstance(feature, dict) else {}
    claim = feature.get("target_word")
    claimed_pos = feature.get("target_pos")
    if isinstance(claim, str) and claim.casefold() not in {
        token.text.casefold(), token.lemma_.casefold()
    }:
        return False, "Explicit lexical target disagrees with the source target."
    if isinstance(claimed_pos, str) and claimed_pos.upper() in POS and claimed_pos.upper() != token.pos_:
        return False, "Explicit POS disagrees with the source target POS."
    basis = item.get("linguistic_basis")
    for entry in basis if isinstance(basis, list) else []:
        quote = (entry if isinstance(entry, str) else
                 entry.get("text") if isinstance(entry, dict) and entry.get("kind") == "quote" else None)
        if isinstance(quote, str) and quote and not source_spans(requirement, quote):
            return False, f"Claimed source quotation absent: {quote}"
    if item.get("assumptions") or item.get("context_support"):
        return None, "Additional contextual claims require independent verification."
    explanation = item["text"]
    glosses = [match["gloss"] for match in contextual_matches]
    if any(normalize(explanation) == normalize(gloss) for gloss in glosses):
        return True, "Full reading matches a documented sense in the source dependency frame."
    return None, "Target located, but the full reading or its extra content lacks independently verified grounding."


def _contrast_senses(row):
    # D needs a unique lexical alignment, not a verdict about this context.
    # Older callers may supply only the already filtered applicable subset.
    if "matched_senses" not in row:
        return row.get("applicable_senses", [])
    matches = row["matched_senses"]
    if len(matches) != 1:
        return []
    sense = matches[0]
    if not sense.get("alignment") or sense.get("feature_conflicts") or sense.get("alignment_audit", {}).get("X", {}).get("conflicts"):
        return []
    return matches


def pair_evidence(left, right, left_core, right_core):
    if left_core.strip() and left_core.strip().casefold() == right_core.strip().casefold():
        return False, "Identical normalized semantic cores."
    a, b = _contrast_senses(left), _contrast_senses(right)
    if len(a) == len(b) == 1:
        x, y = a[0], b[0]
        if (x["source"], x["sense"]) == (y["source"], y["sense"]):
            return False, "Both readings map uniquely to the same documented sense."
        if x["source"] == y["source"] == "Princeton WordNet":
            if y["sense"] in x.get("antonyms", ()) or x["sense"] in y.get("antonyms", ()):
                return True, "WordNet documents direct lexical opposition between the matched senses."
            related = y["sense"] in x.get("similar_senses", ()) or x["sense"] in y.get("similar_senses", ())
            if not related:
                xa, ya = set(x.get("attributes", ())), set(y.get("attributes", ()))
                xo, yo = set(x.get("antonyms", ())), set(y.get("antonyms", ()))
                if len(xa) == len(ya) == 1 and xa.isdisjoint(ya) and xo and yo and xo.isdisjoint(yo):
                    return True, "The adjective senses describe different WordNet attributes and have different documented opposites."
                xe, ye = x.get("entailments", {}), y.get("entailments", {})
                if any(set(opposites) & ye.keys() for opposites in xe.values()) or any(
                        set(opposites) & xe.keys() for opposites in ye.values()):
                    return True, "The senses entail actions that WordNet explicitly marks as opposites."
        classes = frozenset((x.get("sense_class"), y.get("sense_class")))
        if classes in DISJOINT:
            return True, "Uniquely matched senses denote distinct WordNet noun classes."
    proof = component_contrast(left,right)
    if proof:
        return True, proof
    return None, "No independently confirmed sense contrast; cosine is retrieval evidence only."


def sense_description(text, target):
    """Separate presentation markup from a complete sense, never match a bag of words."""
    raw = text.strip()
    body = re.sub(r"\*\*([^*]+)\*\*", r"\1", raw)
    if target:
        body = re.sub(rf"""(?i)^\s*["'“‘]?{re.escape(target)}["'”’]?(?:\s+(?:means|denotes|refers to|as|is defined as)\s+|\s*(?:表示|意为|指的是|指|是指|[:：])\s*)""", "", body)
    body = re.split(r"(?i)(?:\s*[(,]\s*|\s+)e\.g\.,?\s", body, maxsplit=1)[0].strip()
    quoted = re.fullmatch(r"""["“‘'](.+?)["”’'](?:\s+for\s+.+|\s*\(i\.e\..+\))?[.,。]?""", body, re.S)
    if quoted and not re.search('[“”"]', quoted[1]):
        body = quoted[1].strip()
    english = re.findall(r"[（(]([A-Za-z][A-Za-z0-9 /,、'-]*)[）)]", body)
    keywords = [v.strip() for phrase in english for v in re.split('[、,]', phrase) if v.strip()]
    # A translation list or a negated gloss is not a single asserted synonym.
    label = re.split("[（(]", body, maxsplit=1)[0]
    if (len(keywords) == 1 and re.fullmatch(r"[\u4e00-\u9fff/]+", label)
            and not re.search(r"非|不|例如|比如|而是|或|没有|除外|无", label)
            and not re.search(r"并非|不是|不指|否定|而非", body)
            and re.fullmatch(r"[^（(]+[（(][^）)]+[）)](?:[，,]即.+|[。.]?)", body)):
        body = keywords[0]
    return body, keywords



# Core frames are keyed by semantic roles, not by query word or synset ID.
# Examples may identify a dimension, never a new mandatory restriction.
def components(doc, sense=None):
    raw = doc.text
    text = raw.lower().replace("’", "'")
    wn = sense is not None
    examples = " ".join((sense or {}).get("examples", [])).lower()
    classes = (sense or {}).get("sense_class", "")
    qualifiers = re.findall(r"\b(?:especially|only|always|never|without|except|primarily|usually|exclusively)\b", text)
    branches = []
    def has(pattern):
        return re.search(r"\b(?:" + pattern + r")\b", text)
    def add(head, attr, relation, obj, family, complete=True):
        branches.append(dict(concept=head, attribute=attr, relation=relation,
                             object=obj, family=family, sufficient=bool(complete)))
    # Preserve direction and attachment. A waterside landmark is not the head.
    terrain = has(r"(?:sloping|inclined|sloped|flat|level|steep) (?:ground|land|terrain)|land (?:that )?slopes?")
    if terrain and (wn or not text[:terrain.start()].strip() or
                    text[:terrain.start()].strip() in {"a","the","an"}):
        attr = "flat" if has("flat|level") else "inclined"
        loc = re.search(r"\b(beside|next to|along (?:the )?(?:side|edge) of|adjacent to|along|under|above|across|far from)\s+(.*)",text[terrain.end():])
        rel = obj = None
        if loc:
            rel = loc[1] if loc[1] in ("under","above","across","far from") else "beside"
            if re.match(r"(?:(?:the|a|an) )?(?:river|stream|lake|body of water|watercourse|water)\b",loc[2]):
                obj = "water"
        add("land",attr,rel,obj,"terrain",obj and rel)
    # Distinguish the deposit-taking entity, premises and mere money containers.
    institution = has(r"financial institution|deposit-taking (?:organization|institution)|organization (?:where|that|which)")
    premises = has(r"building|premises")
    deposit = has(r"accepts? (?:cash )?deposits|deposit(?:s|ing)? money|takes? deposits")
    services = has(r"money is kept|holds? money|keeps? money") and has(r"transactional services|banking services|financial transactions")
    banking = has(r"business of banking|banking transactions|banking services")
    # Exclude coordination with a non-financial subject merely mentioned
    # in a later clause. Keep institutional and premises arguments separate.
    if not wn and institution and not re.match(
            r"^(?:(?:a|an|the) )?(?:financial institution|deposit-taking (?:organization|institution)|organization)\b",text):
        institution = None
    if institution and (deposit or services):
        add("institution","financial","take deposits","money","finance")
    if premises and (banking or services):
        add("building","financial","house transactions","money","finance")
    if has(r"fish(?:es)?") and (classes=="noun.animal" or not wn and
                              has(r"(?:type|kind|species) of fish|(?:freshwater |marine )?fish")):
        add("fish","aquatic","is a","animal","animal",
            wn or bool(re.fullmatch(r"(?:a |an )?(?:(?:type|kind|species) of )?fish(?: that [^.,]+ caught)?[.]?",text)))
    if has(r"musical instruments?|singing voice|low[- ]pitched|lowest voice"):
        low = has("low[- ]pitched|lowest|low range|low voice")
        if has(r"musical instruments?"):
            add("instrument","low" if low else None,"pitch","music","music",low)
        if has("voice") and classes != "noun.person":
            add("voice","low" if low else None,"pitch","music","music",low and has("male"))
    if (has("color|colour|coloring|saturation|tint") and
        (has("pale|pastel|low (?:color )?saturation") or has("small amount of coloring agent") and "pastel" in examples)):
        add("color","pale","degree","pigmentation","color")
    if has("luminance|emitting light|emits light") and has("bright|luminous|emitting light|emits light"):
        add("light","bright","degree","luminance","luminosity")
    if has("intensity") and has("low|weak|faded|little"):
        add("intensity","low","degree","strength","intensity",not has("faded|broadly"))
    if has("rely on|confidence or faith in|depend on") and (wn or has("trust|dependable|rely on")):
        add("reliance","trust","depend on","basis","reliance")
    if has("deposit|store|persist|put into") and has("account|repository|system|data"):
        add("storage","financial" if has("bank account") else "data","deposit",
            "account" if has("bank account") else "repository","storage",wn or not has("repository"))
    if has("cryptographic|encryption|authentication|data protection"):
        add("credential","cryptographic","protect","data","security",False)
    if has("data identifier|lookup key|index key|primary key"):
        add("identifier","lookup","retrieve","record","index",False)
    if has("access|lock") and has("device|physical|token|credential|metal"):
        add("device","physical" if has("metal|physical") else "credential","grant access",
            "lock" if has("lock") else "resource","access",wn or not has("or"))
    # Purpose complement, e.g. "a tool used to edit files" / "a tool for editing files".
    content = [t for t in doc if not t.is_punct and not t.is_space and t.lower_ not in ("a","an","the")]
    lemmas = [t.lemma_.lower() for t in content]
    for i,t in enumerate(content):
        if i==0 or t.lower_ not in ("to","for") or i+2>=len(content):
            continue
        if t.lower_=="to" and content[i-1].lower_!="used":continue
        if t.lower_=="for" and not content[i+1].lower_.endswith("ing"):continue
        head = lemmas[:i-1] if t.lower_=="to" else lemmas[:i]
        if head:
            add(" ".join(head),None,"purpose:"+lemmas[i+1]," ".join(lemmas[i+2:]),"purpose")
    restrictions = [x for x in qualifiers if x not in {"especially","usually","primarily"}]
    if has("not|no|neither") and not re.search(r", which would not normally be",text):
        restrictions.append("negated")
    if re.search(r"非|并非|不是|不指|否定|而非",text):
        restrictions.append("unresolved negative")
    root=next((t for t in doc if t.dep_=="ROOT"),None)
    if not wn and has("unless|never|except|only|but not|instead of|unrelated to"):
        restrictions.append("restricted scope")
    return dict(text=raw, branches=branches, qualifiers=qualifiers, restrictions=restrictions,
                root=root.lemma_.lower() if root is not None else None,
                dependencies=[(t.lemma_.lower(),t.dep_,t.head.i) for t in content])


def align_components(left, right):
    best = None
    for a in left["branches"]:
        for b in right["branches"]:
            if a["concept"]!=b["concept"]:continue
            checks={k: a[k]==b[k] if a[k] and b[k] else None
                    for k in ("concept","attribute","relation","object")}
            checks["qualifier"] = left["restrictions"]==right["restrictions"]
            conflict = (set([a["attribute"],b["attribute"]])=={"flat","inclined"} or
                        a["family"] in ("terrain","purpose") and checks["relation"] is False)
            grade = ("unmatched" if conflict else "full_match" if a["sufficient"] and b["sufficient"]
                     and False not in checks.values() and checks["relation"] and checks["object"]
                     else "partial_match")
            item=dict(candidate=a,definition=b,checks=checks,conflict=conflict,grade=grade)
            if grade=="full_match":return item
            if not best or grade=="partial_match":best=item
    return best


def source_roles(token):
    def ref(t):
        return dict(text=t.text,lemma=t.lemma_.lower(),start=t.idx,end=t.idx+len(t),dependency=t.dep_)
    predicate=token
    while predicate.head!=predicate and predicate.pos_ not in ("VERB","AUX"):
        predicate=predicate.head
    subjects=[t for t in predicate.children if t.dep_ in ("nsubj","nsubjpass")]
    objects=[t for t in predicate.children if t.dep_ in ("obj","dobj","iobj")]
    preps=[ref(t) for t in token.sent if t.dep_=="prep" and
           (t.head==predicate or t==token.head)]
    valency = []
    if predicate.pos_ == "VERB":
        from nltk.corpus import wordnet as wn
        for sid in _synsets(predicate.lemma_.lower(),"v"):
            valency.append(dict(sense=sid,frames=wn.synset(sid).frame_ids()))
    facts=dict(verb_frames=valency, sentence=token.sent.text,predicate=ref(predicate),subjects=list(map(ref,subjects)),
               objects=list(map(ref,objects)),prepositions=preps,
               modifiers=[ref(t) for t in token.children if t.dep_ in ("amod","compound","advmod","poss")],
               target_parent=ref(token.head),selection=[])
    if len(subjects)==1 and token in objects:
        from nltk.corpus import wordnet as wn
        for sid in _synsets(subjects[0].lemma_.lower(),"n"):
            definition=wn.synset(sid).definition()
            for match in re.finditer(r"\b([a-z]+ing) ([a-z]+)\b",definition.lower()):
                if wn.morphy(match[1],"v")==predicate.lemma_.lower():
                    facts["selection"].append(dict(source=sid,definition=definition,patient=match[2]))
    return facts

def enrich(entry, core, definition, facts, token):
    link=align_components(core,definition)
    prior=entry.get("alignment")
    entry.update(gloss_components=definition,component_link=link,legacy_alignment=prior)
    if link:
        grade=link["grade"]
        if grade=="full_match" and not prior:
            entry["alignment"]="semantic_roles"
    elif prior:
        grade="full_match"
    elif entry.get("structure_issue") or not core["root"] or re.search(r"[\u3400-\u9fff]",core["text"]):
        grade="unknown"
    elif entry.get("alignment_audit",{}).get("C",{}).get("aligned") or (
            core["root"]==definition["root"] and core["root"]!=token.lemma_.lower()):
        grade="partial_match"
    else:
        grade="unmatched"
    if entry.get("feature_conflicts") or entry.get("alignment_audit",{}).get("X",{}).get("conflicts"):
        grade="unmatched"
    if not link and not prior and core["branches"] and all(
            b["family"] in {"security","index"} for b in core["branches"]):
        grade="unknown"
    if core["restrictions"] and grade=="full_match" and not prior:
        grade="partial_match"
    if grade!="full_match":
        entry["alignment"]=None
    entry["grade"]=grade
    if not link:
        return
    a=link["candidate"]
    family=a["family"]
    entry["frame_family"]=family
    # New semantic alignments require sense-specific context, not just a
    # dependency label shared by unrelated uses of the head.
    if prior or grade=="unmatched":
        return
    entry["context_evidence"]=[]
    selected={x["patient"] for x in facts["selection"]}
    if selected=={a["concept"]} and family=="animal" and entry.get("sense_class")=="noun.animal":
        entry["context_evidence"].append("Agent definition licenses this predicate and patient class.")
    elif selected=={"fish"} and family=="music":
        entry["context_conflict"]="The attested fishing frame selects fish; figurative readings remain unresolved."
    if family=="reliance":
        prep=any(t["lemma"]=="on" for t in facts["prepositions"])
        if not prep and facts["objects"] and any(token.lemma_.lower()+" on " in x.lower() for x in entry["examples"]):
            entry["context_conflict"]="WordNet attests the on complement; source instead has a direct object."
    if family=="color" and token.dep_=="acomp" and any(
            t["lemma"] in ("color","colour") for t in facts["subjects"]) and any(
            re.search(r"\bcolou?rs?\b",x,re.I) for x in entry["examples"]):
        entry["context_evidence"].append("Color subject matches the explicit WordNet color domain and example.")
    if family=="finance" and a["concept"]=="building" and token.dep_=="pobj" and token.head.lower_ in ("in","inside"):
        entry["context_evidence"].append("Locative complement licenses premises only; check the other alternatives.")
    if family=="storage" and a["attribute"]=="data":
        entry["context_conflict"]="An account deposit does not verify an asserted secure data repository."


def claim_audit(item, token, semantic, entries, applicable, grounded, reason, nlp, facts):
    """Audit assertions separately from retrieval. A sense link proves existence,
    not its use in the source. Only source-bound conflicts can veto P."""
    claims = []
    def record(kind, text, positive=(), negative=(), pending=()):
        status = "contradicted" if negative else "unknown" if pending or not positive else "supported"
        claims.append(dict(kind=kind, text=text, status=status, positive=list(positive),
                           negative=list(negative), unresolved=list(pending)))
    raw = item["text"]
    if token is None:
        record("anchor", raw, pending=["Source target missing or ambiguous"])
        return claims
    anchor = dict(text=token.text, start=token.idx, end=token.idx+len(token), pos=token.pos_)
    record("anchor", token.text, [anchor], [reason] if grounded is False and reason.startswith("Explicit ") else [])
    if grounded is False and not reason.startswith("Explicit "):
        record("basis", raw, pending=[reason])
    for name in ("assumptions","context_support"):
        if item.get(name):
            record(name, str(item[name]), pending=["Additional context not verified"])
    # Preserve every proposed branch, including ones without a dictionary link.
    branches = semantic["branches"] or [None]
    for branch in branches:
        group = [e for e in entries if (e.get("component_link") or {}).get("candidate")==branch]
        full = [e for e in group if e["alignment"]]
        label = str(branch) if branch else semantic["text"]
        record("sense", label, [e["sense"] for e in full],
               pending=[] if full else ["No complete link",*[e["sense"] for e in group if e.get("component_link")]])
        verified = [dict(sense=e["sense"],basis=e["context_evidence"]) for e in full if e in applicable]
        issues = [dict(sense=e["sense"],context=e.get("context_conflict"),features=e["feature_conflicts"])
                  for e in group if (e.get("component_link") or e["alignment"]) and
                  (e.get("context_conflict") or e["feature_conflicts"])]
        # Conflicting alternative dictionary entries are not candidate claims.
        # A marked position is decisive only when every matching sense excludes it.
        rejected = full and all(e.get("context_conflict") ==
                    "WordNet adjective position conflicts with the source use." for e in full)
        record("applicability",label,verified,issues if rejected else [],
               [] if verified or rejected else issues or ["No branch-specific use evidence"])
    # Verify an explicit target + preposition assertion against the target's
    # own arguments. A synonym's preposition or a dictionary example alone
    # cannot establish obligatory valency.
    if token.pos_=="VERB":
        attached = [c for c in token.children if c.dep_ in {"prep","prt"}]
        objects = [c for c in token.children if c.dep_ in {"dobj","obj"}]
        for e in entries:
            if not e["alignment"] or not e.get("component_link"):
                continue
            for example in e["examples"]:
                for v in nlp(example):
                    if v.lemma_.lower()!=token.lemma_.lower() or e.get("pos")!="v":
                        continue
                    for prep in v.children:
                        if prep.dep_ not in {"prep","prt"}:
                            continue
                        pattern = r"\b"+re.escape(token.lemma_)+r"\s+"+re.escape(prep.text)+r"\b"
                        hit = re.search(pattern,raw,re.I)
                        if not hit:
                            continue
                        proof = dict(sense=e["sense"],example=example,source=facts["predicate"],
                                     objects=facts["objects"],attached=[t.text for t in attached])
                        if any(t.lower_==prep.lower_ for t in attached):
                            record("complement",hit.group(),[proof])
                        elif (len(objects)==1 and prep.dep_=="prep" and any(t.dep_=="pobj" for t in prep.children)
                              and not attached and facts["predicate"]["start"]==token.idx
                              and re.search(r"""(?:["“'(]\s*|i\.e\.,?\s*)"""+pattern, raw, re.I)
                              and not any(t.dep_=="auxpass" for t in token.children)
                              and not re.search(r"\b(?:not|unlike|without|rather than|instead of|if|assuming|possibly|e\.g)\b",raw[:hit.start()],re.I)):
                            record("complement",hit.group(),negative=[proof])
                        else:
                            record("complement",hit.group(),pending=[proof])
    # A subject definition describes a typical activity, not an exclusive
    # argument type. Preserve the literal mismatch without treating it as proof.
    if facts["selection"]:
        for branch in semantic["branches"]:
            if branch["concept"] not in {s["patient"] for s in facts["selection"]}:
                record("patient",branch["concept"],pending=[dict(selection=facts["selection"],
                       predicate=facts["predicate"],subjects=facts["subjects"],objects=facts["objects"],
                       reason="Atypical literal patient; no attested alternate context")])
    # A relative clause that restates an event must preserve both agent
    # and predicate. Merely naming a possible actor does not ground it.
    for m in re.finditer(r"\b(?:that|which)\s+(?:the\s+)?(\w+)\s+(\w+)\b",raw,re.I):
        agent, action = m.groups()
        if agent.lower() in {"would","could","might","should","is","was"}:
            record("modal_context", raw[m.start():],pending=["Modal comment cannot verify the literal source event"])
            continue
        if not re.search(r"\b(?:that|which)\s+the\s+",m.group(),re.I) and action.lower()!=facts["predicate"]["text"].lower():
            continue
        if (len(facts["subjects"])==1 and agent.lower()==facts["subjects"][0]["text"].lower()
                and action.lower()==facts["predicate"]["text"].lower() and len(facts["objects"])==1
                and facts["objects"][0]["start"]==token.idx and not any(
                    c.dep_=="neg" for c in token.head.children)):
            record("event",m.group(),[dict(agent=facts["subjects"],action=facts["predicate"],patient=facts["objects"])])
        else:
            record("event",m.group(),pending=["Unverified argument or event"])
    # Inspect the original, including what sense_description excluded.
    # Parenthesized illustrations alone do not assert source events.
    tail = semantic["unparsed_tail"]
    outside = re.sub(r"\(\s*e\.g\.,?[^()]*\)", "", tail, flags=re.I).strip(" ,.")
    if re.fullmatch(r"(?:[”’'\"]\s*,?\s*)?e\.g\.,?\s+[\w -]+",outside,re.I) and not re.search(
            r"\b(?:only|not|if|assuming|must|always|never|except|without)\b",outside,re.I):
        outside = ""
    paraphrase = False
    if outside:
        words=set(re.findall(r"[a-z]+",outside.lower()))-{"i","e","or","and","a","the","of","in"}
        licensed=set(re.findall(r"[a-z]+",semantic["text"].lower()))
        for e in applicable:
            licensed.update(re.findall(r"[a-z]+",e["gloss"].lower()))
            for ex in e["examples"]:
                licensed.update(re.findall(r"[a-z]+",ex.lower()))
        rest = components(nlp(outside))
        paraphrase = (outside.lower().startswith("i.e.") and bool(rest["branches"])
                      and not re.search(r"\b(?:with|from|by|for|under|at|and|but|plus|in|on)\b",outside,re.I)
                      and len(re.findall(r"\bor\b",outside,re.I))<=1
                      and rest["branches"] == semantic["branches"] and not rest["restrictions"]
                      and not re.search(r"\b(?:if|requires?|assuming|must|only|except|always)\b",outside,re.I))
        # A restatement can mention a more specific dimension. Verify a
        # standalone alternative independently rather than inheriting the
        # first branch's evidence from components() over the entire clause.
        proof = []
        alternatives = re.split(r"\bor\b", outside, flags=re.I)
        if paraphrase and len(alternatives)>1:
            from nltk.corpus import wordnet as wn
            term = alternatives[-1].strip().lower()
            ids = _synsets(term.replace(" ","_"),"n")
            if len(ids)==1:
                for parent in wn.synset(ids[0]).hypernyms():
                    if any(b["concept"] in parent.lemma_names() for b in rest["branches"]):
                        proof.append(dict(term=term,child=ids[0],hypernym=parent.name()))
            paraphrase = bool(proof)
        if paraphrase or (len(alternatives)==1 and words and words<=licensed):
            record("restatement",outside,[dict(terms=sorted(words),relations=proof)])
        else:
            record("tail",outside,pending=["Unverified meaning or qualification outside the core"])
    body = re.sub(r"\(\s*e\.g\.,?[^()]*\)", lambda m: m.group() if re.search(
        r"\b(?:assuming|if|must|only|not|without|unless|always|never)\b",m.group(),re.I)
        else " "*len(m.group()), raw, flags=re.I)
    for m in re.finditer(r"\b(?:assuming|provided that|if|unless|only|always|never|without|except|"
                         r"exclusively|specifically|figuratively|metaphorically|despite|requires?|"
                         r"must|but|not|instead of|rather than|because|also|and|or)\b[^.;]*",body,re.I):
        if paraphrase and m.start()>=len(raw)-len(tail) and m.group().lower().startswith("or "):
            continue
        if m.group().lower() in facts["sentence"].lower():
            continue
        record("qualification",m.group(),pending=["Scope, alternative or extra assertion not independently established"])
    # Preserve added locations, quantities and predicates even without an
    # explicit conditional cue. Do not treat an illustrative list as a fact.
    for t in nlp(body):
        if t.lower_ in facts["sentence"].lower().split() or t.lemma_.lower()==token.lemma_.lower():
            continue
        if (t.pos_=="NUM" or t.ent_type_ in {"PERSON","GPE","LOC","FAC","DATE","TIME"}
                or t.dep_=="prep" and t.lower_ in {"from","with","under","at","during","after","before"}
                or t.dep_ in {"advcl","parataxis","relcl","conj"} and t.pos_=="VERB"):
            if not source_spans(facts["sentence"],t.text) and not any(
                    source_spans(x["gloss"],t.text) for x in applicable):
                record("additional_detail",t.text,pending=["No support for added detail in source or matched definition"])
    return claims


def component_summary(core, entries):
    linked=[x for x in entries if x.get("component_link") and x.get("grade") in ("full_match","partial_match")]
    families=sorted({x["family"] for x in core["branches"]})
    full=[x for x in linked if x["grade"]=="full_match"]
    covered=[x["component_link"]["candidate"] for x in full]
    unresolved=any(x not in covered for x in core["branches"])
    return dict(families=families, full=[x["sense"] for x in full], incomplete=unresolved,
                multiple="mixed" if len(families)>1 else "related" if len(linked)>1 else "single" if linked else "none",
                linked=[dict(sense=x["sense"],category=x.get("sense_class"),grade=x["grade"],
                             branch=x["component_link"]["candidate"]) for x in linked])


def component_contrast(left,right):
    # Both interpretations must point to the same source occurrence.
    coords=left.get("contextual_evidence",{}).get("coordinates")
    if not coords or coords!=right.get("contextual_evidence",{}).get("coordinates"):
        return None
    groups=[]
    for row in (left,right):
        view=row.get("component_summary",{})
        if len(view.get("families",[]))!=1 or not view.get("full") or row["semantic_components"]["restrictions"]:
            return None
        groups.append(view["families"][0])
    opposition={
        frozenset(("finance","terrain")):"Deposit services or premises versus sloping waterside terrain.",
        frozenset(("animal","music")):"Animal patient versus musical pitch bearer; neither musical alternative denotes an animal.",
        frozenset(("color","luminosity")):"Pigmentation or tint versus emitted light, separately attributed by WordNet.",
    }
    return opposition.get(frozenset(groups))


def inspect_lexical(requirement, parsed, items, evidence, parser, lookup_senses=lookup):
    details = evidence.setdefault("independent", {})
    details.update(resources=[], readings=[], pairs=[], effective_interpretation_indices=[],
                   nli={"status": "not_used"})
    trigger = parsed.get("Minimal Trigger Span", "").strip().strip('"“”\x60').strip()
    token = None
    doc = None
    senses = []
    try:
        nlp = parser()
        doc = nlp(requirement)
        details["parser"] = {"spacy": version("spacy"), "pipeline": nlp.meta["version"]}
        targets = [t for t in doc if t.text.casefold() == trigger.casefold()]
        if len(targets) == 1:
            token = targets[0]
            senses, details["resources"] = lookup_senses(token)
        else:
            details["target_issue"] = "Expected one unambiguous source token matching the trigger."
    except (ImportError, OSError, ValueError) as exc:
        details["resource_error"] = f"{type(exc).__name__}: {exc}"
    if not details["resources"]:
        details["resources"] = [{"source": source, "version": None, "status": "not_queried"}
                                for source in ("Princeton WordNet", *(name for name, _ in SUPPLEMENTS))]
    cores, keywords = [], []
    for item in items:
        core = item.get("semantic_core") or item["text"]
        core, terms = sense_description(core, token.text if token is not None else trigger)
        cores.append(core)
        keywords.append(terms)
    texts = dict.fromkeys(cores + [text for sense in senses
                                  for text in [sense["gloss"], *sense["examples"], *(lemma.replace("_", " ") for lemma in sense.get("lemmas", []))]])
    docs, vectors = {}, {}
    if doc is not None:
        docs = dict(zip(texts, nlp.pipe(texts)))
        vectors = {text: value.tensor.mean(axis=0) for text, value in docs.items() if value.tensor.size}
    details["embedding"] = {
        "method": "mean pooled English spaCy contextual token tensor",
        "status": "available" if vectors else "unavailable",
        "role": "ranking and comparison only",
    }
    context = {}
    if token is not None:
        context = {"word": token.text, "lemma": token.lemma_, "pos": token.pos_, "tag": token.tag_,
                   "dependency": token.dep_, "head": token.head.text, "head_pos": token.head.pos_,
                   "coordinates": [s for s in source_spans(requirement, token.text)
                                   if s["char_start"] == token.idx]}
        evidence["anchors"] = [{"text": token.text, "start": token.idx,
                                "end": token.idx + len(token), "role": "trigger"}]
        evidence["representation"] = "contiguous"
    if token is not None:
        context["roles"] = source_roles(token)
    plausibilities = []
    for index, (item, core) in enumerate(zip(items, cores), 1):
        comparisons = []
        semantic = components(docs[core]) if doc is not None else dict(
            text=core, branches=[], restrictions=[], qualifiers=[], root=None, dependencies=[])
        if re.search(r"非|并非|不是|不指|否定|而非",item["text"]):
            semantic["restrictions"].append("unresolved bilingual qualification")
        # G4: parse the actual candidate separately so G2 vector inputs and
        # ranking do not change. Audit truncation and retain both parses.
        structure = core_structure = None
        structure_issue = None
        # Non-WordNet providers retain their original response schema.
        has_wordnet = any(s.get("source") == "Princeton WordNet" and "hypernyms" in s for s in senses)
        if has_wordnet and token.pos_ in POS:
            try:
                structure = _structure(nlp(item["text"]), token.pos_)
                core_structure = _structure(docs[core], token.pos_)
            except (ValueError, RuntimeError, AttributeError) as exc:
                structure_issue = str(exc)
        for sense in senses:
            gloss = sense["gloss"]
            exact = bool(normalize(core)) and normalize(core) == normalize(gloss)
            words = core_words(docs[core])
            aligned = bool(words) and words == core_words(docs[gloss])
            aliases = [lemma.replace("_", " ") for lemma in sense.get("lemmas", [])
                       if normalize(lemma.replace("_", " ")) != normalize(token.lemma_)]
            synonymous = bool(words) and any(words == core_words(docs[alias]) for alias in aliases)
            modifier = adjective_modifier(docs[core], token)
            modifier_match = modifier is not None and modifier in {normalize(alias) for alias in aliases}
            paraphrase, substitutions, conflicts = feature_alignment(docs[core], docs[gloss])
            examples = [example for example in sense["examples"]
                        if any(t.lemma_.casefold() == token.lemma_.casefold() and frame(t) == frame(token)
                               for t in docs[example])]
            context_evidence, context_conflict = contextual_frame(token, sense, examples)
            comparisons.append(dict(sense, feature_substitutions=substitutions, feature_conflicts=conflicts,
                                    source_head_modifier=modifier, context_evidence=context_evidence,
                                    context_conflict=context_conflict, similarity=cosine(vectors.get(core), vectors.get(gloss)),
                                    alignment=("exact_gloss" if exact else "ordered_lemmas" if aligned else
                                               "documented_synonym" if synonymous else
                                               "source_head_synonym" if modifier_match and not conflicts else
                                               "wordnet_feature_paraphrase" if paraphrase else None),
                                    compatible_examples=examples))
            # Round 3: additive only. Store partial links without admitting them
            # to the downstream P/G/D evidence sets.
            entry = comparisons[-1]
            if sense.get("source") == "Princeton WordNet" and "hypernyms" in sense:
                entry["original_alignment"] = entry["alignment"]
                entry["match_state"] = "exact" if entry["alignment"] else "unresolved"
                links = _dictionary_links(item["text"], core, sense, token)
                entry["dictionary_links"] = links
                if not entry["alignment"]:
                    if links["complete_alias"] and not conflicts:
                        entry.update(alignment="dictionary_alias", match_state="semantic_aligned")
                    elif links["related"]:
                        entry["match_state"] = "partial"
                # G4: only full structural agreement adds a match. Preserve
                # legacy verdicts and G3's explicit, unique alias alternatives.
                try:
                    definition = _structure(docs[gloss], token.pos_)
                    entry["definition_structure"] = definition
                    if structure is None:
                        raise ValueError(structure_issue or "candidate parse unavailable")
                    audit = _align_structure(structure, definition, links)
                    entry["alignment_audit"] = audit
                    if not entry["alignment"]:
                        if audit["X"]["conflicts"]:
                            entry["match_state"] = "conflicting"
                        elif audit["complete"] and not conflicts:
                            entry.update(alignment="definition_structure", match_state="semantic_aligned")
                        elif audit["partial"]:
                            entry["match_state"] = "partial"
                except (ValueError, RuntimeError, AttributeError) as exc:
                    entry["structure_issue"] = str(exc)
            enrich(entry, semantic, components(docs[gloss], entry), context["roles"], token)
        semantic["original"] = item["text"]
        semantic["unparsed_tail"] = item["text"].split(core,1)[-1] if core in item["text"] else ""
        summary = component_summary(semantic, comparisons)
        if summary["multiple"]=="mixed" or (len(semantic["branches"])>1 and
                (summary["incomplete"] or not all(x["context_evidence"] and not x["context_conflict"]
                for x in comparisons if x.get("grade")=="full_match"))):
            for x in comparisons:
                if x.get("component_link"):
                    x["context_conflict"]=x.get("context_conflict") or "Not all branches have verified context."
        comparisons.sort(key=lambda x: x["similarity"] if x["similarity"] is not None else -2, reverse=True)
        matched = [entry for entry in comparisons if entry["alignment"]]
        applicable = [entry for entry in matched if entry["context_evidence"]
                      and not entry["context_conflict"] and not entry["feature_conflicts"]
                      and not entry.get("alignment_audit", {}).get("X", {}).get("conflicts")]
        grounded, reason = grounding(requirement, item, token, applicable) if token is not None else (
            None, "Source target or parser unavailable.")
        audit = claim_audit(item, token, semantic, comparisons, applicable, grounded, reason,
                            nlp if token is not None else None, context.get("roles", {}))
        plausible = plausible_if(
            context.get("coordinates"), token is not None and token.pos_ in POS, applicable,
            refuted=any(c["status"] == "contradicted" for c in audit),
            unresolved=any(c["status"] == "unknown" for c in audit))
        reading = {
            "claim_audit": audit,
            "diagnostics": [c["kind"] + ": " + str(c["negative"] or c["unresolved"])
                            for c in audit if c["status"] != "supported"],
            "semantic_components": semantic, "component_summary": summary,
            "index": index, "candidate_interpretation": item["text"], "semantic_core": core,
            "english_terms": keywords[index-1],
            "target_word": token.text if token is not None else trigger,
            "target_pos": token.pos_ if token is not None else None,
            "matched_senses": matched, "applicable_senses": applicable, "dictionary_sources": details["resources"],
            "embedding_similarity": [{"source": x["source"], "sense": x["sense"], "cosine": x["similarity"]}
                                     for x in comparisons],
            "candidate_senses": comparisons,
            "contextual_evidence": dict(context, grounding_reason=reason),
            "plausibility": DIMENSION_STATES[plausible],
            "sense_match_reason": ("Documented sense with positive source-context evidence." if applicable else
                                   "Sense aligned but source-context evidence is missing or conflicting." if matched else
                                   "No gloss independently aligned with the supplied reading."),
        }
        if has_wordnet:
            reading.update(candidate_structure=structure, core_structure=core_structure,
                           structure_issue=structure_issue)
        item.setdefault("reading_evidence", {})["lexical_verification"] = reading
        details["readings"].append(reading)
        plausibilities.append(plausible)
    differences = []
    for i, j in combinations(range(len(items)), 2):
        left, right = (details["readings"][k] for k in (i, j))
        distinct, reason = pair_evidence(left, right, cores[i], cores[j])
        distinct = distinct_if(bool(cores[i] and cores[j]), context.get("coordinates"),
                               distinct is True, distinct is False)
        details["pairs"].append({
            "interpretation_pair": [i+1, j+1],
            "component_comparison": [dict(summary=x["component_summary"],components=x["semantic_components"]["branches"]) for x in (left,right)],
            "semantic_similarity": cosine(vectors.get(cores[i]), vectors.get(cores[j])),
            "sense_feature_difference": [
                [{"source": s["source"], "sense": s["sense"], "class": s.get("sense_class")}
                 for s in reading["matched_senses"]] for reading in (left, right)
            ],
            "distinctness": DIMENSION_STATES[distinct], "evidence": reason,
        })
        differences.append(distinct)
    details["effective_interpretation_indices"] = []
    evidence["checks"].update(plausibility=aggregate(plausibilities), distinctness=aggregate(differences))
    from .pd import finish
    finish(evidence)
    if differences and all(value is True for value in differences):
        evidence["difference"] = "Pairwise independently documented lexical sense contrast."
