from contextvars import ContextVar
from . import _backend_rules as rules
from .preprocessing import configure_nltk
from .schemas import locations

_current_doc = ContextVar("pipeline_rule_doc", default=None)

def rule_nlp(text):
    doc=_current_doc.get()
    if doc is not None and doc.text==text:
        return doc
    if doc is not None:
        from .preprocessing import model
        return model()(text)
    raise LookupError("Optional NLP unavailable")

_RULES=dict(lexical=rules.rule_detect_lexical, syntactic=rules.rule_detect_syntactic,
            semantic=rules.rule_detect_semantic, pragmatic=rules.rule_detect_pragmatic,
            syntax=rules.rule_detect_syntax, language_error=rules.rule_detect_lang_error)

def match(text, category, agent, doc):
    try:
        configure_nltk()
    except ImportError:
        pass
    token=_current_doc.set(doc)
    try:
        detector=_RULES[category]
        if category == "lexical":
            hit,score,description,quotes=detector(text, cross_category_gate=False)
        else:
            hit,score,description,quotes=detector(text)
    finally:
        _current_doc.reset(token)
    legacy=agent["AmbiguityPatternDetector"]().detect(text) if category=="syntactic" else []
    candidates=[]
    def add(quote,source,desc,pattern_id=None):
        spans=locations(text,quote)
        evidence=dict(pattern_description=desc,rule_evidence=quote,source_function=source,pattern_id=pattern_id)
        if not spans:
            unanchored.append(evidence)
            return
        a,b=spans[0] if len(spans)==1 else (None,None)
        candidates.append(dict(candidate_id=f"rule_{len(candidates)+1}",ambiguity_type=category,
                               span_text=quote,start_offset=a,end_offset=b,possible_locations=spans,**evidence))
    unanchored=[]
    for quote in sorted(set(quotes)):
        add(quote,detector.__name__,description)
    for pattern in legacy:
        for quote in pattern.get("candidate_spans",[]):
            add(quote,"AmbiguityPatternDetector.detect",pattern.get("name",pattern.get("type")),pattern.get("id"))
    return dict(detected=hit,sentence_score=score,description=description,raw_rule_words=sorted(set(quotes)),
                source_function=detector.__name__,candidates=candidates,unanchored=unanchored,syntactic_patterns=legacy,
                optional_nlp="shared document; pragmatic token subsequences may be reparsed" if doc is not None else "unavailable",
                language_tool="disabled in pipeline to avoid implicit downloads" if category=="language_error" else None)

