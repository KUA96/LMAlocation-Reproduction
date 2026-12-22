import json

def build(sample,agent,prep,patterns,config):
    if sample.ambiguity_type=="syntactic":
        legacy=patterns.get("syntactic_patterns",[]) if patterns and config.include_pattern_candidates else []
        user=agent["build_pattern_aware_prompt"](sample.requirement,legacy)
    else:
        user=agent["build_input_message"](sample.requirement)
    initial=user
    original_user=(agent["build_pattern_aware_prompt"](sample.requirement,[])
                   if sample.ambiguity_type=="syntactic" and legacy else initial)
    nlp_block=rule_block=""
    if prep and config.include_preprocessing:
        nlp_block="\n\n[NLP observations; preserve the original text]\n"+json.dumps(prep,ensure_ascii=False)
    if patterns and config.include_pattern_candidates:
        # Legacy syntactic details were already passed to its prompt builder.
        backend={k:v for k,v in patterns.items() if k not in ("syntactic_patterns","candidates","unanchored")}
        for name in ("candidates","unanchored"):
            backend[name]=[x for x in patterns[name] if x["source_function"]!="AmbiguityPatternDetector.detect"]
        rule_block="\n\n[Rule hypotheses, not confirmed ambiguities]\n"+json.dumps(backend,ensure_ascii=False)
    return dict(system=agent["SYS_PROMPT"],user=initial+nlp_block+rule_block,
                original_system=agent["SYS_PROMPT"],original_user=original_user,
                nlp_injection=nlp_block,pattern_injection=rule_block,
                syntactic_injection=legacy if sample.ambiguity_type=="syntactic" else [])
