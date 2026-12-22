"""Small deterministic trigger rule bank, frozen before Test."""
import re

# (rule name, priority, regex). Named captures are the individual components.
BANK = {
    "lexical": [
        ("polysemy", 3, r"\b(bank|file|light|medium|port|right|charge|plant|seal|draft|spring|match|current|scale|table|record|issue)\b"),
        ("vague_modifier", 2, r"\b(appropriate|adequate|reasonable|quickly|soon|refreshing|efficient|user-friendly|sufficient|normal|easy)\b"),
    ],
    "syntactic": [
        ("pp_after_nominal", 3, r"\b(?:a|an|the)\s+[a-z][\w-]*\s+(?P<component>with\s+(?:(?:a|an|the)\s+)?[\w-]+(?:\s+[\w-]+){0,2}?)(?=[.,;!?]|$|\s+(?:and|or|which|who)\b)"),
        ("coordination", 2, r"\b[\w-]+(?:\s+[\w-]+)?\s+(?:and|or)\s+[\w-]+\b"),
        ("final_pp", 1, r"\b(?:with|in|on|by|for|as)\s+(?:(?:a|an|the)\s+)?[\w-]+(?:\s+[\w-]+){0,2}(?=[.,;!?]|$)"),
    ],
    "semantic": [
        ("scope_pair", 3, r"\b(?P<first>every|each|all|no one|no|some|one|always|usually|generally|sometimes|often|only|never|not|\w+n['’]t)\b(?:(?![.!?;]).){1,90}?\b(?P<second>every|each|all|one|some|two|three|four|five|a|an|any|or|at least|at most)\b"),
        ("scope_cue", 1, r"\b(each|every|all|some|only|always|usually|generally|sometimes|often|never|no|any|not|at least|at most|\w+n['’]t)\b"),
    ],
    "pragmatic": [
        ("personal_reference", 3, r"\b(it|they|them|he|him|she|her|we|us|their|its)\b"),
        ("deictic_reference", 2, r"\b(this|that|these|those|there|here|you)\b"),
    ],
    "syntax": [
        ("passive_form", 3, r"\b(?:is|are|was|were|be|been|being)\s+(?:(?:always|often|sometimes|usually|already)\s+)?(?:\w+ed|worn|done|seen|known|given|made|set|built|shown|sent|held|read|written|taken|left|kept|found)\b"),
        ("modal_form", 1, r"\b(?:shall|should|may|might|must|can|could)\s+(?:not\s+)?[\w-]+\b"),
    ],
    "language_error": [
        ("missing_auxiliary", 3, r"\bit\s+(?:assumed|expected|noted|recommended|believed)\s+(?=that\b)"),
        ("repeated_function_word", 3, r"\b(?P<word>the|a|an|of|to|and|is)\s+(?P=word)\b"),
        ("grammar_mismatch", 2, r"\b(?:they\s+is|we\s+was|he\s+are|she\s+are|it\s+are|an\s+unique|a\s+hour)\b"),
        ("common_confusable", 1, r"\b(there\s+are\s+no\s+more\s+then|could\s+of|should\s+of|would\s+of|alot|recieve|teh)\b"),
    ],
}


def locate(text, category):
    candidates = []
    for name, priority, pattern in BANK[category]:
        for m in re.finditer(pattern, text, re.I):
            groups = [m.span(key) for key in ("first", "second", "component") if key in m.groupdict()]
            spans = groups or [m.span()]
            candidates.append({"rule": name, "priority": priority, "spans": spans})
    # Published design picks the highest-confidence rule. Keep the earliest
    # occurrence on ties, and all explicit components of that occurrence.
    winner = min(candidates, key=lambda c: (-c["priority"], c["spans"][0][0],
                                          c["spans"][-1][1], c["rule"]), default=None)
    return (winner["spans"] if winner else []), {"winner": winner, "candidates": candidates}

