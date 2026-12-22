from dataclasses import dataclass

AGENTS = dict(lexical="lexical6", syntactic="syntactic7", semantic="semantic6",
              pragmatic="pragmatic5", syntax="syntax5", language_error="language6")
LABELS = dict(lexical="Lexical Ambiguity", syntactic="Syntactic Ambiguity",
              semantic="Semantic/Scope Ambiguity", pragmatic="Pragmatic Ambiguity",
              syntax="Syntax Ambiguity", language_error="Language Error Ambiguity")
@dataclass(frozen=True)
class Sample:
    sample_id: str
    requirement: str
    ambiguity_type: str

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in
                   (self.sample_id, self.requirement, self.ambiguity_type)):
            raise ValueError("Expected nonempty text fields")
        if self.ambiguity_type not in AGENTS:
            raise ValueError("Expected a known category")

def locations(text, quote):
    positions=[]
    start=0
    while quote and (i := text.find(quote, start)) >= 0:
        positions.append([i, i+len(quote)])
        start=i+1
    return positions

