"""Independent local evidence for the interpretation-set gate."""
from functools import lru_cache



@lru_cache
def parser():
    import spacy
    return spacy.load("en_core_web_sm")


def inspect(requirement, category, parsed, items, evidence, *, context=""):
    """Populate evidence and narrow or withhold the existing extractor's verdict."""
    if category == "lexical":
        from mechanisms.mechanism_1.lexical_evidence import inspect_lexical

        inspect_lexical(requirement, parsed, items, evidence, parser)
        return
    if category == "syntactic":
        from mechanisms.mechanism_1.syntactic_evidence import inspect_syntactic

        inspect_syntactic(requirement, parsed, items, evidence, parser)
        return
    if category == "semantic":
        from mechanisms.mechanism_1.semantic_evidence import inspect_semantic

        inspect_semantic(requirement, parsed, items, evidence, parser)
        return
    if category == "pragmatic":
        from mechanisms.mechanism_1.pragmatic_evidence import inspect_pragmatic

        inspect_pragmatic(requirement, parsed, items, evidence, parser, context)
        return
    if category == "grammatical":
        from mechanisms.mechanism_1.grammatical_evidence import inspect_grammatical

        inspect_grammatical(requirement, parsed, items, evidence, parser, context)
        return
    if category == "language_error":
        from mechanisms.mechanism_1.language_error_evidence import inspect_language_error

        inspect_language_error(requirement, parsed, items, evidence, parser)
