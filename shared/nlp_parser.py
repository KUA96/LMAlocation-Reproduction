"""Lazy spaCy loader used by archived v4 regression fixtures."""
from functools import lru_cache



@lru_cache
def parser():
    import spacy
    return spacy.load("en_core_web_sm")
