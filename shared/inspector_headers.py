"""Frozen semantic reply heading normalization."""
import re


def _semantic_headers(text):
    # Normalize a labeled heading for the legacy extractor, keeping its body verbatim.
    return re.sub(r"(?m)^([ \t]*(?:[-*][ \t]+)?Reading[ \t]+[A-Z])[ \t]*"
                  r"(?:（[^）\n]+）|\([^()\n]+\))[ \t]*[:：]", r"\1:", text)
