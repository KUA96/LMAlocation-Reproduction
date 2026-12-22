"""Six category hooks and common candidate geometry."""
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from .contracts import GROUPS, Structure, spans


@dataclass(frozen=True)
class Scope:
    options: tuple
    complete: bool


class Rules(Protocol):
    def units(self, source: Structure): ...
    def subsets(self, source: Structure, units) -> Scope: ...
    def expansions(self, source: Structure, units) -> Scope: ...
    def check(self, candidate, inspector_evidence, final_interpretations) -> tuple[str, str]: ...


class Registry:
    def __init__(self):
        self._rules = dict.fromkeys(GROUPS)

    def register(self, category, rules: Rules):
        if category not in self._rules:
            raise ValueError("Unknown category")
        self._rules[category] = rules

    def get(self, category):
        rules = self._rules.get(category)
        if rules is None and category in {"syntactic", "syntax"}:
            from .structural_checks import STR1Rules, SYR1Rules
            rules = STR1Rules() if category == "syntactic" else SYR1Rules()
        if rules is None and category in {"lexical", "pragmatic", "language_error"}:
            from .local_category_checks import LanguageErrorRules, LexicalRules, PragmaticRules
            rules = {"lexical": LexicalRules, "pragmatic": PragmaticRules,
                     "language_error": LanguageErrorRules}[category]()
        if rules is None:
            raise ValueError(f"Category rules unavailable: {category}")
        return rules


def inside(left, right):
    """Containment of the union of half-open character intervals."""
    for start, end in left:
        cursor = start
        for a, b in right:
            if a <= cursor < b:
                cursor = b
            if cursor >= end:
                break
        if cursor < end:
            return False
    return True


def strict(left, right):
    return inside(left, right) and not inside(right, left)


def singleton_subsets(roots):
    """Keep each original component as an independent candidate."""
    if len(roots) < 2:
        return ()
    return tuple((span,) for span in roots)


SINGLETON_BASIS = "Retain one original component for independent sufficiency review"


def geometry_key(value):
    merged = []
    for a, b in value:
        if merged and a == merged[-1][1]:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return tuple(merged)


def plan(source, rules, limit, *, frozen_scopes=None):
    units = rules.units(source)
    roots = source.roots
    options = {geometry_key(roots): ("root", roots, ["Agent source_trigger"])}
    completeness = {}
    subsets = rules.subsets(source, units)
    singletons = tuple((coords, SINGLETON_BASIS) for coords in singleton_subsets(roots))
    for kind, scope in (("subset", Scope(subsets.options + singletons, subsets.complete)),
                        ("expansion", rules.expansions(source, units))):
        if type(scope.complete) is not bool:
            raise ValueError("Search completeness must be explicit")
        frozen = frozen_scopes.get(kind, Scope((), True)) if frozen_scopes is not None else Scope((), True)
        grouped = defaultdict(list)
        native = {}
        for index, (coordinates, basis) in enumerate(scope.options + frozen.options):
            coords = spans(coordinates, source.requirement)
            parent, child = (coords, roots) if kind == "subset" else (roots, coords)
            if not coords or not strict(parent, child) or not isinstance(basis, str) or not basis.strip():
                raise ValueError(f"Invalid {kind} proposal or basis")
            key = geometry_key(coords)
            grouped[key].append((coords, basis))
            if index < len(scope.options):
                native[key] = min(coords, native.get(key, coords))
        room = max(0, limit - len(options))
        completeness[kind] = scope.complete and frozen.complete and len(grouped) <= room
        for key in sorted(grouped)[:room]:
            matches = grouped[key]
            geometries = native[key] if key in native else min(coords for coords, _ in matches)
            options[key] = (kind, geometries, sorted({b for _, b in matches}))
    return [
        dict(id=f"S{i}", kind=kind, source_spans=[list(s) for s in coords],
             quotes=[source.requirement[a:b] for a, b in coords], basis=basis)
        for i, (kind, coords, basis) in enumerate(options.values())
    ], completeness

