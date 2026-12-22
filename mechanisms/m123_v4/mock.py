"""Explicit test-only category rules and transport."""
from .protocol import Receipt
from .rules import Scope


class MockRules:
    def __init__(self, subsets=(), expansions=(), states=None, complete=(True, True)):
        self.options = subsets, expansions
        self.states = states or {}
        self.complete = complete
        self.checked = []

    def units(self, source):
        return source.structural_relations

    def subsets(self, source, units):
        return Scope(tuple((x, "mock subset") for x in self.options[0]), self.complete[0])

    def expansions(self, source, units):
        return Scope(tuple((x, "mock expansion") for x in self.options[1]), self.complete[1])

    def check(self, candidate, inspector_evidence, final_interpretations):
        cid = candidate["id"]
        self.checked.append(cid)
        return self.states.get(cid, "pass"), "synthetic decision"


def replay(request, raw_response):
    return Receipt(request["request_id"], request["sample_id"], raw_response)

