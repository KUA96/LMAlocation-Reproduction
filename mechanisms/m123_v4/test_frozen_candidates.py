"""Joint planning and publication controls for archived candidate intake."""
import json
import unittest

from .contracts import Structure, adapt
from .engine import verify
from .frozen_candidates import frozen_scopes
from .mock import MockRules, replay
from .rules import Registry, plan
from .test_framework import agent, response


def archive(text, root, *candidates, complete=True):
    def entry(cid, kind, coords, stage, rule):
        return dict(id=cid, kind=kind, source_spans=coords, quotes=[text[a:b] for a,b in coords],
                    origins=[dict(stage=stage, rule=rule, parent=root, basis={"frozen": True})])

    value = dict(sample_id="mock", category="semantic", requirement=text, g0=root,
                 archive="fixture", inspector_evidence={}, search=dict(inward=complete,
                 complete=complete, truncated=False), S_in=[entry("S0", "root", root, "C1_root", "Agent")],
                 S_out=[])
    for i, (kind, coords, stage, rule) in enumerate(candidates, 1):
        value["S_in" if kind == "subset" else "S_out"].append(entry(f"S{i}", kind, coords, stage, rule))
    return value


class FrozenCandidateTests(unittest.TestCase):
    def run_fixture(self, value, state):
        job = adapt(agent(root=value["g0"]))
        job["requirement"] = value["requirement"]
        registry = Registry()
        registry.register("semantic", MockRules())

        def exchange(request):
            return replay(request, json.dumps(response(request, state(request["candidates"]))))

        return verify(job, registry, exchange, inspector=lambda _: {},
                      frozen_candidates=value)

    def test_cbr_keeps_source_intervals_and_requires_expansion_gate(self):
        value = archive("I didn't see a bird", [[5,8],[13,14]],
                        ("expansion", [[2,8],[13,14]], "C2", "CBR-R1"))
        def states(plan):
            return {c["id"]: ("Unknown" if c["kind"] == "root" else "Contradicted")
                    for c in plan if c["kind"] != "expansion"}

        result = self.run_fixture(value, states)
        self.assertEqual(result["execution_status"], "success", result["fallback_reason"])
        self.assertFalse(result["expansion_enabled"])
        self.assertEqual(result["final_spans"], [[5,8],[13,14]])
        self.assertEqual(result["candidate_plan"][0]["quotes"], ["n't", "a"])
        self.assertEqual(result["candidate_plan"][-1]["quotes"], ["didn't", "a"])
        item = result["frozen_candidate_intake"]["candidates"][-1]
        self.assertTrue(item["candidate_available"])
        self.assertFalse(item["candidate_review_activated"])
        approved = self.run_fixture(value, lambda plan: {
            c["id"]: "Supported" if c["kind"] == "expansion" else "Contradicted" for c in plan})
        self.assertTrue(approved["expansion_enabled"])
        self.assertEqual(approved["final_spans"], [[2,8],[13,14]])

    def test_archived_rule_types_and_provenance(self):
        for kind, span, stage, rule in (
            ("subset", [[0,4]], "C1_subset", "ST-R1"),
            ("subset", [[5,8]], "C1_subset", "SY-R1"),
            ("expansion", [[0,13]], "C2", "S-R2"),
        ):
            with self.subTest(rule=rule):
                value = archive("only red blue", [[0,8]], (kind, span, stage, rule))
                src = Structure(value["requirement"], "semantic", ((0,8),), ())
                scopes, _ = frozen_scopes(value, src, "mock")
                planned, _ = plan(src, MockRules(), 48, frozen_scopes=scopes)
                self.assertEqual(planned[-1]["source_spans"], span)
                self.assertIn(rule, planned[-1]["basis"][0])

    def test_dedup_retains_native_representation_and_distinct_positions(self):
        value = archive("red red box", [[0,11]], ("subset", [[0,3]], "C1_subset", "R1"),
                        ("subset", [[4,7]], "C1_subset", "R2"))
        src = Structure(value["requirement"], "semantic", ((0,11),), ())
        scopes, _ = frozen_scopes(value, src, "mock")
        planned, _ = plan(src, MockRules([[(0,1),(1,3)]]), 48, frozen_scopes=scopes)
        self.assertEqual([c["source_spans"] for c in planned], [[[0,11]],[[0,1],[1,3]],[[4,7]]])
        self.assertEqual(len(planned[1]["basis"]), 2)

    def test_frozen_cap_marks_incomplete(self):
        value = archive("x"*60, [[0,60]], *[
            ("subset", [[i,i+1]], "C1_subset", "R") for i in range(50)])
        src = Structure(value["requirement"], "semantic", ((0,60),), ())
        scopes, _ = frozen_scopes(value, src, "mock")
        planned, flags = plan(src, MockRules(), 48, frozen_scopes=scopes)
        self.assertEqual(len(planned), 48)
        self.assertFalse(flags["subset"])

    def test_incomplete_subset_retain_root_and_do_not_activate_expansion(self):
        value = archive("only red blue", [[0,8]], ("subset", [[0,4]], "C1_subset", "ST-R1"),
                        ("expansion", [[0,13]], "C2", "S-R2"), complete=False)
        result = self.run_fixture(value, lambda pl: {
            c["id"]: "Supported" for c in pl if c["kind"] != "expansion"})
        self.assertEqual(result["fallback_reason"], "search_incomplete")
        self.assertFalse(result["expansion_enabled"])
        self.assertEqual(result["final_spans"], [[0,8]])

    def test_invalid_quote_and_sample_are_rejected_before_exchange(self):
        value = archive("only red blue", [[0,8]], ("subset", [[0,4]], "C1_subset", "ST-R1"))
        value["S_in"][1]["quotes"] = ["not in the source"]
        result = self.run_fixture(value, lambda _: self.fail("Invalid candidate was sent"))
        self.assertEqual(result["failure_stage"], "candidate_generation")
        self.assertEqual(result["delivery_status"], "not_attempted")
        value["sample_id"] = "different"
        result = self.run_fixture(value, lambda _: self.fail("Mismatched sample was sent"))
        self.assertIn("does not match", result["fallback_reason"])
