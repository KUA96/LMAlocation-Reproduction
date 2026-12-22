import json
import unittest

from .contracts import adapt
from .engine import verify
from .mock import replay
from .rules import Registry
from .structural_checks import STR1Rules, SYR1Rules
from .test_framework import agent, response
from .test_frozen_candidates import archive


class StructuralCheckTests(unittest.TestCase):
    def check(self, category, text, tree, root, coords):
        packet = dict(joint_structure_context=dict(text=text, root=root))
        if tree:
            packet["archived_constituency"] = dict(
                text=text, sentences=[dict(start=0, end=len(text), tree=tree)])
        candidate = dict(kind="subset", source_spans=coords, quotes=[text[a:b] for a, b in coords])
        return Registry().get(category).check(candidate, packet, [])[0]

    def test_registry_defaults_and_explicit_registration(self):
        registry = Registry()
        self.assertIsInstance(registry.get("syntactic"), STR1Rules)
        self.assertIsInstance(registry.get("syntax"), SYR1Rules)
        for category in ("semantic",):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                registry.get(category)
        preferred = STR1Rules()
        registry.register("syntactic", preferred)
        self.assertIs(registry.get("syntactic"), preferred)

    def test_st_exact_nested_component_and_preserve_other_span(self):
        text = "read books in town now"
        tree = "(S (VP (VB read) (NP (NNS books)) (PP (IN in) (NP (NN town)))) (ADVP (RB now)))"
        self.assertEqual(self.check("syntactic", text, tree, ((0,18),(19,22)), ((11,18),(19,22))), "pass")
        self.assertEqual(self.check("syntactic", text, tree, ((0,18),(19,22)), ((11,18),)), "reject")
        self.assertEqual(self.check("syntactic", text, tree, ((0,18),), ((12,18),)), "reject")
        self.assertEqual(self.check("syntactic", text, None, ((0,18),), ((11,18),)), "unknown")
        self.assertEqual(self.check("syntactic", text, tree, ((0,18),), ((5,13),)), "unknown")

    def test_st_dangling_coordination(self):
        self.assertEqual(self.check("syntactic", "cats and dogs", "(NP (NNS cats) (CC and) (NNS dogs))",
                                    ((0,13),), ((0,8),)), "reject")

    def test_sy_modal_complete_core_and_unconfirmed_prefix(self):
        text = "will be run in town now"
        tree = "(S (VP (MD will) (VP (VB be) (VP (VBN run) (PP (IN in) (NP (NN town)))))) (ADVP (RB now)))"
        self.assertEqual(self.check("syntax", text, tree, ((0,19),(20,23)), ((5,19),(20,23))), "pass")
        self.assertEqual(self.check("syntax", text, tree, ((0,11),), ((5,11),)), "unknown")
        self.assertEqual(self.check("syntax", text, tree, ((0,19),), ((5,11),)), "reject")
        self.assertEqual(self.check("syntax", text, tree, ((0,19),(20,23)), ((5,19),)), "reject")
        self.assertEqual(self.check("syntax", text, None, ((0,19),), ((5,19),)), "unknown")

    def test_sy_ordinary_auxiliary_is_not_md(self):
        self.assertEqual(self.check("syntax", "has been run", "(VP (VBZ has) (VP (VBN been) (VP (VBN run))))",
                                    ((0,12),), ((4,12),)), "reject")

    def test_engine_supported_does_not_override_reject_or_unknown(self):
        text = "cats and dogs"
        for coord, rule_status, qualification in (([[0,8]], "reject", "excluded"),
                                                  ([[9,13]], "unknown", "unresolved")):
            with self.subTest(rule_status=rule_status):
                job = adapt(agent(category="syntactic", root=[[0,13]]))
                job["requirement"] = text
                value = archive(text, [[0,13]], ("subset", coord, "C1_subset", "ST-R1"))
                value["category"] = "syntactic"
                packet = dict(archived_constituency=dict(
                    text=text, sentences=[dict(start=0, end=len(text), tree="(NP (NNS cats) (CC and) (NNS dogs))")]))

                def exchange(request):
                    return replay(request, json.dumps(response(
                        request, {"S0": "Supported", "S1": "Supported"})))

                result = verify(job, Registry(), exchange, inspector=lambda _:packet,
                                frozen_candidates=value)
                self.assertEqual(result["execution_status"], "success", result["fallback_reason"])
                self.assertEqual(result["candidate_checks"]["S1"]["rule_status"], rule_status)
                self.assertEqual(result["candidate_checks"]["S1"]["qualification"], qualification)
                self.assertEqual(result["final_spans"], [[0,13]])
