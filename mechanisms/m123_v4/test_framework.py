import json
from itertools import combinations
from copy import deepcopy
from pathlib import Path
import unittest

from .contracts import GROUPS, adapt
from .engine import verify
from .mock import MockRules, replay
from .protocol import DeliveryUnknown, Receipt
from .rules import Registry, strict


def agent(category="semantic", root=None):
    root = [[0, 4]] if root is None else root
    field = GROUPS[category][0]
    label = {"lexical": "Sense", "syntactic": "解析路径", "semantic": "Reading",
             "pragmatic": "Context", "syntax": "Pattern", "language_error": "Fix"}[category]
    block = f"- {label} A: Reading one\n- {label} B: Reading two"
    return dict(sample=dict(sample_id="mock", category=category, text="only red blue green"),
                parsed=dict(raw_response="original response", response_envelope={"raw": "provider"},
                            reason_analysis="original reason", raw_trigger_span="only",
                            parsed={"Reason Analysis": "original reason", field: block},
                            candidate_interpretations=dict(field=field, raw=block),
                            source_trigger=dict(spans=root, mapping_status="success", text="only")))


def claim(status, quote):
    return dict(status=status, evidence=[quote], reason="synthetic")


def response(request, states=None, *, p1="Supported", d="Supported", revision=False, recheck="Supported"):
    quote = request["requirement"].strip()[0]
    reads = deepcopy(request["original_interpretations"])
    originals = request["interpretation_versions"]
    final_versions = dict(originals)
    revisions = [dict(id="E1", text="Edited reading", source_version=originals["E1"], version="R:E1",
                      reason="synthetic", evidence=[quote])] if revision else []
    if revision and recheck == "Supported":
        final_versions["E1"] = "R:E1"
    ids = [r["id"] for r in reads]
    pairs = [list(p) for p in combinations(ids, 2)]
    return dict(initial_p=[dict(id=i, **claim(p1 if i == "E1" else "Supported", quote)) for i in ids],
                initial_d=[dict(ids=p, **claim(d, quote)) for p in pairs], revisions=revisions,
                recheck_p=[dict(id="E1", version="R:E1", **claim(recheck, quote))] if revision else [],
                recheck_d=[dict(ids=["E1", "E2"], versions=["R:E1", originals["E2"]], **claim(recheck, quote))] if revision else [],
                candidates=[dict(id=c["id"], versions=[final_versions[i] for i in ids], coverage=[dict(id=r["id"], **claim(states[c["id"]], quote)) for r in reads],
                                 distinctions=[dict(ids=p, **claim(states[c["id"]], quote)) for p in pairs])
                            for c in request["candidates"] if c["id"] in states])


class FrameworkTests(unittest.TestCase):
    def invoke(self, *, job=None, rules=None, states=None, change=None, failure=None, **kw):
        job = adapt(agent()) if job is None else job
        rules = rules or MockRules([[(0, 2)]], [[(0, 8)]])
        states = {"S0": "Supported", "S1": "Contradicted"} if states is None else states
        registry = Registry()
        registry.register(job["ambiguity_type"], rules)
        before = deepcopy(job)
        calls = []

        def exchange(req):
            calls.append(deepcopy(req))
            if failure:
                raise failure
            value = response(req, states, **kw)
            raw = change(value) if change else value
            return replay(req, raw if isinstance(raw, str) else json.dumps(raw))

        result = verify(job, registry, exchange, inspector=lambda j: dict(structural_relations=[], evidence={"private": True}))
        self.assertEqual(job, before)
        self.assertEqual(result["reason_analysis"], before["reason_analysis"])
        self.assertEqual(result["original_input"], before)
        self.assertLessEqual(len(calls), 1)
        return result, rules, calls

    def rollback(self, result, rule, calls):
        self.assertEqual(result["execution_status"], "failed")
        self.assertEqual(result["final_spans"], [[0, 4]])
        self.assertEqual(result["location_output_status"], "agent_preserved")
        self.assertEqual(result["final_trigger_quotes"], ["only"])
        self.assertEqual(result["final_interpretations"][0]["text"], "Reading one")
        self.assertEqual(rule.checked, [])
        self.assertEqual(len(calls), 1)

    def test_six_real_archived_inputs_with_mock(self):
        keys = ("lexical_006", "syntactic_006", "semantic_038", "pragmatic_018", "syntax_013", "language_error_003")
        path = Path("experiments/agent_output_contract_audit_20261218/sample_data_flow_examples")
        for name in keys:
            with self.subTest(sample=name):
                directory = path / name
                a = json.loads((directory / "04_historical_dev77_parsed_with_mapping.json").read_bytes())
                record = json.loads((directory / "04_replayed_coordinate_mapping.json").read_bytes())
                original = json.loads((directory / "01_requirement.json").read_bytes())
                job = adapt(dict(sample=original, parsed=a), record)
                self.assertGreaterEqual(len(job["initial_interpretations"]), 2)
                plan_states = {"S0": "Supported"}
                if len(record["spans"]) > 1:
                    plan_states.update({f"S{i}": "Contradicted" for i in range(1, len(record["spans"]) + 1)})
                result, rules, calls = self.invoke(job=job, rules=MockRules(), states=plan_states)
                self.assertEqual(len(calls), 1)
                self.assertEqual(result["execution_status"], "success", result["fallback_reason"])
                self.assertEqual(result["original_input"]["original_agent_output"], a)
                self.assertEqual(result["final_spans"], record["spans"])
                self.assertEqual(rules.checked, list(plan_states))

    def test_missing_and_unmapped_input(self):
        for item in ("partial_success", "quote_not_found", "missing", "invalid", "missing_readings"):
            with self.subTest(item=item):
                job = adapt(agent())
                if item == "missing":
                    del job["requirement"]
                elif item == "invalid":
                    job["coordinate_mapping_record"]["spans"] = [[-1, 4]]
                elif item == "missing_readings":
                    del job["initial_interpretations"]
                else:
                    job["coordinate_mapping_record"]["mapping_status"] = item
                out, _, calls = self.invoke(job=job)
                self.assertEqual(out["execution_status"], "failed")
                self.assertFalse(calls)
                valid_location = item == "missing_readings"
                self.assertEqual(out["location_output_status"], "agent_preserved" if valid_location else "agent_failed")
                self.assertEqual(out["final_spans"], [[0, 4]] if valid_location else [])

    def test_root_only_preserves_agent(self):
        out, _, _ = self.invoke(rules=MockRules(), states={"S0": "Supported"})
        self.assertEqual(out["selected_candidate"], "S0")
        self.assertEqual(out["location_output_status"], "agent_preserved")

    def test_candidate_geometry_and_explanation_independence(self):
        r = MockRules([[(0, 2)], [(0, 1), (1, 2)], [(0, 2)]], [[(0, 8)]])
        first, _, _ = self.invoke(rules=r)
        job = adapt(agent())
        job["initial_interpretations"][0]["text"] = "different"
        second, _, _ = self.invoke(job=job, rules=r)
        self.assertEqual(first["candidate_plan"], second["candidate_plan"])
        self.assertEqual([x["kind"] for x in first["candidate_plan"]], ["root", "subset", "expansion"])
        self.assertTrue(strict([(1, 3)], [(0, 2), (2, 4)]))
        self.assertFalse(strict([(0, 2), (3, 4)], [(0, 2), (4, 5)]))
        bad, _, calls = self.invoke(rules=MockRules([[(-1, 2)]]))
        self.assertEqual(bad["failure_stage"], "candidate_generation")
        self.assertFalse(calls)

    def test_revisions_and_unknown(self):
        for p, d, rev, recheck, expected in [
            ("Supported", "Supported", False, "Supported", "Reading one"),
            ("Contradicted", "Supported", True, "Supported", "Edited reading"),
            ("Supported", "Contradicted", True, "Supported", "Edited reading"),
            ("Contradicted", "Supported", True, "Unknown", "Reading one"),
            ("Contradicted", "Supported", True, "Contradicted", "Reading one"),
            ("Unknown", "Supported", False, "Supported", "Reading one"),
            ("Supported", "Unknown", False, "Supported", "Reading one"),
        ]:
            with self.subTest(p=p,d=d,rev=rev,recheck=recheck):
                out, _, _ = self.invoke(p1=p,d=d,revision=rev,recheck=recheck)
                self.assertEqual(out["execution_status"], "success")
                self.assertEqual(out["final_interpretations"][0]["text"], expected)
                if p == "Unknown":
                    self.assertEqual(out["interpretation_status"]["E1"], "original_unknown")
        for p, d in [("Unknown", "Supported"),("Supported","Unknown"),("Supported","Supported")]:
            with self.subTest(p=p,d=d):
                self.rollback(*self.invoke(p1=p,d=d,revision=True))

    def test_expansion_and_minima(self):
        S, C, U = "Supported", "Contradicted", "Unknown"
        scenarios = [
            ("root", [S,C], {}, (True,True), [[0,4]], False, None),
            ("shrink", [S,S], {}, (True,True), [[0,2]], False, None),
            ("expand", [C,C,S], {}, (True,True), [[0,8]], True, None),
            ("unknown", [C,U,S], {}, (True,True), [[0,4]], False, "unresolved_candidate"),
            ("ignore", [S,C,S], {}, (True,True), [[0,4]], False, None),
            ("rule veto", [C,S,S], {"S1":"reject"}, (True,True), [[0,4]], False, "no_verified_minimum"),
            ("rule unresolved", [S,S], {"S1":"unknown"}, (True,True), [[0,4]], False, "unresolved_candidate"),
            ("incomplete subset", [C,C,S], {}, (False,True), [[0,4]], False, "search_incomplete"),
            ("incomplete expansion", [C,C,S], {}, (True,False), [[0,4]], True, "search_incomplete"),
            ("unknown strict subset", [S,U], {}, (True,True), [[0,4]], False, "unresolved_candidate"),
        ]
        for name, labels, checks, complete, coords, active, reason in scenarios:
            with self.subTest(name=name):
                rule=MockRules([[(0,2)]], [[(0,8)]], checks, complete)
                out, m, _=self.invoke(rules=rule,states={f"S{i}":x for i,x in enumerate(labels)})
                self.assertEqual(out["execution_status"], "success")
                self.assertEqual(out["expansion_enabled"], active)
                self.assertEqual(out["final_spans"], coords)
                self.assertEqual(out["location_output_status"],
                                 "agent_preserved" if coords == [[0,4]] else "m123_improved")
                self.assertEqual(out["fallback_reason"], reason)
                self.assertEqual("S2" in m.checked, active)
                if checks.get("S1")=="reject":
                    self.assertEqual(out["candidate_checks"]["S1"]["llm_sufficiency"], S)
        self.rollback(*self.invoke(states={"S0": C, "S1": C}))

    def test_multiple_minima(self):
        out, _, _=self.invoke(rules=MockRules([[(0,2)],[(2,4)]]),
                               states={k:"Supported" for k in ("S0","S1","S2")})
        self.assertEqual(out["minimal_candidates"], ["S1","S2"])
        self.assertEqual(out["fallback_reason"], "multiple_minima")
        self.assertEqual(out["location_output_status"], "agent_preserved")
        self.assertEqual(out["final_spans"], [[0, 4]])

    def test_atomic_failures(self):
        def set_field(k, value):
            return lambda x: dict(x, **{k: value})
        changes = {
            "malformed": lambda _: "{",
            "duplicate JSON key": lambda _: '{"sample_id":"mock","sample_id":"mock"}',
            "missing P": lambda x: {k:v for k,v in x.items() if k!="initial_p"},
            "candidate omitted": lambda x: dict(x,candidates=x["candidates"][:1]),
            "candidate foreign": lambda x: dict(x,candidates=[dict(x["candidates"][0],id="foreign"),x["candidates"][1]]),
            "candidate duplicate": lambda x: dict(x,candidates=x["candidates"]+[x["candidates"][0]]),
            "interpretation ID conflict": set_field("reviewed_interpretations",[dict(id="bad",text="Reading one"),dict(id="E2",text="Reading two")]),
            "interpretation text conflict": set_field("reviewed_interpretations",[dict(id="E1",text="wrong"),dict(id="E2",text="Reading two")]),
            "explicit request conflict": set_field("request_id","other"),
            "explicit sample conflict": set_field("sample_id","other"),
            "incomplete revision checks": set_field("recheck_d",[]),
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                revised = name=="incomplete revision checks"
                self.rollback(*self.invoke(change=change,revision=revised,p1="Contradicted" if revised else "Supported"))
        for exc in (OSError("transport failed"), DeliveryUnknown("TLS EOF")):
            r, rules, calls=self.invoke(failure=exc)
            self.rollback(r,rules,calls)
            self.assertEqual(r["delivery_status"], "delivery_unknown" if isinstance(exc,DeliveryUnknown) else "transport_failed")

    def test_absent_rules_are_not_pass(self):
        job = adapt(agent())
        out=verify(job,Registry(),lambda _: self.fail("exchange should not run"))
        self.assertIn("rules unavailable",out["fallback_reason"])

    def test_transport_binding(self):
        job=adapt(agent())
        registry=Registry()
        rule=MockRules()
        registry.register("semantic",rule)
        out=verify(job,registry,lambda r: Receipt("foreign",r["sample_id"],"{}"),inspector=lambda _: {})
        self.assertEqual(out["failure_stage"],"contract")
        self.assertEqual(rule.checked,[])




    def test_candidate_budget_marks_incomplete(self):
        from .contracts import Structure
        from .rules import plan

        structure = Structure("only red", "semantic", ((0, 4),), ())
        candidates, completeness = plan(structure, MockRules([[(0, 1)], [(0, 2)]], [[(0, 8)]]), 2)
        self.assertEqual(len(candidates), 2)
        self.assertEqual(completeness, dict(subset=False, expansion=False))

    def test_unknown_strict_expansion_blocks_larger_proposal(self):
        out, _, _ = self.invoke(rules=MockRules([], [[(0, 8)], [(0, 13)]]),
                               states={"S0":"Contradicted", "S1":"Unknown", "S2":"Supported"})
        self.assertTrue(out["expansion_enabled"])
        self.assertEqual(out["candidate_checks"]["S2"]["proper_candidate_ids"], ["S0", "S1"])
        self.assertEqual(out["candidate_checks"]["S2"]["irreducibility"], "not_confirmed")
        self.assertEqual(out["final_spans"], [[0, 4]])

    def test_not_evaluated_and_candidate_truth_are_distinct(self):
        out, _, _ = self.invoke(states={"S0":"Supported","S1":"Contradicted","S2":"Supported"})
        self.assertEqual(out["ignored_expansion_ids"], ["S2"])
        self.assertEqual(out["candidate_checks"]["S2"]["llm_sufficiency"], "not_evaluated")
        self.assertEqual(out["candidate_checks"]["S1"]["llm_sufficiency"], "Contradicted")

    def test_invalid_rule_aborts_tentative_revision(self):
        out, rules, _ = self.invoke(rules=MockRules(states={"S0":"bad"}), states={"S0":"Supported"},
                                    revision=True, p1="Contradicted")
        self.assertEqual(rules.checked, ["S0"])
        self.assertEqual(out["failure_stage"], "rules")
        self.assertEqual(out["final_interpretations"][0]["text"], "Reading one")
        self.assertEqual(out["candidate_checks"], {})

