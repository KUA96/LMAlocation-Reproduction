import json
import unittest

from .agent_span_recovery import recover_agent_spans
from .contracts import adapt
from .contraction_boundary import recover
from .engine import verify
from .mock import MockRules, replay
from .rules import Registry
from .test_framework import agent, response


def token(index, text, start, pos, dependency, head, lemma=None):
    return dict(index=index, text=text, start=start, end=start+len(text), pos=pos,
                dependency=dependency, head=head, lemma=lemma or text)


TEXT = "I didn't feed a dog."
TOKENS = (
    token(0,"I",0,"PRON","nsubj",3),
    token(1,"did",2,"AUX","aux",3,"do"),
    token(2,"n't",5,"PART","neg",3,"not"),
    token(3,"feed",9,"VERB","ROOT",3),
    token(4,"a",14,"DET","det",5),
    token(5,"dog",16,"NOUN","dobj",3),
)


def fixture(parts=None):
    parts = ["n't","a"] if parts is None else parts
    declaration = json.dumps(parts)
    original = agent()
    original["sample"]["text"] = TEXT
    original["parsed"]["raw_trigger_span"] = declaration
    original["parsed"]["source_trigger"] = dict(format="json_array", declarations=[declaration],
        status="components_unresolved", spans=[], components=[dict(text=p,span=None) for p in parts])
    return original


def input_evidence(tokens=TOKENS):
    return dict(sample_id="mock",requirement=TEXT,tokens=tokens,source="synthetic")


class RecoveryTests(unittest.TestCase):
    def recovery(self,parts=None,tokens=TOKENS):
        loc=fixture(parts)["parsed"]
        return recover_agent_spans(TEXT,loc["raw_trigger_span"],loc["source_trigger"],tokens)

    def test_unique_well_formed_component(self):
        self.assertEqual(self.recovery(["feed"])["record"]["spans"],[[9,13]])

    def test_repeated_literal_refused(self):
        job=fixture(["n't"])
        loc=job["parsed"]
        r=recover_agent_spans(TEXT+" I didn't leave.",loc["raw_trigger_span"],loc["source_trigger"],TOKENS)
        self.assertEqual(r["status"],"ambiguous_mapping")

    def test_valid_original_prioritized(self):
        old=fixture()
        mapping=dict(mapping_status="success",spans=[[5,8],[14,15]])
        job=adapt(old,mapping,recovery_evidence=input_evidence(()))
        self.assertEqual(job["coordinate_mapping_record"],mapping)
        self.assertEqual(job["agent_span_recovery"]["status"],"original_mapping_valid")

    def test_legacy_valid_mapping_preserved(self):
        old=fixture()
        mapping=dict(status="explicit_components",spans=[[5,8],[14,15]])
        old["parsed"]["source_trigger"]=mapping
        job=adapt(old,recovery_evidence=input_evidence(()))
        self.assertEqual(job["original_coordinate_mapping_record"],mapping)
        self.assertEqual(job["coordinate_mapping_record"]["spans"],mapping["spans"])
        self.assertEqual(job["agent_span_recovery"]["status"],"original_mapping_valid")

    def test_suffix_recovery_and_multispan(self):
        r=self.recovery()
        self.assertEqual(r["status"],"recovered_mapping_valid")
        self.assertEqual(r["record"]["spans"],[[5,8],[14,15]])

    def test_cbr_is_a_separate_expansion(self):
        r=self.recovery()
        root=tuple(map(tuple,r["record"]["spans"]))
        self.assertEqual(root,((5,8),(14,15)))
        expansion=recover(TEXT,root,TOKENS)[0]
        self.assertEqual(expansion.coordinates,((2,8),(14,15)))

    def test_pos_conflict(self):
        bad=tuple(dict(x,pos="NOUN") if x["text"]=="did" else x for x in TOKENS)
        self.assertEqual(self.recovery(tokens=bad)["status"],"mapping_failed")

    def test_dependency_conflict(self):
        bad=tuple(dict(x,head=5) if x["text"]=="n't" else x for x in TOKENS)
        self.assertEqual(self.recovery(tokens=bad)["status"],"mapping_failed")

    def test_invalid_token_coordinate(self):
        bad=tuple(dict(x,end=999) if x["text"]=="n't" else x for x in TOKENS)
        self.assertEqual(self.recovery(tokens=bad)["status"],"mapping_failed")

    def test_no_cross_sample_evidence(self):
        job=adapt(fixture(),recovery_evidence=dict(input_evidence(),sample_id="other"))
        self.assertEqual(job["coordinate_mapping_record"]["spans"],[])
        self.assertEqual(job["agent_span_recovery"]["status"],"mapping_failed")

    def test_failed_recovery_falls_back_to_original_failure(self):
        before=fixture()
        job=adapt(before,recovery_evidence=input_evidence(()))
        out=verify(job,Registry(),lambda _: self.fail("exchange must not run"))
        self.assertEqual(out["final_spans"],[])
        self.assertEqual(out["location_output_status"],"agent_failed")
        self.assertEqual(out["original_input"]["original_agent_output"],before["parsed"])

    def execute(self,inner,outer):
        before=fixture()
        job=adapt(before,recovery_evidence=input_evidence())
        registry=Registry()
        registry.register("semantic",MockRules(expansions=[[(2,8),(14,15)]]))
        def exchange(q):
            states={c["id"]:outer if c["kind"]=="expansion" else inner for c in q["candidates"]}
            return replay(q,json.dumps(response(q,states)))
        out=verify(job,registry,exchange,inspector=lambda _: {})
        self.assertEqual(out["execution_status"],"success")
        self.assertEqual(out["original_input"]["original_coordinate_mapping_record"]["spans"],[])
        self.assertEqual(out["original_input"]["original_agent_output"],before["parsed"])
        return out

    def test_unknown_preserves_recovered_root(self):
        out=self.execute("Unknown","Supported")
        self.assertEqual(out["final_spans"],[[5,8],[14,15]])
        self.assertFalse(out["expansion_enabled"])
        self.assertEqual(out["result_source"]["coordinates"],"agent_recovered")

    def test_formally_verified_expansion_can_replace_recovered_root(self):
        out=self.execute("Contradicted","Supported")
        self.assertEqual(out["final_spans"],[[2,8],[14,15]])
        self.assertEqual(out["result_source"]["coordinates"],"v4_verified")
        self.assertEqual(out["location_output_status"],"m123_improved")


if __name__=="__main__":
    unittest.main()
