import json
import unittest

from .contracts import adapt
from .contraction_boundary import recover
from .engine import verify
from .mock import replay
from .rules import Registry
from .semantic_scope_experiments import ReviewedScope, reading_binding, register_semantic_experiments
from .test_framework import agent, response


def token(index,text,start,pos,dep,head):
    return dict(index=index,text=text,start=start,end=start+len(text),pos=pos,dependency=dep,head=head)


TEXT="I usually hammer a wall"
TOKENS=(token(0,"I",0,"PRON","nsubj",2),token(1,"usually",2,"ADV","advmod",2),
        token(2,"hammer",10,"VERB","ROOT",2),token(3,"a",17,"DET","det",4),token(4,"wall",19,"NOUN","dobj",2))


class ScopeExperiments(unittest.TestCase):
    def run_case(self,text=TEXT,tokens=TOKENS,root=((17,18),),pairs=(((2,9),"frequency"),),
                 quantifier=(17,18),one=False,two=True,inner="Contradicted",outer="Supported",
                 reviewed=True,category="semantic",invalid=False,cap_incomplete=False,direct=False):
        raw=agent(category,root=[list(x) for x in root])
        raw["sample"]["text"]=text
        raw["parsed"]["raw_trigger_span"]=json.dumps([text[a:b] for a,b in root])
        if invalid:
            raw["parsed"]["source_trigger"]["mapping_status"]="partial_success"
        job=adapt(raw)
        proofs=[ReviewedScope(text,quantifier,op,role,reading_binding(job["initial_interpretations"]),
                    "Synthetic fixture: reviewed truth-conditional contrast") for op,role in pairs] if reviewed else []
        reg=Registry()
        if category=="semantic":
            register_semantic_experiments(reg,proofs,rule_one=one,rule_two=two,direct_pass=direct)
        else:
            from .mock import MockRules
            reg.register(category,MockRules())
        frozen=None
        if cap_incomplete:
            frozen=dict(sample_id="mock",category="semantic",requirement=text,g0=[list(x) for x in root],
                archive="fixture",inspector_evidence={},search=dict(inward=False,complete=False,truncated=False),
                S_in=[dict(id="S0",kind="root",source_spans=[list(x) for x in root],quotes=[text[a:b] for a,b in root],
                origins=[dict(stage="C1_root",rule="Agent",basis={},parent=None)])],S_out=[])
        def exchange(q):
            if direct and reviewed and pairs and not invalid and category=="semantic":
                self.fail("direct-path fixture must not exchange")
            states={c["id"]:outer if c["kind"]=="expansion" else inner for c in q["candidates"]}
            return replay(q,json.dumps(response(q,states)))
        return verify(job,reg,exchange,inspector=lambda _:dict(structural_relations=tokens),frozen_candidates=frozen)

    def test_negation_singletons_rejected_joint_retained(self):
        text="I didn't feed a dog"
        toks=(token(0,"I",0,"PRON","nsubj",3),token(1,"did",2,"AUX","aux",3),
              token(2,"n't",5,"PART","neg",3),token(3,"feed",9,"VERB","ROOT",3),
              token(4,"a",14,"DET","det",5),token(5,"dog",16,"NOUN","dobj",3))
        args=dict(text=text,tokens=toks,root=((2,8),(14,15)),pairs=(((2,8),"negation"),),quantifier=(14,15),
                  one=True,two=False,inner="Supported")
        r=self.run_case(**args)
        self.assertEqual(r["candidate_checks"]["S0"]["rule_status"],"pass")
        self.assertEqual([r["candidate_checks"][i]["rule_status"] for i in ("S1","S2")],["reject","reject"])
        self.assertTrue(all(x["llm_sufficiency"]=="Supported" for x in r["candidate_checks"].values()))
        self.assertTrue(all(x["rule_status"]=="pass" for x in self.run_case(**args,reviewed=False)["candidate_checks"].values()))

    def test_usually_expansion_can_publish(self):
        r=self.run_case()
        self.assertEqual(r["execution_status"],"success",r["fallback_reason"])
        self.assertEqual(r["candidate_plan"][1]["quotes"],["usually","a"])
        self.assertEqual(r["candidate_checks"]["S0"]["qualification"],"excluded")
        self.assertEqual(r["location_output_status"],"m123_improved")

    def test_each_or_every_expansion(self):
        for operator in ("each","every"):
            with self.subTest(operator=operator):
                text=f"{operator} man feeds a cat"
                n=len(operator)
                toks=(token(0,operator,0,"DET","det",1),token(1,"man",n+1,"NOUN","nsubj",2),
                      token(2,"feeds",n+5,"VERB","ROOT",2),token(3,"a",n+11,"DET","det",4),
                      token(4,"cat",n+13,"NOUN","dobj",2))
                a=(n+11,n+12)
                r=self.run_case(text,toks,(a,),(((0,n),"quantifier"),),a)
                self.assertEqual(r["final_trigger_quotes"],[operator,"a"])

    def test_only_expansion(self):
        text="I only hammer a wall"
        tokens=(TOKENS[0],token(1,"only",2,"ADV","advmod",2),token(2,"hammer",7,"VERB","ROOT",2),
                token(3,"a",14,"DET","det",4),token(4,"wall",16,"NOUN","dobj",2))
        r=self.run_case(text,tokens,((14,15),),(((2,6),"focus"),),(14,15))
        self.assertEqual(r["final_trigger_quotes"],["only","a"])

    def test_no_operator_or_unreviewed_relation(self):
        for kw in (dict(pairs=()),dict(reviewed=False),dict(pairs=(((2,9),"negation"),))):
            r=self.run_case(**kw,inner="Supported")
            self.assertEqual(len(r["candidate_plan"]),1)
            self.assertEqual(r["candidate_checks"]["S0"]["rule_status"],"pass")

    def test_multiple_independent_expansions(self):
        text=TEXT+" only"
        tokens=TOKENS+(token(5,"only",24,"ADV","advmod",2),)
        r=self.run_case(text,tokens,pairs=(((2,9),"frequency"),((24,28),"focus")))
        self.assertEqual([c["quotes"] for c in r["candidate_plan"]],[["a"],["usually","a"],["a","only"]])
        self.assertEqual(r["fallback_reason"],"multiple_minima")
        self.assertEqual(r["final_trigger_quotes"],["a"])

    def test_bad_expansion_or_incomplete_scope_falls_back(self):
        for kw in (dict(outer="Unknown"),dict(outer="Contradicted"),dict(cap_incomplete=True)):
            with self.subTest(**kw):
                r=self.run_case(**kw)
                self.assertEqual(r["final_trigger_quotes"],["a"])
                self.assertEqual(r["location_output_status"],"agent_preserved")

    def test_root_veto_does_not_bypass_expansion_gate(self):
        for status in ("Unknown","Supported"):
            r=self.run_case(inner=status)
            self.assertFalse(r["expansion_enabled"])
            self.assertEqual(r["candidate_checks"]["S0"]["qualification"],"excluded")
            self.assertEqual(r["candidate_checks"]["S1"]["llm_sufficiency"],"not_evaluated")
            self.assertEqual(r["final_trigger_quotes"],["a"])

    def test_direct_usually_no_llm_and_preserves_provenance(self):
        r=self.run_case(direct=True)
        self.assertEqual(r["execution_status"],"success",r["fallback_reason"])
        self.assertEqual(r["joint2_status"],"skipped_by_rule")
        self.assertIsNone(r["request"])
        self.assertIsNone(r["raw_response"])
        self.assertEqual(r["delivery_status"],"not_attempted")
        self.assertEqual(r["final_trigger_quotes"],["usually","a"])
        self.assertEqual(r["candidate_checks"]["S0"]["qualification"],"excluded")
        self.assertEqual(r["candidate_checks"]["S1"]["llm_sufficiency"],"not_evaluated")
        self.assertEqual(r["rule_pass_records"][0]["rule_id"],"SEM-INDEFINITE-SCOPE")

    def test_direct_uppercase_a(self):
        text="A doctor sees each patient"
        toks=(token(0,"A",0,"DET","det",1),token(1,"doctor",2,"NOUN","nsubj",2),
              token(2,"sees",9,"VERB","ROOT",2),token(3,"each",14,"DET","det",4),
              token(4,"patient",19,"NOUN","dobj",2))
        r=self.run_case(text,toks,((0,1),),(((14,18),"quantifier"),),(0,1),direct=True)
        self.assertEqual(r["final_trigger_quotes"],["A","each"])
        self.assertEqual(r["joint2_status"],"skipped_by_rule")

    def cbr_case(self, *, cbr=True, duplicate=False, repeated=False, wrong_origin=False, wrong_tokens=False):
        prefix = "I didn't say " if repeated else ""
        text = prefix + "I didn't feed a dog"
        offset = len(prefix)
        toks = (
            token(0,"I",offset,"PRON","nsubj",3), token(1,"did",offset+2,"AUX","aux",3),
            token(2,"n't",offset+5,"PART","neg",3), token(3,"feed",offset+9,"VERB","ROOT",3),
            token(4,"a",offset+14,"DET","det",5), token(5,"dog",offset+16,"NOUN","dobj",3),
        )
        raw = agent(root=[[offset+5,offset+8],[offset+14,offset+15]])
        raw["sample"]["text"] = text
        raw["parsed"]["raw_trigger_span"] = json.dumps(["n't","a"])
        job = adapt(raw)
        root = tuple(map(tuple, job["coordinate_mapping_record"]["spans"]))
        words = [dict(t,lemma={"did":"do","n't":"not"}.get(t["text"],t["text"])) for t in toks]
        decision = recover(text,root,words)[0]
        bound = ReviewedScope(text,root[1],(offset+2,offset+8),"negation",
                              reading_binding(job["initial_interpretations"]),"synthetic reviewed scope")
        frozen = dict(sample_id="mock",category="semantic",requirement=text,g0=root,archive="fixture",
            inspector_evidence={},search=dict(inward=True,complete=True,truncated=False),
            S_in=[dict(id="S0",kind="root",source_spans=root,quotes=["n't","a"],
                origins=[dict(stage="C1_root",rule="Agent",basis={},parent=None)])],S_out=[])
        if cbr:
            basis = dict(decision.evidence)
            if wrong_tokens:
                basis["left_tokens"] = [dict(basis["left_tokens"][0],text="forged")]
            origin = dict(stage="C2",rule="other" if wrong_origin else "CBR-R1",side="boundary",basis=basis,parent=root)
            frozen["S_out"].append(dict(id="original_cbr",kind="expansion",
                source_spans=decision.coordinates,quotes=["didn't","a"],origins=[origin]))
            if duplicate:
                frozen["S_out"].append(dict(frozen["S_out"][0],id="duplicate_cbr"))
        reg = Registry()
        register_semantic_experiments(reg,[bound],rule_one=True,direct_pass=True)
        result = verify(job,reg,lambda _:self.fail("CBR direct path must not exchange"),
                        inspector=lambda _:dict(structural_relations=toks),frozen_candidates=frozen)
        self.assertEqual(result["execution_status"],"success",result["fallback_reason"])
        self.assertEqual(result["original_input"],job)
        self.assertEqual(result["joint2_status"],"skipped_by_rule")
        self.assertIsNone(result["request"])
        self.assertIsNone(result["raw_response"])
        return result, root, decision.coordinates

    def test_direct_negation_binds_frozen_cbr_and_preserves_quantifier(self):
        r,root,expected=self.cbr_case()
        self.assertEqual(r["selected_candidate"],"S3")
        self.assertEqual(r["final_spans"],[list(x) for x in expected])
        self.assertEqual(r["final_trigger_quotes"],["didn't","a"])
        self.assertEqual(r["candidate_plan"][0]["source_spans"],[list(x) for x in root])
        self.assertEqual(r["candidate_plan"][0]["quotes"],["n't","a"])
        self.assertEqual(r["location_output_status"],"m123_improved")
        self.assertEqual(r["rule_pass_records"][0]["cbr_r1_provenance"]["archive_candidate_id"],"original_cbr")
        for cid in ("S0","S1","S2"):
            self.assertEqual(r["candidate_checks"][cid]["rule_status"],"reject")

    def test_direct_negation_falls_back_when_cbr_not_proven(self):
        for config in (dict(cbr=False),dict(wrong_origin=True),dict(wrong_tokens=True)):
            with self.subTest(**config):
                r,root,_=self.cbr_case(**config)
                self.assertEqual(r["fallback_reason"],"cbr_boundary_candidate_unavailable")
                self.assertEqual(r["final_spans"],[list(x) for x in root])
                self.assertEqual(r["location_output_status"],"agent_preserved")
                self.assertFalse(r["rule_pass_records"])

    def test_direct_negation_dedups_archived_boundary_candidates(self):
        r,root,expected=self.cbr_case(duplicate=True)
        self.assertEqual(len(r["candidate_plan"]),4)
        self.assertEqual(len(r["rule_pass_records"]),1)
        self.assertEqual(r["final_spans"],[list(x) for x in expected])

    def test_direct_negation_uses_anchored_occurrence_not_first_suffix(self):
        r,root,expected=self.cbr_case(repeated=True)
        self.assertEqual(r["final_spans"],[list(x) for x in expected])
        self.assertGreater(r["final_spans"][0][0],2)
        self.assertEqual(r["final_spans"][1],list(root[1]))

    def test_direct_incomplete_and_competing_fall_back(self):
        r=self.run_case(direct=True,cap_incomplete=True)
        self.assertEqual(r["fallback_reason"],"search_incomplete")
        self.assertEqual(r["final_trigger_quotes"],["a"])
        text=TEXT+" only"
        r=self.run_case(text,TOKENS+(token(5,"only",24,"ADV","advmod",2),),
                        pairs=(((2,9),"frequency"),((24,28),"focus")),direct=True)
        self.assertEqual(r["fallback_reason"],"multiple_minima")
        self.assertEqual(r["final_trigger_quotes"],["a"])
        self.assertEqual(len(r["rule_pass_records"]),2)

    def test_failed_coordinates_and_nonsemantic(self):
        self.assertEqual(self.run_case(invalid=True)["location_output_status"],"agent_failed")
        for cat in ("lexical","syntactic","pragmatic","syntax","language_error"):
            r=self.run_case(category=cat,inner="Supported")
            self.assertEqual(len(r["candidate_plan"]),1)
            self.assertEqual(r["final_trigger_quotes"],["a"])

if __name__=="__main__": unittest.main()
