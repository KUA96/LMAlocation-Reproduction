"""Offline geometry and archived-evidence controls."""
import unittest
from pathlib import Path
import sys

from mechanisms.m123_v4.candidate_generation import Evidence, Hint, Scope, generate
from mechanisms.m123_v4.candidate_categories import (RootOnly, Syntactic, Grammatical,
    Semantic, LanguageError, Pragmatic, category_rules, phrase_records)


def phrase(text, tree):
    return phrase_records(text, [dict(start=0,end=len(text),tree=tree)])


def token(index,text,start,pos,dep,head):
    return dict(index=index,text=text,start=start,end=start+len(text),pos=pos,dependency=dep,head=head)


class CandidateTests(unittest.TestCase):
    def test_all_routes(self):
        for c in ("lexical","syntactic","semantic","pragmatic","syntax","language_error"):
            with self.subTest(category=c):
                p=generate("word then", [[0,4]], Evidence(), category_rules(c))
                self.assertEqual(p["S_in"][0]["source_spans"],[[0,4]])

    def test_exact_coordinates_and_partitions_not_text(self):
        class Both(RootOnly):
            def subsets(self,text,roots,evidence):
                if roots==((0,3),(4,7)):
                    return Scope((Hint(((0,3),),"a",{}),Hint(((4,7),),"b",{}),Hint(((0,3),),"c",{})))
                return Scope()
        r=generate("the the",[[0,3],[4,7]],Evidence(),Both())
        self.assertEqual(len(r["S_in"]),3)
        self.assertEqual(r["S_in"][1]["quotes"],r["S_in"][2]["quotes"])
        self.assertEqual({o["rule"] for o in r["S_in"][1]["origins"]},
                         {"a", "c", "singleton_component"})

    def test_singleton_components_preserve_whole_intervals(self):
        root = [[0, 3], [4, 9], [10, 22]]
        planned = generate("All their at least one", root, Evidence(), RootOnly())
        self.assertEqual([c["quotes"] for c in planned["S_in"]],
                         [["All", "their", "at least one"], ["All"], ["their"], ["at least one"]])
        self.assertFalse(planned["S_out"])
        limited = generate("All their at least one", root, Evidence(), RootOnly(), limit=3)
        self.assertFalse(limited["search"]["complete"])

    def test_left_right_both_repartition_and_cross_pool_deduplication(self):
        class Windows(RootOnly):
            def subsets(self,text,roots,evidence):
                if roots==((0,11),):
                    return Scope((Hint(((2,5),),"repartition",{}),))
                if roots==((0,7),):
                    return Scope((Hint(((2,7),),"root_again",{}),))
                return Scope()

            def neighbors(self,text,roots,evidence):
                return {"left":Scope((Hint(((0,1),),"left",{}),)),
                        "right":Scope((Hint(((8,11),),"right",{}),))}
        r=generate("a red x box",[[2,7]],Evidence(),Windows())
        self.assertEqual({o["side"] for x in r["S_out"] for o in x["origins"] if o["stage"]=="C2"},{"left","right","both"})
        self.assertEqual(len(r["S_in"]),1)
        self.assertEqual({o["stage"] for o in r["S_in"][0]["origins"]},{"C1_root","C3"})
        self.assertTrue(any(o["stage"]=="C3" for x in r["S_out"] for o in x["origins"]))
        low=generate("a red x box",[[2,7]],Evidence(),Windows(),2)
        self.assertTrue(low["search"]["truncated"])
        self.assertGreater(low["search"]["truncation_count"],0)

    def test_st_complete_substructure_and_nested_modifier(self):
        text="read records in class"
        tree="(VP (VB read) (NP (NNS records) (PP (IN in) (NP (NN class)))))"
        r=generate(text,[[5,len(text)]],Evidence(phrases=phrase(text,tree)),Syntactic())
        labels={o["rule"] for x in r["S_in"] for o in x["origins"]}
        self.assertTrue({"ST-R1","ST-R2"}<=labels)
        self.assertFalse(r["search"]["left"])

    def test_st_coordination_and_composite_connector(self):
        text="red books and blue pens"
        tree="(NP (NP (JJ red) (NNS books)) (CC and) (NP (JJ blue) (NNS pens)))"
        r=generate(text,[[0,len(text)]],Evidence(phrases=phrase(text,tree)),Syntactic())
        self.assertTrue(any("ST-R3"==o["rule"] for x in r["S_in"] for o in x["origins"]))
        # Enclosing VP allows a complete conjunct/subtree to be a strict subset.
        text="store red books and blue pens today"
        tree="(VP (VB store) (NP (NP (JJ red) (NNS books)) (CC and) (NP (JJ blue) (NNS pens))) (ADVP (RB today)))"
        r=generate(text,[[0,len(text)]],Evidence(phrases=phrase(text,tree)),Syntactic())
        self.assertTrue(any("ST-R4"==o["rule"] for x in r["S_in"] for o in x["origins"]))

    def test_syntax_modal_reduction_and_expand_reapply(self):
        text="will be released"
        tree="(VP (MD will) (VP (VB be) (VP (VBN released))))"
        e=Evidence(phrases=phrase(text,tree))
        r=generate(text,[[0,len(text)]],e,Grammatical())
        self.assertEqual([x["quotes"] for x in r["S_in"]],[["will be released"],["be released"]])
        r=generate(text,[[5,len(text)]],e,Grammatical())
        self.assertEqual([x["quotes"] for x in r["S_out"]],[["will be released"]])
        self.assertTrue(any(o["stage"]=="C3" for o in r["S_in"][0]["origins"]))

    def test_semantic_preserves_components_and_rules(self):
        text="Most students read this book"
        ts=(token(0,"Most",0,"DET","det",1),token(1,"students",5,"NOUN","nsubj",2),
            token(2,"read",14,"VERB","ROOT",2),token(3,"this",19,"DET","det",4),
            token(4,"book",24,"NOUN","obj",2))
        e=Evidence(tokens=ts)
        r=generate(text,[[0,4]],e,Semantic())
        self.assertEqual([x["quotes"] for x in r["S_out"]],[["Most","this"]])
        self.assertTrue(any(o["stage"]=="C3" for o in r["S_in"][0]["origins"]))

    def test_le_morphology_uses_independent_rule(self):
        text="Many student arrive"
        ts=(token(0,"Many",0,"DET","det",1),token(1,"student",5,"NOUN","nsubj",2),
            token(2,"arrive",13,"VERB","ROOT",2))
        fact=dict(kind="agreement",rule="plural_quantifier_singular_noun",char_start=5,char_end=12,text="student")
        e=Evidence(tokens=ts,independent={"error_evidence":{"rules":[fact]}})
        r=generate(text,[[0,12]],e,LanguageError())
        self.assertEqual(r["S_in"][1]["quotes"],["student"])
        self.assertEqual(r["S_in"][1]["origins"][0]["rule"],"LE-R2")
        r=generate(text,[[0,4]],e,LanguageError())
        self.assertTrue(any(c["quotes"]==["student"] and c["kind"]=="repartition" for c in r["S_out"]))

    def test_le_collocation_requires_multitoken_structural_link(self):
        text="They do a decision"
        ts=(token(0,"They",0,"PRON","nsubj",1),token(1,"do",5,"VERB","ROOT",1),
            token(2,"a",8,"DET","det",3),token(3,"decision",10,"NOUN","obj",1))
        fact=dict(category="COLLOCATIONS",char_start=5,char_end=18,text="do a decision")
        e=Evidence(tokens=ts,independent={"error_evidence":{"language_tool":{"matches":[fact]}}})
        r=generate(text,[[0,18]],e,LanguageError())
        self.assertEqual(r["S_in"][1]["origins"][0]["rule"],"LE-R1")
        r=generate(text,[[0,18]],Evidence(independent=e.independent),LanguageError())
        self.assertEqual(len(r["S_in"]),1)

    def test_pr_disjoint_alternative_requires_inspector_relationship(self):
        text="Alex said it matters"
        evidence=dict(uncertainty_type="Reference",reference_selection=dict(token_index=2,declared={"Reference Term":"it"}),
                      pronouns=[dict(token_start=2,text="it",char_start=10,char_end=12,nominal_candidates=[dict(text="Alex")])])
        fields={"Reason Analysis":"it may refer to Alex","Possible Contexts":"Alex is an interpretation"}
        r=generate(text,[[0,4]],Evidence(independent=evidence,agent_fields=fields),Pragmatic())
        self.assertEqual(r["S_out"][0]["kind"],"alternative")
        self.assertEqual(r["S_out"][0]["source_spans"],[[10,12]])

    def test_empty_root_and_invalid_coordinates(self):
        r=generate("word",[],Evidence(),RootOnly())
        self.assertEqual(r["S_in"][0]["source_spans"],[])
        self.assertFalse(r["search"]["complete"])
        with self.assertRaises(ValueError):
            generate("word",[[0,8]],Evidence(),RootOnly())

