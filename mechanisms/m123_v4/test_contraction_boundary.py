"""Offline CBR-R1 controls using marked synthetic token fixtures."""
import unittest

from .candidate_categories import RootOnly
from .candidate_generation import Evidence, Hint, Scope, generate
from .contraction_boundary import recover


def token(text, start, pos, lemma):
    return dict(text=text, start=start, end=start + len(text), pos=pos, lemma=lemma)


class ContractionBoundaryTests(unittest.TestCase):
    def test_supported_forms_require_token_and_lemma_evidence(self):
        for full, stem, lemma in (("didn't","did","do"),("isn't","is","be"),("don't","do","do"),
                                 ("can't","ca","can"),("DIDN’T","DID","do")):
            with self.subTest(full=full):
                split=len(stem)
                outcome=recover(full,((split,len(full)),),(
                    token(stem,0,"AUX",lemma),token(full[split:],split,"PART","not")))[0]
                self.assertEqual(outcome.status,"confirmed")
                self.assertEqual(outcome.coordinates,((0,len(full)),))

    def test_full_word_and_unmarked_suffix_leave_root_alone(self):
        text="I didn't agree"
        tokens=(token("did",2,"AUX","do"),token("n't",5,"PART","not"))
        for root in ([[2,8]],[[9,14]]):
            out=generate(text, root, Evidence(wordforms=tokens), RootOnly())
            self.assertEqual(out["S_in"][0]["source_spans"],root)
            self.assertEqual(out["S_out"],[])
            self.assertEqual(out["search"]["contraction_decisions"],[])

    def test_blank_punctuation_and_ordinary_words_do_not_expand(self):
        for text,index in (("did n't",4),("did-n't",4),("did,n't",4)):
            with self.subTest(text=text):
                d=recover(text,((index,index+3),),(token("did",0,"AUX","do"),token("n't",index,"PART","not")))[0]
                self.assertEqual(d.status,"rejected")
        text="did work"
        self.assertEqual(recover(text,((4,8),),(token("work",4,"VERB","work"),)),())

    def test_absent_or_non_auxiliary_evidence_is_not_a_guess(self):
        for tokens in ((), (token("did",0,"NOUN","did"),token("n't",3,"PART","not")),
                       (token("dix",0,"AUX","do"),token("n't",3,"PART","not"))):
            output=generate("didn't",[[3,6]],Evidence(wordforms=tokens),RootOnly())
            self.assertEqual(output["S_out"],[])
        missing=generate("didn't",[[3,6]],Evidence(),RootOnly())
        self.assertFalse(missing["search"]["contraction_boundary"])
        self.assertFalse(missing["search"]["complete"])

    def test_same_form_at_different_positions_and_independent_components(self):
        text="didn't, didn't stop"
        tokens=(token("did",0,"AUX","do"),token("n't",3,"PART","not"),
                token("did",8,"AUX","do"),token("n't",11,"PART","not"))
        original=[[3,6],[11,14],[15,19]]
        out=generate(text,original,Evidence(wordforms=tokens),RootOnly())
        self.assertEqual(out["S_in"][0]["source_spans"],original)
        self.assertEqual([c["source_spans"] for c in out["S_out"]],
                         [[[0,6],[11,14],[15,19]],[[3,6],[8,14],[15,19]]])
        for root,full in (([[3,6]],[[0,6]]),([[11,14]],[[8,14]])):
            out=generate(text,root,Evidence(wordforms=tokens),RootOnly())
            self.assertEqual(out["S_out"][0]["source_spans"],full)

    def test_different_contractions_in_same_sentence(self):
        text="can't and won't"
        evidence=Evidence(wordforms=(token("ca",0,"AUX","can"),token("n't",2,"PART","not"),
                                     token("wo",10,"AUX","will"),token("n't",12,"PART","not")))
        out=generate(text,[[12,15]],evidence,RootOnly())
        self.assertEqual(out["S_out"][0]["source_spans"],[[10,15]])

    def test_deduplicates_against_existing_window(self):
        class Existing(RootOnly):
            def neighbors(self,text,roots,evidence):
                return {"left":Scope((Hint(((0,3),),"prior_rule",{}),))}
        tokens=(token("did",0,"AUX","do"),token("n't",3,"PART","not"))
        out=generate("didn't",[[3,6]],Evidence(wordforms=tokens),Existing())
        self.assertEqual(len(out["S_out"]),1)
        self.assertEqual({o["rule"] for o in out["S_out"][0]["origins"]},{"prior_rule","CBR-R1"})
        self.assertTrue(out["search"]["complete"])

    def test_does_not_merge_adjacent_original_components(self):
        out=generate("didn't",[[0,3],[3,6]],Evidence(wordforms=(
            token("did",0,"AUX","do"),token("n't",3,"PART","not"))),RootOnly())
        self.assertEqual(out["S_out"],[])
        self.assertEqual(out["search"]["contraction_decisions"][0]["status"],"rejected")

    def test_candidate_cap_marks_unretained_recovery(self):
        out=generate("didn't",[[3,6]],Evidence(wordforms=(
            token("did",0,"AUX","do"),token("n't",3,"PART","not"))),RootOnly(),limit=1)
        self.assertEqual(out["S_out"],[])
        self.assertTrue(out["search"]["truncated"])
        self.assertFalse(out["search"]["complete"])
        self.assertEqual(out["search"]["events"][0]["omitted"][0]["origins"][0]["rule"],"CBR-R1")

