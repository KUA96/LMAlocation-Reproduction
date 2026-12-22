import unittest

from .rules import Registry


def candidate(text, a, b):
    return dict(kind="root", source_spans=[[a,b]], quotes=[text[a:b]])


class LocalCategoryTests(unittest.TestCase):
    def test_lexical_needs_aligned_context_and_applicable_sense(self):
        rule = Registry().get("lexical")
        text = "He saw a bat."
        root = ((9,12),)
        evidence = {"joint_structure_context": dict(text=text, root=root),
                    "archived_local_observations": [
                        dict(evidence_type="contextual_evidence", candidate_id="E1",
                             evidence_content=dict(word="bat", pos="NOUN", head="saw",
                                                   coordinates=[dict(char_start=9,char_end=12,text="bat")]))]}
        c = candidate(text, 9, 12)
        self.assertEqual(rule.check(c,evidence,[])[0], "unknown")
        evidence["archived_local_observations"].append(
            dict(evidence_type="applicable_senses", candidate_id="E1", evidence_content=[{"sense":"bat.n.01"}]))
        self.assertEqual(rule.check(c,evidence,[])[0], "pass")
        self.assertEqual(rule.check(dict(c,quotes=["bag"]),evidence,[])[0], "reject")

    def test_pragmatic_needs_reference_binding_not_pronoun_tag(self):
        rule = Registry().get("pragmatic")
        text = "The system opens it."
        mention=dict(text="it",char_start=17,char_end=19,token_start=3,dependency="dobj",
                     morphology={"PronType":"Prs"},nominal_candidates=[{"text":"system"}])
        packet = dict(joint_structure_context=dict(text=text,root=((17,19),),reason_analysis="system"),
                      archived_reference_evidence=dict(pronouns=[mention]))
        c=candidate(text,17,19)
        self.assertEqual(rule.check(c,packet,[])[0],"unknown")
        packet["archived_reference_evidence"]["reference_selection"]=dict(
            token_index=3,declared={"Reference Term":"it"})
        self.assertEqual(rule.check(c,packet,[])[0],"pass")
        mention["morphology"]["PronType"]="Rel"
        self.assertEqual(rule.check(c,packet,[])[0],"reject")

    def test_error_needs_unique_dependency_backed_anchor(self):
        rule=Registry().get("language_error")
        text="They works."
        packet=dict(joint_structure_context=dict(text=text,root=((5,10),),tokens=(
            dict(index=0,text="They",start=0,end=4,head=1),
            dict(index=1,text="works",start=5,end=10,head=1))),
            archived_error_evidence=dict(language_tool=dict(matches=[])))
        c=candidate(text,5,10)
        self.assertEqual(rule.check(c,packet,[])[0],"unknown")
        packet["archived_error_evidence"]["rules"]=[
            dict(kind="agreement",rule="plural_subject_singular_present",char_start=5,char_end=10,text="works")]
        self.assertEqual(rule.check(c,packet,[])[0],"pass")
