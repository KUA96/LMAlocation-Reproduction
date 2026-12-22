import re
import unittest

from pipeline.trigger_coordinates import resolve


class Coordinates(unittest.TestCase):
    text="Old users read a report and a note."

    def test_contiguous_and_repeated(self):
        self.assertEqual(resolve(self.text,"Minimal Trigger Span: Old")["spans"],[[0,3]])
        repeated=resolve(self.text,"Minimal Trigger Span: a")
        self.assertEqual(repeated["status"],"ambiguous_match")
        self.assertEqual(repeated["spans"],[])
        self.assertGreater(len(repeated["possible_locations"]),1)
        second=self.text.index("a note")
        occurrence=[m.start() for m in re.finditer("a",self.text)].index(second)+1
        selected=resolve(self.text,'Minimal Trigger Span: a\nTrigger Components: [{"text":"a","occurrence":%d}]' % occurrence)
        self.assertEqual(selected["spans"],[[second,second+1]])

    def test_word_internal_hits_do_not_compete_with_single_aligned_match(self):
        text="They read a chart."
        result=resolve(text,"Minimal Trigger Span: a")
        self.assertEqual(len(result["literal_locations"]),3)
        self.assertEqual(result["spans"],[[10,11]])

    def test_alternatives_and_unresolved_member(self):
        for raw in ('Minimal Trigger Span: Old\nMinimal Trigger Span: note',
                    'Minimal Trigger Span: Old\nTrigger Alternatives: ["Old","note"]'):
            self.assertEqual(resolve(self.text,raw)["spans"],[])
        raw = 'Minimal Trigger Span: Old\nTrigger Components: [{"text":"Old"},{"text":"a"}]'
        mapped = resolve(self.text,raw)
        self.assertEqual(mapped["spans"], [[0,3]])
        self.assertEqual(mapped["complete_spans"], [])
        self.assertEqual(mapped["mapping_status"], "partial_success")
        self.assertEqual(mapped["components"][1]["status"], "ambiguous_match")
