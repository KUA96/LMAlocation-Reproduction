"""Hand-calculated protocol v2 regression examples."""

import unittest
import unicodedata

from evaluation.human import evaluate_ratings, evaluate_study
from evaluation.localization import TOKEN, evaluate_localization, matching, token_positions
from evaluation.schemas import Span
from test_evaluation import gold, pred


class ProtocolV2Tests(unittest.TestCase):
    def test_extra_prediction_separates_em_units(self):
        result = evaluate_localization([gold()], [pred((3, 8), (9, 11))])["micro"]
        self.assertEqual(result["exact_match"], 1)
        self.assertEqual(result["exact_span"]["precision"], 1 / 2)
        self.assertEqual(result["exact_span"]["recall"], 1)
        self.assertEqual(result["sample_level_em"], 0)
        self.assertIsNone(result["structured_set_em"])

    def test_total_iou_differs_from_cardinality(self):
        matrix = [[0.9, 0.1], [0.1, None]]
        self.assertEqual(sum(v for _, _, v in matching(matrix, 2)), 0.2)
        self.assertEqual(matching(matrix, 2, maximize_cardinality=False), [(0, 0, 0.9)])

    def test_iou_main_uses_all_references_and_ignores_extra_predictions(self):
        ref = dict(gold(spans=((2, 21), (0, 1))), text="a b c d e f g h i j k l")
        result = evaluate_localization([ref], [pred((0, 19), (20, 23))])
        # IoU matrix: [9/11, 1/10], [1/11, 0]; best total is 9/11, one pair.
        micro = result["micro"]
        self.assertAlmostEqual(micro["span_iou"], 9 / 22)
        self.assertAlmostEqual(micro["matched_span_iou"], 9 / 11)
        self.assertEqual(micro["support"]["iou_pairs"], 1)
        self.assertEqual(micro["metric_counts"]["span_iou"]["denominator"], 2)
        self.assertEqual(micro["metric_counts"]["matched_span_iou"]["denominator"], 1)

    def test_boundary_type_constraint(self):
        result = evaluate_localization([gold()], [pred((3, 8), kind="syntax")])["micro"]
        self.assertEqual(result["boundary"]["f1"], 1)
        self.assertEqual(result["typed_boundary"]["f1"], 0)
        self.assertEqual(result["metric_counts"]["typed_boundary.f1"]["denominator"], 4)

    def test_boundary_can_match_outer_ends_without_matching_spans(self):
        ref = gold(spans=((0, 2), (9, 11)))
        result = evaluate_localization([ref], [pred((0, 11))])["micro"]
        self.assertEqual(result["boundary"]["precision"], 1)
        self.assertEqual(result["boundary"]["recall"], 1 / 2)
        self.assertEqual(result["boundary"]["f1"], 2 / 3)
        self.assertEqual(result["structured_set_em"], 0)

    def test_duplicate_partial_multi_hit(self):
        ref = gold(spans=((0, 2), (9, 11)))
        result = evaluate_localization([ref], [pred((0, 2), (0, 2))])
        micro = result["micro"]
        self.assertEqual(micro["structured_set_iou"], 1 / 2)
        self.assertEqual(micro["structured_set_em"], 0)
        self.assertEqual(micro["structured_multi_span"]["f1"], 1 / 2)
        self.assertEqual(micro["all_hit_rate"], 0)
        self.assertEqual(result["samples"][0]["structured_missed_gold"], [1])
        self.assertEqual(len(result["samples"][0]["structured_extra_predictions"]), 1)

    def test_complete_multi_with_extra_duplicate(self):
        ref = gold(spans=((0, 2), (9, 11)))
        result = evaluate_localization([ref], [pred((0, 2), (0, 2), (9, 11))])["micro"]
        self.assertEqual(result["all_hit_rate"], 1)
        self.assertEqual(result["structured_set_iou"], 1)
        self.assertEqual(result["structured_set_em"], 0)
        self.assertEqual(result["exact_span"]["precision"], 2 / 3)

    def test_wide_prediction_distinguishes_structured_misses(self):
        ref = gold(spans=((0, 2), (9, 11)))
        result = evaluate_localization([ref], [pred((0, 11))])["samples"][0]
        self.assertEqual(len(result["missed_gold"]), 1)
        self.assertEqual(result["structured_missed_gold"], [0, 1])

    def test_metric_specific_reference_support_and_missing_class(self):
        refs = [gold("a"), gold("b", ((0, 2), (9, 11)), "lexical")]
        result = evaluate_localization(refs, [pred((3, 8), sid="a")])
        self.assertEqual(result["macro"]["hit.f1"], 1 / 2)
        self.assertEqual(result["weighted"]["hit.f1"], 1 / 3)
        self.assertEqual(result["weighted"]["exact_match"], 1)
        self.assertEqual(result["cohort_aggregation"]["multi_extension"]["macro"]["hit.f1"], 0)
        support = result["aggregation_support"]["macro"]["hit.precision"]
        self.assertEqual(support["effective_category_count"], 1)
        self.assertEqual(support["applicable_category_count"], 2)
        self.assertEqual(support["score_denominator"], 1)
        self.assertEqual(support["category_coverage"], 1 / 2)
        self.assertEqual(result["micro"]["type_match_coverage"], 1 / 3)

    def test_tokenizer_special_characters_repetition_and_metadata(self):
        text = "e\u0301 e\u0301\tcan\u2019t re-use"
        self.assertEqual([m.group() for m in TOKEN.finditer(text)],
                         ["e", "\u0301", "e", "\u0301", "can\u2019t", "re", "-", "use"])
        self.assertEqual(token_positions(text, [Span(0, 2, "semantic"), Span(3, 5, "semantic")]),
                         [{0, 1}, {2, 3}])
        protocol = evaluate_localization([gold()], [])["protocol"]
        self.assertEqual(protocol["version"], "2.0.0")
        self.assertEqual(protocol["tokenizer_regex"], TOKEN.pattern)
        self.assertEqual(protocol["unicode_version"], unicodedata.unidata_version)

    def test_same_token_different_raw_boundaries(self):
        ref = dict(gold(spans=((0, 1),)), text="abc")
        result = evaluate_localization([ref], [pred((1, 2))])["micro"]
        self.assertEqual(result["span_iou"], 1)
        self.assertEqual(result["exact_match"], 0)
        self.assertEqual(result["boundary"]["f1"], 0)

    def test_invalid_record_keeps_reference_and_empty_subgroup_is_null(self):
        result = evaluate_localization([gold()], [pred((3, 8), (3, 999))])
        micro = result["micro"]
        self.assertEqual(micro["status"], {"invalid": 1})
        self.assertIsNone(micro["hit"]["precision"])
        self.assertEqual(micro["hit"]["recall"], 0)
        self.assertEqual(micro["sample_level_em"], 0)
        self.assertIsNone(micro["type_accuracy"])
        self.assertEqual(micro["type_match_coverage"], 0)
        self.assertIsNone(result["multi_extension"]["hit"]["f1"])

    def test_human_missing_dimension_not_a_low_score(self):
        result = evaluate_ratings([
            {"sample_id": "s", "reviewer_id": "a", "scores": {"naturalness": 5}},
            {"sample_id": "s", "reviewer_id": "b", "scores": {"naturalness": None}},
        ])
        self.assertEqual(result["dimensions"]["naturalness"]["mean"], 5)
        self.assertEqual(result["dimensions"]["naturalness"]["missing_scores"], 1)
        self.assertIsNone(result["dimensions"]["actionability"]["mean"])
        pair = next(r for r in result["agreement"] if r["dimension"] == "naturalness")
        self.assertEqual((pair["n"], pair["missing_pairs"]), (0, 1))
        self.assertIsNone(pair["quadratic_weighted_kappa"])


    def test_study_missing_condition_outcome_is_unpaired_not_wrong(self):
        participants = [{"participant_id": "p", "background": {}}]
        tasks = [{"participant_id": "p", "task_id": "t", "condition": "control", "period": 1,
                  "revision_correct": True},
                 {"participant_id": "p", "task_id": "t", "condition": "assisted", "period": 2}]
        result = evaluate_study(participants, tasks, "crossover")["outcomes"]["revision_correct"]
        self.assertEqual(result["values_by_participant"], {"control": {"p": 1}, "assisted": {}})
        self.assertEqual(result["missing_task_outcome_count"], 1)
        self.assertEqual(result["unpaired_with_observations"], ["p"])
        self.assertIsNone(result["comparison"]["difference"]["mean"])

