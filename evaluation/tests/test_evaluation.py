"""Hand-calculated fixtures. These are synthetic unit tests, not experiment data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.evaluate import main
from evaluation.experiments import compare_runs, compare_stages
from evaluation.human import DIMENSIONS, evaluate_ratings, evaluate_study
from evaluation.localization import evaluate_localization, matching
from evaluation.statistics import describe


def gold(sid="s", spans=((3, 8),), kind="semantic"):
    return {"sample_id": sid, "text": "aa bb cc dd ee", "gold_type": kind, "provenance": "derived",
            "gold_spans": [{"component_id": i, "char_start": a, "char_end": b}
                           for i, (a, b) in enumerate(spans, 1)]}


def pred(*spans, sid="s", kind="semantic"):
    return {"sample_id": sid, "predicted_spans": [
        {"char_start": a, "char_end": b, "predicted_type": kind} for a, b in spans
    ]}


class LocalizationTests(unittest.TestCase):
    def evaluate(self, *spans, reference=None, kind="semantic"):
        return evaluate_localization([reference or gold()], [pred(*spans, kind=kind)])

    def test_exact(self):
        r = self.evaluate((3, 8))["micro"]
        self.assertEqual((r["exact_match"], r["token"]["f1"], r["boundary"]["f1"], r["span_iou"]), (1, 1, 1, 1))

    def test_wide_hits_paper_coverage(self):
        result = self.evaluate((0, 8))
        r = result["micro"]
        self.assertEqual(r["hit"]["f1"], 1)  # Both gold tokens included despite one extra.
        self.assertAlmostEqual(r["span_iou"], 2 / 3)
        self.assertEqual(r["boundary"]["f1"], 1 / 2)
        self.assertEqual(result["samples"][0]["boundary_errors"][0]["reason"], "too_wide")

    def test_narrow_fails_threshold(self):
        r = self.evaluate((3, 5))["micro"]
        self.assertEqual(r["hit"]["tp"], 0)  # 1/2 < 0.6.
        self.assertAlmostEqual(r["token"]["f1"], 2 / 3)
        self.assertEqual(r["boundary"]["f1"], 1 / 2)

    def test_disjoint(self):
        r = self.evaluate((12, 14))["micro"]
        self.assertEqual((r["hit"]["fp"], r["hit"]["fn"], r["span_iou"]), (1, 1, 0))
        self.assertIsNone(r["type_accuracy"])

    def test_wrong_type_has_type_denominator(self):
        r = self.evaluate((3, 8), kind="lexical")["micro"]
        self.assertEqual((r["hit"]["tp"], r["type_accuracy"], r["exact_match"]), (0, 0, 0))
        self.assertEqual(r["support"]["type_pairs"], 1)

    def test_no_output_and_failure_keep_sample(self):
        for p, status in [([], "missing"), ([pred()], "no_output"),
                          ([{"sample_id": "s", "status": "failed"}], "failed"),
                          ([pred((3, 999))], "invalid"),
                          ([dict(pred((3, 8)), text="wrong")], "invalid")]:
            with self.subTest(status=status):
                r = evaluate_localization([gold()], p)
                self.assertEqual(r["micro"]["status"], {status: 1})
                self.assertEqual(r["micro"]["hit"]["fn"], 1)
                self.assertIsNone(r["micro"]["hit"]["precision"])
                self.assertEqual(r["micro"]["exact_match"], 0)

    def test_multispan_all_and_order(self):
        for spans in [((0, 2), (9, 11)), ((9, 11), (0, 2))]:
            r = self.evaluate(*spans, reference=gold(spans=((0, 2), (9, 11))))["micro"]
            self.assertEqual((r["hit"]["tp"], r["all_hit_rate"], r["structured_set_em"]), (2, 1, 1))
            self.assertEqual(r["structured_set_iou"], 1)
            self.assertIsNone(r["exact_match"])

    def test_multispan_partial(self):
        r = self.evaluate((0, 2), reference=gold(spans=((0, 2), (9, 11))))["micro"]
        self.assertEqual(r["structured_set_iou"], 1 / 2)
        self.assertAlmostEqual(r["structured_multi_span"]["f1"], 2 / 3)
        self.assertEqual(r["all_hit_rate"], 0)
        self.assertEqual(r["structured_set_em"], 0)

    def test_duplicates_cannot_reuse_gold(self):
        r = self.evaluate((3, 8), (3, 8))["micro"]
        self.assertEqual((r["hit"]["tp"], r["hit"]["fp"], r["boundary"]["fp"]), (1, 1, 2))

    def test_adjacent_no_character_overlap(self):
        ref = gold(spans=((0, 2),))
        r = self.evaluate((2, 5), reference=ref)["micro"]
        self.assertEqual((r["hit"]["tp"], r["boundary"]["tp"]), (0, 0))

    def test_cardinality_beats_greedy(self):
        expected = [(0, 1, 0.6), (1, 0, 0.7)]
        self.assertEqual(matching([[1, 0.6], [0.7, None]], 2), expected)

    def test_macro_micro_weighted(self):
        refs = [gold("a"), gold("b"), gold("c", kind="lexical")]
        r = evaluate_localization(refs, [pred((3, 8), sid="a"), pred((3, 8), sid="b")])
        self.assertEqual(r["micro"]["hit"]["recall"], 2 / 3)
        self.assertEqual(r["macro"]["hit.recall"], 1 / 2)
        self.assertEqual(r["weighted"]["hit.recall"], 2 / 3)

    def test_duplicate_or_unknown_id_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_localization([gold()], [pred(sid="other")])
        with self.assertRaises(ValueError):
            evaluate_localization([gold()], [pred(), pred()])

    def test_stages(self):
        r = compare_stages([gold()], {"A": [pred((3, 5))], "B": [pred((0, 8))], "C": [pred((3, 8))]})
        self.assertEqual(r["changes"]["A_to_B"][0]["hit_delta"], 1)
        self.assertAlmostEqual(r["changes"]["B_to_C"][0]["iou_delta"], 1 / 3)


class StatisticsTests(unittest.TestCase):
    def reviews(self, b):
        return [{"sample_id": str(i), "reviewer_id": reviewer,
                 "scores": dict.fromkeys(DIMENSIONS, score)}
                for reviewer, values in [("a", [1, 3]), ("b", b)] for i, score in enumerate(values)]

    def test_agreement(self):
        self.assertEqual(evaluate_ratings(self.reviews([1, 3]))["agreement"][0]["quadratic_weighted_kappa"], 1)

    def test_disagreement(self):
        self.assertEqual(evaluate_ratings(self.reviews([3, 1]))["agreement"][0]["quadratic_weighted_kappa"], -1)

    def test_run_comparison(self):
        rows = [dict(experiment_id=f"{name}{seed}", method_name=name, ablation_name=None, model_version="m",
                     dataset_version="d", split_version="s", protocol_id="p", seed=seed,
                     sample_ids=["a"], prediction_file="p.json", metrics={"f1": score})
                for name, values in [("full", [0.5, 0.5, 0.5]), ("other", [0.25, 0.375, 0.125])]
                for seed, score in enumerate(values)]
        result = compare_runs(rows, "full", "f1", "paired_t")["variants"]["other"]["comparison"]
        self.assertEqual(result["difference"]["mean"], -0.25)
        self.assertEqual(result["relative_percent"], -50)
        self.assertLess(result["p"], 0.1)
        rows[-1]["sample_ids"] = ["b"]
        with self.assertRaises(ValueError):
            compare_runs(rows, "full", "f1")

    def test_mean_sd_ci(self):
        r = describe([1, 2, 3])
        self.assertEqual((r["mean"], r["sd"]), (2, 1))
        self.assertAlmostEqual(r["ci"][1], 2 + 4.30265273 / 3 ** 0.5, places=7)

    def test_crossover_participant_unit(self):
        participants = [{"participant_id": f"p{i}", "background": {}} for i in (1, 2)]
        tasks = [{"participant_id": f"p{i}", "task_id": str(j), "condition": c,
                  "period": j, "identification_seconds": seconds}
                 for i, pair in [(1, (4, 2)), (2, (7, 4))]
                 for j, (c, seconds) in enumerate(zip(("control", "assisted"), pair), 1)]
        r = evaluate_study(participants, tasks, "crossover")["outcomes"]["identification_seconds"]["comparison"]
        self.assertEqual(r["difference"]["mean"], -2.5)

    def test_cli_json_report(self):
        with TemporaryDirectory() as folder:
            g, p, output = (Path(folder) / f"{name}.json" for name in ("g", "p", "report"))
            g.write_text(json.dumps([gold()]), encoding="utf-8")
            p.write_text(json.dumps([pred((3, 8))]), encoding="utf-8")
            self.assertEqual(main(["--output", str(output), "localization", str(g), str(p)]), 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["micro"]["exact_match"], 1)

