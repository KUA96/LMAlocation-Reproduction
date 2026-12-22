"""Hand-checked RQ extension tests plus replay of read-only project artifacts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.rq_evaluate import main
from evaluation.rq_extensions import (compare_design, evaluate_end_to_end, evaluate_feedback,
                                      evaluate_minimality, sensitivity, user_study)


INNER = Path(__file__).resolve().parents[2]
DATA = INNER / "experiments/datasets/v1"
RULE = INNER / "experiments/non_neural_baselines"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sample():
    reference = {"sample_id": "s", "text": "one dog", "gold_type": "semantic", "is_ambiguous": True,
                 "gold_spans": [{"component_id": 1, "char_start": 0, "char_end": 3}]}
    span = {"char_start": 0, "char_end": 3, "predicted_type": "semantic"}
    return reference, span


class ExtensionTests(unittest.TestCase):
    def test_negative_fp_and_missed_positive(self):
        ref, span = sample()
        negative = {"sample_id": "n", "text": "one dog", "is_ambiguous": False}
        r = evaluate_end_to_end([ref, negative],
                                [{"sample_id": "n", "detected": True, "predicted_spans": [span]}])
        self.assertEqual(r["detection"]["confusion"], {"abstained_positive": 1, "fp": 1})
        self.assertEqual((r["joint_hit"]["tp"], r["joint_hit"]["fn"], r["joint_hit"]["fp"]), (0, 1, 1))
        self.assertEqual(r["detection"]["accuracy"], 0)
        self.assertEqual(r["detection"]["decision_coverage"], 0.5)

    def test_valid_detection_survives_bad_localization(self):
        ref, span = sample()
        negative = {"sample_id": "n", "text": "one dog", "is_ambiguous": False}
        rows = [{"sample_id": "s", "detected": True, "predicted_spans": [dict(span, char_end=999)]},
                {"sample_id": "n", "detected": False, "predicted_spans": []}]
        r = evaluate_end_to_end([ref, negative], rows)
        self.assertEqual(r["detection"]["accuracy"], 1)
        self.assertEqual(r["joint_hit"]["fn"], 1)
        self.assertEqual(r["positive_gated_localization"]["micro"]["status"], {"invalid": 1})

    def test_requires_negatives_and_rejects_contradictory_prediction(self):
        ref, span = sample()
        with self.assertRaises(ValueError):
            evaluate_end_to_end([ref], [])
        r = evaluate_end_to_end([ref, {"sample_id": "n", "text": "one dog", "is_ambiguous": False}],
                                [{"sample_id": "s", "detected": False, "predicted_spans": [span]}])
        self.assertEqual(r["detection"]["confusion"], {"abstained_positive": 1, "abstained_negative": 1})

    def test_minimality_keeps_undecided_out_of_rate(self):
        protocol = {"protocol_id": "sample", "definition_source": "guide", "approval_id": "review-1"}
        rows = [dict(sample_id=str(i), protocol_id="sample", assessor_id="r", evidence="review record",
                     sufficiency=status, irreducibility="out_of_scope") for i, status in enumerate(
                        ["pass", "fail", "uncertain"])]
        r = evaluate_minimality(protocol, rows)
        self.assertEqual(r["metrics"]["sufficiency"]["pass_among_decided"], .5)
        self.assertEqual(r["metrics"]["sufficiency"]["decided"], 2)
        self.assertIsNone(r["metrics"]["irreducibility"]["pass_among_decided"])
        with self.assertRaises(ValueError):
            evaluate_minimality({}, rows)


    def test_feedback_requires_evidence_of_applied_change(self):
        ref, span = sample()
        a, b = [{"sample_id": "s", "predicted_spans": []}], [{"sample_id": "s", "predicted_spans": [span]}]
        trace = {"sample_id": "s", "initial_spans": [], "final_spans": [span],
                 "candidate_explanations": [{"explanation_id": "e", "text": "explanation"}],
                 "validation_events": [{"event_id": "v", "explanation_id": "e", "reason": "verified", "verdict": "accepted"}],
                 "applied_event_ids": ["v"]}
        result = evaluate_feedback([ref], a, b, [trace])
        self.assertEqual(result["feedback_minus_base"]["single"]["exact_match"], 1)
        self.assertEqual(result["changes"][0]["applied_event_ids"], ["v"])
        with self.assertRaises(ValueError):
            evaluate_feedback([ref], a, b, [dict(trace, applied_event_ids=[])])
        protocol = {"protocol_id": "p", "definition_source": "review guide", "approval_id": "a"}
        review = {"sample_id": "s", "protocol_id": "p", "assessor_id": "r", "evidence": "record",
                  "sufficiency": "fail", "irreducibility": "uncertain"}
        r = evaluate_feedback([ref], a, b, [trace], {"protocol": protocol, "base": [review],
                               "feedback": [dict(review, sufficiency="pass", irreducibility="pass")]})
        self.assertEqual(r["minimality"]["paired"]["sufficiency"]["feedback_minus_base"], 1)
        self.assertIsNone(r["minimality"]["paired"]["irreducibility"]["feedback_minus_base"])

    def test_eta_and_delta_change_different_counts(self):
        ref, span = sample()
        ref["gold_spans"][0]["char_end"] = 7
        out = sensitivity([ref], [{"sample_id": "s", "predicted_spans": [span]}], [.5,.6], [.5,.6])
        self.assertEqual([o["evaluation"]["micro"]["hit"]["tp"] for o in out], [1,1,0,0])
        self.assertEqual([o["evaluation"]["micro"]["near_boundary_count"] for o in out], [1,0,1,0])

    def test_run_direction_and_raw_results(self):
        template = {"model_version":"m", "dataset_version":"d", "split_version":"s",
                    "prediction_file":"p.json", "protocol_id":"2.0.0", "sample_ids":["t"], "seed":42}
        records = [dict(template, experiment_id=k, method_name=k, metrics={"hit":v})
                   for k,v in (("full",.75),("ablated",.5))]
        out = compare_design(records,"full","hit","ablation")
        group = out["comparison"]["variants"]["ablated"]
        self.assertEqual(group["full_minus_ablation"]["mean"], .25)
        self.assertEqual(group["comparison"]["difference"]["mean"], -.25)
        self.assertEqual(out["raw_runs"], records)
        for field, axis in (("train_size","train_size"), ("theta","theta")):
            tagged = [dict(r, train_size=1+i, train_sample_ids=["other"]*(1+i),
                           theta=.1+i, theta_definition="threshold") for i,r in enumerate(records)]
            tagged[1]["train_sample_ids"][1] = "another"
            self.assertEqual(compare_design(tagged,"full","hit",axis)["axis"],axis)

    def test_participant_weighted_and_task_pooled_separate(self):
        participants = [{"participant_id":k,"background":{}} for k in ("x","y","z")]
        tasks = [{"participant_id":k,"task_id":str(i),"condition":condition,
                  "revision_correct":correct,"understanding_seconds":t,"revision_seconds":2*t}
                 for k, conditions, condition, t in (
                      ("x",[True,True,True],"control",2), ("y",[False],"control",6), ("z",[True],"assisted",1))
                 for i,correct in enumerate(conditions)]
        r = user_study(participants,tasks,"independent")
        self.assertEqual(r["outcomes"]["revision_correct"]["comparison"]["left"]["mean"], .5)
        self.assertEqual(r["pooled_revision_accuracy_descriptive"]["control"]["accuracy"], .75)
        self.assertEqual(r["outcomes"]["understanding_seconds"]["comparison"]["left"]["mean"], 4)
        self.assertEqual(r["outcomes"]["revision_seconds"]["comparison"]["left"]["mean"], 8)

    def test_real_v1_154_replay_and_real_negative_schema(self):
        gold = read(DATA/"evaluation_only/test_gold.json")
        saved = read(RULE/"rule_only/test_predictions.json")
        previous = read(RULE/"results/rule_only_evaluation.json")
        result = sensitivity(gold, saved, [.6], [.5])[0]["evaluation"]
        # Fixed grid at the existing protocol must reproduce data-dependent aggregates.
        for part in ("micro", "single", "multi_extension", "by_type"):
            self.assertEqual(result[part],previous[part])
        negroot = INNER.parent / "\u5b9e\u9a8c\u6570\u636e\u96c6" / "\u68c0\u6d4b\u6570\u636e\u96c6"
        lines = (negroot/"data_test_0.csv").read_text(encoding="utf-8").splitlines()
        labels = (negroot/"ground_truth_0.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines),320)
        self.assertTrue(all(label.strip()=="None" for label in labels))
        refs = [dict(r,is_ambiguous=True) for r in gold] + [
            {"sample_id":f"fixture-negative-{i}","text":t,"is_ambiguous":False}
            for i,t in enumerate(lines,1)]
        # Known-category predictions are read-only smoke fixtures, never counted as formal E2E evidence.
        preds = [dict(r,detected=bool(r["predicted_spans"])) for r in saved]
        r = evaluate_end_to_end(refs,preds)
        self.assertEqual(len(r["samples"]),474)
        self.assertEqual(r["detection"]["confusion"]["abstained_negative"],320)
        self.assertEqual(r["positive_gated_localization"]["micro"]["hit"],previous["micro"]["hit"])

    def test_cli_returns_versioned_output(self):
        with TemporaryDirectory() as folder:
            a,b=(Path(folder)/f"{k}.json" for k in ("a","b"))
            a.write_text(json.dumps({"protocol":{"protocol_id":"x","definition_source":"r","approval_id":"a"},
                                     "records":[]}),encoding="utf-8")
            self.assertEqual(main(["minimality",str(a),str(b)]),0)
            self.assertEqual(read(b)["extension_version"],"rq-extensions-1.0")

