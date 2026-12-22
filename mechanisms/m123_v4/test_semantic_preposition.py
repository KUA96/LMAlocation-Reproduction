
"""Offline regressions against archived Agent coordinates (no model calls)."""
import csv
import json
from pathlib import Path
import unittest

from mechanisms.mechanism_1.independent_evidence import parser

from .contracts import Structure, adapt
from .engine import verify
from .mock import replay
from .rules import Registry, plan
from .semantic_preposition import OrdinaryPrepositionSubset, register_semantic_preposition_subset
from .test_framework import response

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "experiments/pipeline_train540_coordinate_repair_20261216"
DEV = ROOT / "experiments/m123_v3_3_dev77_full_20261218/resumed_20261218/binding_continuation"
DEV_AGENT = ROOT / "experiments/pipeline_dev77_20261216"
EXPECTED = {
    "semantic_066": [["four"]],
    "semantic_117": [["some"]],
    "semantic_119": [["most"]],
    "semantic_143": [["several"]],
    "semantic_058": [["every"]],
    "semantic_255": [],
    "semantic_114": [],
    "semantic_186": [],
    "semantic_047": [],
    "semantic_055": [],
    "semantic_069": [],
    "semantic_121": [],
}
PROTECTED = {"semantic_055", "semantic_069", "semantic_114", "semantic_121"}


def load(path):
    return json.loads(path.read_bytes())


def train_cases():
    archive = TRAIN / "inspector_offline_inputs/semantic.jsonl"
    rows = {r["sample_id"]: r for r in map(json.loads, archive.read_text(encoding="utf-8-sig").splitlines())
            if r["sample_id"] in EXPECTED}
    nlp = parser()
    for sid, wanted in EXPECTED.items():
        r = rows[sid]
        text = r["requirement"]
        tokens = tuple(dict(index=t.i, text=t.text, start=t.idx, end=t.idx + len(t.text),
                            dependency=t.dep_, head=t.head.i, pos=t.pos_)
                       for t in nlp(text) if not t.is_space)
        yield sid, Structure(text, "semantic", tuple(map(tuple, r["spans"])), tokens), wanted


def dev_case():
    data = load(DEV / "results/semantic_056.json")["agent_input"]
    archive = load(DEV_AGENT / "parsed_outputs/semantic_056.json")
    job = adapt(archive, data["coordinate_mapping_record"])
    source = Structure(job["requirement"], "semantic", tuple(map(tuple, data["mapped_spans"])),
                       tuple(data["structural_relations"]))
    return job, source


class SemanticPrepositionTests(unittest.TestCase):
    def test_train_archived_agent_coordinates(self):
        with (TRAIN / "sample_coordinate_comparison.csv").open(encoding="utf-8-sig") as stream:
            evaluation = {r["sample_id"]: json.loads(r["after_evaluation"]) for r in csv.DictReader(stream)
                          if r["sample_id"] in PROTECTED}
        rules = OrdinaryPrepositionSubset()
        for sid, source, expected in train_cases():
            with self.subTest(sample=sid):
                candidates, _ = plan(source, rules, 48)
                self.assertEqual(candidates[0]["source_spans"], list(map(list, source.roots)))
                self.assertEqual([c["quotes"] for c in candidates[1:]
                                  if any(b.startswith("Exact standalone ADP/prep") for b in c["basis"])],
                                 expected)
                if sid in PROTECTED:
                    self.assertEqual(evaluation[sid]["sample_exact"], 1)
                if sid in {"semantic_255", "semantic_186", "semantic_069"}:
                    self.assertTrue(rules.units(source)[1])

    def test_dev_ordinary_preposition_with_archived_relations(self):
        _, source = dev_case()
        candidates, _ = plan(source, OrdinaryPrepositionSubset(), 48)
        self.assertEqual([r["quotes"] for r in candidates], [["most", "in"], ["most"], ["in"]])
        self.assertTrue(any(b.startswith("Exact standalone ADP/prep") for b in candidates[1]["basis"]))

    def test_missing_syntax_does_not_trigger_removal(self):
        _, original = dev_case()
        source = Structure(original.requirement, "semantic", original.roots, ())
        candidates, scope = plan(source, OrdinaryPrepositionSubset(), 48)
        self.assertEqual([row["kind"] for row in candidates], ["root", "subset", "subset"])
        self.assertFalse(any(b.startswith("Exact standalone ADP/prep")
                             for row in candidates for b in row["basis"]))
        self.assertFalse(scope["subset"])

    def test_explanations_independent_and_joint_review_controls_publication(self):
        job, source = dev_case()
        registry = Registry()
        register_semantic_preposition_subset(registry)
        plans = []
        for status in ("Unknown", "Contradicted", "Supported"):
            if status == "Contradicted":
                job["initial_interpretations"][0]["text"] += " [mock perturbation]"
            def exchange(request):
                plans.append(request["candidates"])
                return replay(request, json.dumps(response(
                    request, {"S0": "Supported", "S1": status, "S2": "Contradicted"})))
            result = verify(job, registry, exchange, inspector=lambda _: {"structural_relations": source.structural_relations})
            self.assertEqual(result["execution_status"], "success", result["fallback_reason"])
            expected = [list(source.roots[0])] if status == "Supported" else list(map(list, source.roots))
            self.assertEqual(result["final_spans"], expected)
            self.assertEqual(result["reason_analysis"], job["reason_analysis"])
        self.assertEqual(plans[0], plans[1])
        self.assertEqual(plans[1], plans[2])

