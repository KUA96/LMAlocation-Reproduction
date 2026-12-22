"""Compare frozen runs and candidate-verification stages."""

from collections import defaultdict

from .schemas import index
from .statistics import compare_units, describe, number


def compare_runs(records, baseline, metric, test="none", confidence=0.95):
    grouped = defaultdict(dict)
    protocol = None
    for record in index(records, "experiment_id").values():
        for key in ("method_name", "model_version", "dataset_version", "split_version",
                    "prediction_file", "protocol_id"):
            if not isinstance(record[key], str) or not record[key].strip():
                raise ValueError(f"Missing experiment metadata: {key}")
        cohort = record["sample_ids"]
        if not isinstance(cohort, list) or not cohort or not all(isinstance(x, str) and x for x in cohort):
            raise ValueError("A frozen sample_ids array is required")
        if len(cohort) != len(set(cohort)):
            raise ValueError("Duplicate cohort ID")
        current = (record["dataset_version"], record["split_version"], record["protocol_id"], frozenset(cohort))
        if protocol is not None and current != protocol:
            raise ValueError("Compared runs have different datasets, protocols or test members")
        protocol = current
        variant = record.get("ablation_name") or record["method_name"]
        seed = record["seed"]
        if type(seed) is not int or seed in grouped[variant]:
            raise ValueError(f"Invalid or duplicate seed in {variant}")
        value = record["metrics"]
        for part in metric.split("."):
            value = value[part]
        grouped[variant][seed] = number(value)
    origin = grouped[baseline]
    if not origin:
        raise ValueError("Baseline not found")
    output = {}
    for variant, run in grouped.items():
        output[variant] = {"runs": run, "summary": describe(run.values(), confidence)}
        if variant == baseline:
            continue
        if run.keys() != origin.keys():
            raise ValueError(f"Unequal seed sets for {variant} and {baseline}")
        seeds = sorted(run)
        a, b = [origin[i] for i in seeds], [run[i] for i in seeds]
        comparison = compare_units(a, b, "paired", test, confidence)
        base_mean = comparison["left"]["mean"]
        comparison["relative_percent"] = 100 * comparison["difference"]["mean"] / base_mean if base_mean else None
        output[variant]["comparison"] = comparison
    return {"baseline": baseline, "metric": metric, "variants": output}


def compare_stages(gold, stages, eta=0.6, delta=0.5):
    from .localization import evaluate_localization
    if set(stages) != {"A", "B", "C"}:
        raise ValueError("Expected stages A, B and C")
    evaluated = {key: evaluate_localization(gold, rows, eta, delta) for key, rows in stages.items()}
    changes = {}
    for left, right in (("A", "B"), ("B", "C"), ("A", "C")):
        changes[left + "_to_" + right] = [
            {"sample_id": l["sample_id"], "boundary_or_type_changed": sorted(map(tuple, (s.values() for s in l["predicted"])))
             != sorted(map(tuple, (s.values() for s in r["predicted"]))),
             "before": l["predicted"], "after": r["predicted"],
             "hit_delta": r["counts"]["hit"] - l["counts"]["hit"],
             "iou_delta": r["counts"]["iou"] - l["counts"]["iou"]}
            for l, r in zip(evaluated[left]["samples"], evaluated[right]["samples"])
        ]
    output = {"stages": evaluated, "changes": changes}
    return output

