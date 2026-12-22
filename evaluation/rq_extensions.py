"""Additive RQ analyses. The Evaluation 2.0.0 localization protocol is unchanged."""
from collections import Counter
from itertools import combinations, product

from .experiments import compare_runs
from .human import evaluate_study, weighted_kappa
from .localization import evaluate_localization
from .metrics.localization import ratio, scores
from .schemas import index, prediction
from .statistics import number

EXTENSION_VERSION = "rq-extensions-1.0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate_end_to_end(reference, predictions, eta=0.6, delta=0.5):
    """Evaluate an unconditional detector and its gated localization on a mixed cohort."""
    refs, preds = index(reference, "sample_id"), index(predictions, "sample_id")
    require(preds.keys() <= refs.keys(), "Unknown prediction sample")
    positives, gated, details = [], [], []
    confusion = Counter()
    for sid, row in refs.items():
        label, text = row["is_ambiguous"], row["text"]
        require(type(label) is bool and isinstance(text, str) and text.strip(), "Invalid detection reference")
        record = preds.get(sid)
        status = None
        detected = None
        if record is not None and record.get("status", "ok") == "ok":
            detected = record.get("detected")
            if type(detected) is not bool:
                status = "invalid_detection"
                detected = None
            else:
                spans, status, _ = prediction(record, text)
                if not detected and spans:
                    status, detected = "invalid_detection", None
        else:
            status = "missing" if record is None else "failed"
        if label:
            positives.append(row)
            if detected is True:
                gated.append(record)
        else:
            require(row.get("gold_spans", []) == [] and row.get("gold_type") is None,
                    "A negative reference cannot have triggers or a type")
        bucket = ("abstained_positive" if label else "abstained_negative") if detected is None else (
            "tp" if label and detected else "fn" if label else "fp" if detected else "tn")
        confusion[bucket] += 1
        details.append({"sample_id": sid, "gold_detected": label, "predicted_detected": detected,
                        "status": status, "bucket": bucket,
                        "negative_predicted_spans": len(spans) if not label and detected else 0})
    require(positives and len(positives) < len(refs), "Both ambiguity positives and negatives are required")
    loc = evaluate_localization(positives, gated, eta, delta)
    counts = loc["micro"]["hit"]
    extra = sum(x["negative_predicted_spans"] for x in details)
    tp, fp, fn = confusion["tp"], confusion["fp"], confusion["fn"]
    return {"detection": {"confusion": dict(confusion),
                          "positive_scores": scores(tp, tp + fp, tp + fn + confusion["abstained_positive"]),
                          "accuracy": ratio(tp + confusion["tn"], len(refs)),
                          "decision_coverage": ratio(sum(x["predicted_detected"] is not None for x in details), len(refs))},
            "positive_gated_localization": loc, "negative_emitted_spans": extra,
            "joint_hit": scores(counts["tp"], counts["tp"] + counts["fp"] + extra,
                                counts["tp"] + counts["fn"]), "samples": details}


def evaluate_minimality(protocol, records):
    """Summarize externally adjudicated sufficiency and irreducibility."""
    require(all(isinstance(protocol.get(k), str) and protocol[k].strip()
                for k in ("protocol_id", "definition_source", "approval_id")), "An approved definition is required")
    rows = index(records, "sample_id")
    stats = {}
    for sid, row in rows.items():
        require(row["protocol_id"] == protocol["protocol_id"] and isinstance(row["evidence"], str)
                and row["evidence"].strip() and isinstance(row["assessor_id"], str)
                and row["assessor_id"].strip(), f"{sid}: adjudication provenance required")
    for field in ("sufficiency", "irreducibility"):
        counts = Counter(r[field] for r in rows.values())
        require(counts.keys() <= {"pass", "fail", "uncertain", "out_of_scope"}, f"Invalid {field} verdict")
        stats[field] = {"counts": dict(counts), "n": len(rows),
                        "decided": counts["pass"] + counts["fail"],
                        "pass_among_decided": ratio(counts["pass"], counts["pass"] + counts["fail"])}
    return {"protocol": protocol, "metrics": stats, "samples": records}




def span_keys(spans):
    require(isinstance(spans, list), "Expected a span array")
    return sorted((s["char_start"], s["char_end"], s["predicted_type"]) for s in spans)


def evaluate_feedback(gold, base, feedback, traces, minimality=None):
    refs, before, after = (index(rows, "sample_id") for rows in (gold, base, feedback))
    track = index(traces, "sample_id")
    require(track.keys() == refs.keys() == before.keys() == after.keys(), "Feedback cohort must be fully traced")
    left, right = evaluate_localization(gold, base), evaluate_localization(gold, feedback)
    changes = []
    for sid, row in track.items():
        require(before[sid].get("status", "ok") == after[sid].get("status", "ok") == "ok",
                "Trace requires successful stage records")
        require(span_keys(row["initial_spans"]) == span_keys(before[sid]["predicted_spans"])
                and span_keys(row["final_spans"]) == span_keys(after[sid]["predicted_spans"]),
                f"{sid}: trace does not match stage outputs")
        explanations = index(row["candidate_explanations"], "explanation_id")
        for explanation in explanations.values():
            require(isinstance(explanation["text"], str) and bool(explanation["text"].strip()), "Missing explanation")
        events = index(row["validation_events"], "event_id")
        for event in events.values():
            require(event["explanation_id"] in explanations and event["verdict"] in ("accepted", "rejected", "uncertain")
                    and isinstance(event["reason"], str) and bool(event["reason"].strip()), "Invalid validation event")
        used = row["applied_event_ids"]
        require(isinstance(used, list) and len(set(used)) == len(used)
                and all(k in events and events[k]["verdict"] == "accepted" for k in used), "Invalid applied event IDs")
        changed = span_keys(row["initial_spans"]) != span_keys(row["final_spans"])
        require(not changed or bool(used), f"{sid}: boundary change has no applied explanation")
        changes.append({"sample_id": sid, "changed": changed, "applied_event_ids": used})
    require(all(r["status"] in ("ok", "no_output") for report in (left, right) for r in report["samples"]),
            "Invalid stage prediction")
    deltas = {}
    for group in ("micro", "single", "multi_extension"):
        a, b = left[group], right[group]
        keys = ("exact_match", "span_iou", "all_hit_rate", "structured_set_em")
        vals = {k: (a[k], b[k]) for k in keys}
        vals.update({k + "_f1": (a[k]["f1"], b[k]["f1"]) for k in ("hit", "boundary")})
        deltas[group] = {k: y-x if x is not None and y is not None else None for k, (x, y) in vals.items()}
    result = {"base": left, "feedback": right, "feedback_minus_base": deltas,
              "changes": changes, "traces": traces}
    if minimality is not None:
        protocol = minimality["protocol"]
        a, b = minimality["base"], minimality["feedback"]
        require(index(a, "sample_id").keys() == index(b, "sample_id").keys() == refs.keys(),
                "Minimality review cohort must match both stages")
        reviewed = {"base": evaluate_minimality(protocol, a), "feedback": evaluate_minimality(protocol, b)}
        paired = {}
        for field in ("sufficiency", "irreducibility"):
            before_verdicts = {r["sample_id"]: r[field] for r in a}
            after_verdicts = {r["sample_id"]: r[field] for r in b}
            ids = [sid for sid in refs if before_verdicts[sid] in ("pass", "fail")
                   and after_verdicts[sid] in ("pass", "fail")]
            paired[field] = {"paired_ids": ids, "paired_decided": len(ids),
                             "feedback_minus_base": ratio(sum((after_verdicts[sid] == "pass") -
                                                               (before_verdicts[sid] == "pass")
                                                               for sid in ids), len(ids))}
        result["minimality"] = {**reviewed, "paired": paired}
    return result


def sensitivity(gold, predictions, etas, deltas):
    require(etas and deltas, "Nonempty eta and delta grids required")
    require(len(set(etas)) == len(etas) and len(set(deltas)) == len(deltas), "Duplicate grid coordinates")
    return [{"eta": a, "delta": b, "evaluation": evaluate_localization(gold, predictions, a, b)}
            for a,b in product(etas, deltas)]


def compare_design(records, baseline, metric, axis, test="none", confidence=0.95):
    require(axis in ("ablation", "pipeline", "train_size", "theta"), "Unknown comparison axis")
    if axis == "train_size":
        for r in records:
            ids, n = r["train_sample_ids"], r["train_size"]
            require(isinstance(ids, list) and type(n) is int and n > 0 and len(ids) == len(set(ids)) == n
                    and not set(ids) & set(r["sample_ids"]), "Invalid training cohort")
    if axis == "theta":
        require(len({r["theta_definition"] for r in records}) == 1
                and all(r["theta_definition"].strip() for r in records), "Freeze the meaning of theta")
        for r in records:
            number(r["theta"])
    if axis in ("train_size", "theta"):
        values = {}
        field = "train_size" if axis == "train_size" else "theta"
        for r in records:
            label = r.get("ablation_name") or r["method_name"]
            require(values.setdefault(label, r[field]) == r[field], "Axis value varies within a variant")
    result = compare_runs(records, baseline, metric, test, confidence)
    if axis == "ablation":
        for group in result["variants"].values():
            if "comparison" in group:
                comparison = group["comparison"]
                delta = comparison["difference"]
                group["full_minus_ablation"] = {
                    "mean": -delta["mean"],
                    "ci": [-delta["ci"][1], -delta["ci"][0]] if delta["ci"] else None,
                    "relative_percent": -comparison["relative_percent"] if comparison["relative_percent"] is not None else None,
                }
    return {"axis": axis, "comparison": result, "raw_runs": records}


def user_study(participants, tasks, design, tests=None, confidence=0.95):
    result = evaluate_study(participants, tasks, design, tests, confidence,
                            extra_outcomes=("understanding_seconds", "revision_seconds"))
    result["pooled_revision_accuracy_descriptive"] = {}
    for condition in ("control", "assisted"):
        values = [r["revision_correct"] for r in tasks
                  if r["condition"] == condition and r.get("revision_correct") is not None]
        result["pooled_revision_accuracy_descriptive"][condition] = {
            "correct": sum(values), "observed_tasks": len(values), "accuracy": ratio(sum(values), len(values))}
    return result

