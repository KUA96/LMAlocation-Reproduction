"""Position-based localization evaluation across independent prediction files."""

import platform
import unicodedata
from collections import Counter
from dataclasses import asdict

from .metrics.localization import TOKEN, TOKENIZER_VERSION, matching, ratio, scores, token_positions
from .schemas import TYPES, index, prediction, references

PROTOCOL_VERSION = "2.0.0"

def endpoints(spans, *, typed=False):
    return Counter((role, offset, span.kind if typed else None)
                   for span in spans
                   for role, offset in (("start", span.start), ("end", span.end)))


def boundary_error(pred, gold):
    if (pred.start, pred.end) == (gold.start, gold.end):
        return "exact_boundary" if pred.kind == gold.kind else "wrong_type"
    if pred.start <= gold.start and pred.end >= gold.end:
        return "too_wide"
    if gold.start <= pred.start and gold.end >= pred.end:
        return "too_narrow"
    return "shifted"


def sample_metrics(sample_id, text, kind, provenance, gold, pred, status, error, eta, delta):
    g_tokens, p_tokens = token_positions(text, gold), token_positions(text, pred)
    coverage = [[len(p & g) / len(g) for g in g_tokens] for p in p_tokens]
    iou = [[len(p & g) / len(p | g) for g in g_tokens] for p in p_tokens]
    hit = matching([[v if v >= eta and pred[i].kind == gold[j].kind else None
                     for j, v in enumerate(row)] for i, row in enumerate(coverage)], len(gold))
    boundary = matching([[v if v > 0 else None for v in row] for row in iou], len(gold),
                        maximize_cardinality=False)
    # EM compares characters even when projection maps distinct boundaries to one token.
    exact = matching([[1 if p == g else None for g in gold] for p in pred], len(gold))
    typed = matching([[v if v >= delta or (pred[i].start, pred[i].end) ==
                       (gold[j].start, gold[j].end) else None for j, v in enumerate(row)]
                     for i, row in enumerate(iou)], len(gold))
    multi = matching([[v if v >= delta and pred[i].kind == gold[j].kind else None
                       for j, v in enumerate(row)] for i, row in enumerate(iou)], len(gold))
    gp, pp = set().union(*g_tokens), set().union(*p_tokens)
    gb, pb = endpoints(gold), endpoints(pred)
    typed_correct = sum((endpoints(gold, typed=True) & endpoints(pred, typed=True)).values())
    predicted_set, gold_set = set(pred), set(gold)
    errors = [{"prediction": i, "gold": j, "reason": boundary_error(pred[i], gold[j])}
              for i, j, _ in boundary]
    return {
        "sample_id": sample_id, "gold_type": kind, "provenance": provenance,
        "status": status, "error": error,
        "gold": [asdict(s) for s in gold], "predicted": [asdict(s) for s in pred],
        "matches": {"hit": hit, "boundary_iou": boundary, "type": typed,
                    "exact": exact, "multi_span": multi},
        "boundary_errors": errors,
        "missed_gold": sorted(set(range(len(gold))) - {j for _, j, _ in hit}),
        "extra_predictions": sorted(set(range(len(pred))) - {i for i, _, _ in hit}),
        "structured_missed_gold": sorted(set(range(len(gold))) - {j for _, j, _ in multi}),
        "structured_extra_predictions": sorted(set(range(len(pred))) - {i for i, _, _ in multi}),
        "counts": {
            "gold": len(gold), "pred": len(pred), "hit": len(hit), "exact": len(exact),
            "type_correct": sum(pred[i].kind == gold[j].kind for i, j, _ in typed),
            "type_matched": len(typed), "iou": sum(v for _, _, v in boundary),
            "iou_matched": len(boundary),
            "near_boundary": len(matching([[v if v >= delta else None for v in row]
                                          for row in iou], len(gold))),
            "token_correct": len(gp & pp), "token_pred": len(pp), "token_gold": len(gp),
            "boundary_correct": sum((gb & pb).values()), "boundary_pred": sum(pb.values()),
            "boundary_gold": sum(gb.values()), "typed_boundary_correct": typed_correct, "multi": len(multi),
            "sample_exact": int(len(exact) == len(gold) == len(pred)),
            "set_exact": int(predicted_set == gold_set and len(pred) == len(predicted_set)),
            "set_iou": len(predicted_set & gold_set) / len(predicted_set | gold_set),
            "any_hit": int(bool(hit)), "all_hit": int(len(hit) == len(gold)),
        },
    }


def summarize(rows):
    c = Counter()
    for row in rows:
        c.update(row["counts"])
    c["predicted_samples"] = sum(r["counts"]["pred"] > 0 for r in rows)
    single = [row for row in rows if row["counts"]["gold"] == 1]
    multiple = [row["counts"] for row in rows if row["counts"]["gold"] > 1]
    n = len(rows)
    summary = {"n": n, "status": dict(Counter(r["status"] for r in rows)),
               "near_boundary_count": c["near_boundary"],
               "support": {"type_pairs": c["type_matched"], "single": len(single),
                           "multi": len(multiple), "iou_pairs": c["iou_matched"]}}
    denominators = {}

    def rate(name, numerator, denominator, reference_support):
        summary[name] = ratio(numerator, denominator)
        denominators[name] = {"numerator": numerator, "denominator": denominator,
                              "reference_support": reference_support}

    def prf(name, tp, predicted, gold):
        summary[name] = scores(tp, predicted, gold)
        for metric, num, den in (("precision", tp, predicted), ("recall", tp, gold),
                                 ("f1", 2 * tp, predicted + gold)):
            denominators[f"{name}.{metric}"] = {
                "numerator": num, "denominator": den, "reference_support": gold}

    prf("hit", c["hit"], c["pred"], c["gold"])
    prf("exact_span", c["exact"], c["pred"], c["gold"])
    prf("token", c["token_correct"], c["token_pred"], c["token_gold"])
    prf("boundary", c["boundary_correct"], c["boundary_pred"], c["boundary_gold"])
    prf("typed_boundary", c["typed_boundary_correct"], c["boundary_pred"], c["boundary_gold"])
    prf("structured_multi_span", *(sum(x[key] for x in multiple) for key in ("multi", "pred", "gold")))
    rate("type_accuracy", c["type_correct"], c["type_matched"], c["gold"])
    rate("type_match_coverage", c["type_matched"], c["gold"], c["gold"])
    rate("prediction_coverage", c["predicted_samples"], n, n)
    rate("exact_match", sum(r["counts"]["exact"] for r in single), len(single), len(single))
    rate("sample_level_em", c["sample_exact"], n, n)
    rate("span_iou", c["iou"], c["gold"], c["gold"])
    rate("matched_span_iou", c["iou"], c["iou_matched"], c["gold"])
    rate("any_hit_rate", c["any_hit"], n, n)
    rate("all_hit_rate", c["all_hit"], n, n)
    rate("structured_set_em", sum(x["set_exact"] for x in multiple), len(multiple), len(multiple))
    rate("structured_set_iou", sum(x["set_iou"] for x in multiple), len(multiple), len(multiple))
    summary["metric_counts"] = denominators
    return summary


def aggregate(categories, *, weighted):
    result, details = {}, {}
    for metric in next(iter(categories.values()))["metric_counts"]:
        included = []
        applicable = []
        for kind, group in categories.items():
            counts = group["metric_counts"][metric]
            if not counts["reference_support"]:
                continue
            applicable.append(kind)
            if counts["denominator"]:
                included.append((kind, counts))
        weights = [c["reference_support"] if weighted else 1 for _, c in included]
        numerator = sum(w * c["numerator"] / c["denominator"] for w, (_, c) in zip(weights, included))
        denominator = sum(weights)
        result[metric] = ratio(numerator, denominator)
        details[metric] = {
            "numerator": numerator, "denominator": denominator,
            "effective_category_count": len(included), "applicable_category_count": len(applicable),
            "category_coverage": ratio(len(included), len(applicable)),
            "effective_categories": [kind for kind, _ in included],
            "applicable_categories": applicable,
            "score_denominator": sum(c["denominator"] for _, c in included),
        }
    return result, details


def cohort_report(rows):
    categories = {kind: summarize([r for r in rows if r["gold_type"] == kind]) for kind in TYPES}
    macro, macro_support = aggregate(categories, weighted=False)
    weighted, weighted_support = aggregate(categories, weighted=True)
    return {"micro": summarize(rows), "macro": macro, "weighted": weighted,
            "aggregation_support": {"macro": macro_support, "weighted": weighted_support},
            "by_type": categories}


def evaluate_localization(gold_records, prediction_records, eta=0.6, delta=0.5):
    if not 0 < eta <= 1 or not 0 < delta <= 1:
        raise ValueError("Thresholds must be in (0, 1]")
    refs = references(gold_records)
    predictions = index(prediction_records, "sample_id")
    if extras := predictions.keys() - refs.keys():
        raise ValueError(f"Unknown prediction sample IDs: {sorted(extras)}")
    rows = []
    for sample_id, (text, kind, source, gold) in refs.items():
        pred, status, error = prediction(predictions.get(sample_id), text)
        rows.append(sample_metrics(sample_id, text, kind, source, gold, pred, status, error, eta, delta))
    single = [r for r in rows if r["counts"]["gold"] == 1]
    multiple = [r for r in rows if r["counts"]["gold"] > 1]
    single_report, multi_report = cohort_report(single), cohort_report(multiple)
    return {
        "protocol": {
            "version": PROTOCOL_VERSION, "tokenizer": TOKENIZER_VERSION, "eta": eta, "delta": delta,
            "python_version": platform.python_version(), "unicode_version": unicodedata.unidata_version,
            "tokenizer_regex": TOKEN.pattern, "tokenizer_flags": ["UNICODE"],
            "projection": "Any positive character overlap on unmodified text",
            "special_characters": "Word characters except underscore; internal straight/curly apostrophes; "
                                  "other non-whitespace code points individually, including combining marks",
            "iou_matching": "maximum_total_iou",
        },
        "provenance": dict(Counter(r["provenance"] for r in rows)),
        **cohort_report(rows),
        "single": single_report["micro"],
        "multi_extension": multi_report["micro"],
        "cohort_aggregation": {"single": single_report, "multi_extension": multi_report},
        "human_verified_single": summarize([r for r in single if r["provenance"] == "human_verified"]),
        "samples": rows,
    }
