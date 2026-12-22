"""Additional paper tables using the unchanged localization evaluator."""
import csv
import json
from collections import Counter
from recompute import predictions, records, rows, mean_report
from evaluation.localization import evaluate_localization


def replay(task, root, gold):
    def score(gold, predicted):
        return evaluate_localization(gold, predicted, eta=.6, delta=.5)
    e=root/"experiments"
    index=rows(e/"RQ1/overall_comparison/prediction_assets.csv")
    if task=="groups":
        results=[]
        for a in index:
            pred=predictions(root/a["file"])
            groups={name:{g["sample_id"] for g in gold if g["gold_type"]==name}
                    for name in {g["gold_type"] for g in gold}}
            groups.update({name:{g["sample_id"] for g in gold if (len(g["gold_spans"])==1)==single}
                           for name,single in (("single",True),("multi",False))})
            for name, ids in groups.items():
                m=score([g for g in gold if g["sample_id"] in ids],[p for p in pred if p["sample_id"] in ids])["micro"]
                results.append(dict(method=a["method"],run=a["run"],group=name,metrics=m))
        return results
    if task in {"end-to-end", "end-to-end-paper"}:
        d=e/"RQ1/end_to_end"
        refs=gold
        pred=records(d/"final_predictions.jsonl")
        out={}
        for n in (154,136):
            expected=json.loads((d/f"evaluation_{n}.json").read_text(encoding="utf-8-sig"))
            ids={r["sample_id"] for r in expected["samples"]}
            out[n]=score([r for r in refs if r["sample_id"] in ids],[r for r in pred if r["sample_id"] in ids])["micro"]
        if task == "end-to-end-paper":
            with (d/"detection/detection_results.csv").open(encoding="gbk", newline="") as file:
                detection = {row["语句ID"]: row for row in csv.DictReader(file)}
            references = {row["sample_id"]: row for row in refs}
            predictions_by_id = {row["sample_id"]: row for row in pred}
            if detection.keys() != references.keys() or detection.keys() != predictions_by_id.keys():
                raise ValueError("End-to-end experiment cohorts differ")
            table22 = {}
            table24 = Counter()
            for sid, row in detection.items():
                ref, prediction = references[sid], predictions_by_id[sid]
                category, predicted = ref["gold_type"], row["预测类型"]
                if row["原始语句"] != ref["text"] or row["原始语句"] != prediction["text"] or predicted != prediction["predicted_type"]:
                    raise ValueError(f"{sid}: detection input and evaluation assets disagree")
                counts = table22.setdefault(category, {"n": 0, "detected": 0, "type_correct": 0})
                counts["n"] += 1
                counts["detected"] += bool(predicted)
                counts["type_correct"] += predicted == category
                if not predicted:
                    table24["not_entered"] += 1
                elif predicted != category:
                    table24["type_mismatch"] += 1
                else:
                    expected = sorted((x["char_start"], x["char_end"], category) for x in ref["gold_spans"])
                    actual = sorted((x["char_start"], x["char_end"], x["predicted_type"]) for x in prediction["predicted_spans"])
                    table24["joint_correct" if expected == actual else "strict_span_mismatch"] += 1
            table22["total"] = {k: sum(v[k] for v in table22.values()) for k in ("n", "detected", "type_correct")}
            for v in table22.values():
                v.update(detection_rate=v["detected"]/v["n"], type_hit_rate=v["type_correct"]/v["n"],
                         conditional_type_accuracy=v["type_correct"]/v["detected"] if v["detected"] else 0)
            return {"table22": table22, "table23": out, "table24": {
                k: {"n": n, "rate": n/len(detection)} for k, n in table24.items()
            }}
        return out
    if task=="unified":
        d=e/"RQ2/unified_pipeline"
        grouped={"Unified":[score(gold,predictions(d/f"round{i}/final_predictions.jsonl")) for i in (1,2,3)],
                 "Full":[score(gold,predictions(root/a["file"])) for a in index if a["method"]=="LMAlocation"]}
        return {"by_run":{k:[x["micro"] for x in v] for k,v in grouped.items()},"summary":mean_report(grouped)}
    d=e/"RQ3/training_size"
    return [dict(**a,metrics=score(gold,predictions(root/a["file"]))["micro"])
            for a in rows(d/"prediction_assets.csv")]
