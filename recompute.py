"""Read-only evaluation CLI with explicit package and output roots."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from evaluation.localization import evaluate_localization


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def records(path):
    text = path.read_text(encoding="utf-8-sig")
    return [json.loads(line) for line in text.splitlines() if line.strip()] if path.suffix == ".jsonl" else json.loads(text)


def predictions(path, legacy_status=False):
    items = records(path)
    result = []
    for record in items:
        if "predicted_spans" not in record:
            coords = record["D_current"] if "D_current" in record else record["coordinates"]
            record = dict(sample_id=record["sample_id"], text=record["text"], predicted_spans=[
                dict(char_start=a, char_end=b, predicted_type=record["category"]) for a, b in coords
            ])
        if legacy_status:
            record = {k:v for k,v in record.items() if k != "status"}
        result.append(record)
    if len(result)!=154 or len({r["sample_id"] for r in result})!=154:
        raise ValueError(f"Expected 154 unique predictions: {path}")
    return result


def mean_report(groups):
    keys = ("hit","exact_span","token","boundary")
    out = {}
    for group,runs in groups.items():
        metric = {k:[r["micro"][k]["f1"] for r in runs] for k in keys}
        metric.update({k:[r["micro"][k] for r in runs] for k in ("sample_level_em","span_iou","coverage") if k in runs[0]["micro"]})
        metric["prediction_coverage"] = [r["micro"]["prediction_coverage"] for r in runs]
        out[group] = {k:dict(mean=statistics.mean(v),sd=statistics.stdev(v) if len(v)>1 else None) for k,v in metric.items()}
    return out


def paired(groups, source):
    import numpy as np
    design = np.load(source)
    w,t = design["bootstrap"].astype(float),design["swap"].astype(float)
    def arr(group):
        return np.stack([[[s["counts"][k] for k in ("hit","exact","sample_exact","pred","gold")]+[1]
                          for s in sorted(r["samples"],key=lambda s:s["sample_id"])] for r in groups[group]],axis=1)
    def calc(s):
        return np.stack([2*s[...,0]/(s[...,3]+s[...,4]),2*s[...,1]/(s[...,3]+s[...,4]),s[...,2]/s[...,5]],axis=-1).mean(axis=-2)
    def weighted(weights,x):
        return (weights @ x.reshape(154,-1)).reshape(len(weights),-1,6)
    out=[]
    for group in ("Rule-only","BERT-CRF","RoBERTa-CRF","SpanBERT","LLM-only"):
        x,y=arr("LMAlocation"),arr(group)
        delta=calc(x.sum(0))-calc(y.sum(0))
        bootstrap=calc(weighted(w,x))-calc(weighted(w,y))
        z=math.lcm(x.shape[1],y.shape[1])
        x=x[:,np.arange(z)%x.shape[1]];y=y[:,np.arange(z)%y.shape[1]]
        change=weighted(t,y-x)
        permutation=calc(x.sum(0)+change)-calc(y.sum(0)-change)
        for j,key in enumerate(("Hit-F1","Exact Span F1","Sample EM")):
            lo,hi=np.quantile(bootstrap[:,j],[.025,.975],method="linear")
            extreme=int((abs(permutation[:,j])>=abs(delta[j])-1e-12).sum())
            out.append(dict(baseline=group,metric=key,delta_pp=100*delta[j],ci_low_pp=100*lo,ci_high_pp=100*hi,
                            extreme=extreme,p_raw=(extreme+1)/(len(w)+1)))
    adjusted=0
    for rank,r in enumerate(sorted(out,key=lambda r:r["p_raw"]),1):
        adjusted=max(adjusted,min(1,(len(out)-rank+1)*r["p_raw"]))
        r.update(holm_rank=rank,p_holm=adjusted,significant=adjusted<=.05)
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["table17","table25","paired","rq3","rq4","groups","end-to-end","end-to-end-paper","unified","scale"])
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--gold",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    if args.task=="rq4":
        parser.error("Use experiments/RQ4/human_assistance/statistical_analysis.py to recompute from local package assets")
    gold=[]
    for row in rows(args.gold or root/"data/Test154/test.csv"):
        spans=json.loads(row["gold_spans"])
        assert all(row["text"][s["char_start"]:s["char_end"]]==s["text"] for s in spans)
        gold.append(dict(sample_id=row["sample_id"],text=row["text"],gold_type=row["category"],
                         gold_spans=spans,provenance=row["annotation_provenance"]))
    assert len(gold)==154 and sum(len(r["gold_spans"]) for r in gold)==212
    path=root/"experiments/RQ1/overall_comparison"
    groups=defaultdict(list)
    for asset in rows(path/"prediction_assets.csv"):
        name=asset["method"]
        if name not in ("Rule-only","BERT-CRF","RoBERTa-CRF","SpanBERT","LLM-only","LMAlocation"):
            continue
        if args.task=="table25" and name!="LMAlocation":
            continue
        groups[name].append(evaluate_localization(gold,predictions(root/asset["file"]),eta=.6,delta=.5))
    if args.task in {"groups","end-to-end","end-to-end-paper","unified","scale"}:
        from rq_replay import replay
        result=replay(args.task,root,gold)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",encoding="utf8") as file:
            json.dump(result,file,ensure_ascii=False,indent=2)
        return
    if args.task=="table25":
        names={"LMAlocation":"Full"}
        groups={names[k]:v for k,v in groups.items()}
        for asset in rows(root/"experiments/RQ2/mechanism_ablation/prediction_assets.csv"):
            groups.setdefault(asset["group"],[]).append(evaluate_localization(gold,predictions(root/asset["file"],legacy_status=True),eta=.6,delta=.5))
    if args.task=="rq3":
        result=[dict(eta=eta,delta=delta,runs=mean_report({name:[evaluate_localization(
            gold,predictions(root/asset["file"]),eta=eta,delta=delta) for asset in rows(path/"prediction_assets.csv")
            if asset["method"]==name] for name in groups})) for eta in (.4,.5,.6,.7,.8) for delta in (.3,.5,.7)]
    else:
        result=paired(groups,root/"experiments/RQ1/statistical_significance/paired_draws.npz") if args.task=="paired" else mean_report(groups)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as file:
        json.dump(result,file,ensure_ascii=False,indent=2)


if __name__=="__main__":
    main()
