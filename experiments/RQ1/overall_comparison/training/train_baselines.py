"""Sequential CPU training with Dev-only checkpoint and decoder selection."""
import itertools
import json
import math
from hashlib import sha256
from pathlib import Path
import random
import shutil
import sys
import time

import psutil
import torch
from torch.nn import functional as F
from transformers import AutoModel

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SMOKE = HERE
WEIGHTS = HERE / "weights"
DATA = HERE / "tokenized"
OUT = HERE / "results"
sys.path[:0] = [str(SMOKE), str(EXP.parent)]
from run_smoke import (CategoryConditioned, MODELS, TAGS, batch_input, bio_intervals,
                       compute_loss, fixtures, restore_span)
from dataset_reader import load_supervised, load_test_inputs, load_final_references
from evaluation.localization import evaluate_localization

PROC = psutil.Process()


def check(condition, error):
    if not condition:
        raise ValueError(error)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def reference(rows):
    return [{"sample_id": r["sample_id"], "text": r["text"], "gold_type": r["known_category"],
             "provenance": "derived", "gold_spans": r["gold_spans"]} for r in rows]


def verify(names, manifest):
    for name in names:
        check(digest(DATA / name) == manifest["artifact_sha256"][name], f"Frozen file changed: {name}")


def preflight(config, manifest):
    verify([f"{m}/{p}.jsonl" for m in MODELS for p in ("train", "dev")], manifest)
    cohorts, stats = {}, {}
    for name, short in MODELS.items():
        stats[name] = {}
        weights = [p for p in (WEIGHTS / short).iterdir()
                   if p.name in ("pytorch_model.bin", "model.safetensors")]
        check(len(weights) == 1 and digest(weights[0]) == read(SMOKE / f"{name}_result.json")["weight_file_sha256"],
              f"{name}: weight hash differs from smoke")
        for split, size in (("train", 540), ("dev", 77)):
            rows = list(load_supervised(name, split))
            ids = [(r["sample_id"], r["text"], r["known_category"]) for r in rows]
            check(len(ids) == len({r[0] for r in ids}) == size and cohorts.setdefault(split, ids) == ids,
                  "Inconsistent frozen membership")
            candidates = positives = 0
            for r in rows:
                n = len(r["input_ids"])
                spans = r["gold_spans"]
                mask = r["special_tokens_mask"]
                offsets = r["offset_mapping"]
                check(0 < n == len(mask) == len(offsets) <= config["max_length"], "Bad token dimensions")
                available = {i for i, (m, (a, b)) in enumerate(zip(mask, offsets)) if not m and a < b}
                if name == "spanbert":
                    raw = r["span_labels"]
                else:
                    tags = r["bio_tags"]
                    check(len(tags) == n and all((t is None) == bool(m) for t, m in zip(tags, mask)),
                          "BIO masking mismatch")
                    code = TAGS[r["known_category"]]
                    label_ids = {None: 0, "O": 0, f"B-{code}": 1, f"I-{code}": 2}
                    raw = [(a, b, r["known_category"]) for a, b in bio_intervals([label_ids[t] for t in tags])]
                check(all(kind == r["known_category"] and set(range(a,b)) <= available for a,b,kind in raw),
                      "Masked or wrong-category gold")
                check(sorted(restore_span(r,a,b) for a,b,_ in raw) ==
                      sorted((c["char_start"],c["char_end"]) for c in spans), "Gold round-trip failed")
                k = len(available)
                candidates += k*(k+1)//2
                positives += len(raw)
            stats[name][split] = {"n": len(rows), "max_tokens": max(len(r["input_ids"]) for r in rows),
                                 "candidate_spans": candidates, "positive_spans": positives}
    fixtures()
    probe = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(probe.parameters())
    probe(torch.ones(1,2)).sum().backward()
    opt.step()
    f = OUT / "probe.pt"
    torch.save({"model":probe.state_dict(), "optimizer":opt.state_dict()},f)
    stored = torch.load(f,map_location="cpu",weights_only=True)
    clone = torch.nn.Linear(2,2)
    clone_opt = torch.optim.AdamW(clone.parameters())
    clone.load_state_dict(stored["model"])
    clone_opt.load_state_dict(stored["optimizer"])
    check(torch.equal(probe.weight,clone.weight) and len(clone_opt.state)==2,"Checkpoint probe failed")
    f.unlink()
    r = next(load_supervised("bert_crf","dev"))
    report = evaluate_localization(reference([r]),[{"sample_id":r["sample_id"],"predicted_spans":[]}])
    check(report["protocol"]["version"]=="2.0.0" and report["micro"]["hit"]["fn"]==len(r["gold_spans"]),
          "Evaluation compatibility failed")
    counts=stats["spanbert"]["train"]
    config["span_positive_weight"]=min(32.0,math.sqrt((counts["candidate_spans"]-counts["positive_spans"])/counts["positive_spans"]))
    write(OUT/"preflight.json",{"datasets":stats,"config":config,"checkpoint_restore_probe":"pass","decoder_fixture":"pass"})
    print("Preflight passed",config["span_positive_weight"],flush=True)


def new_model(name):
    encoder, info=AutoModel.from_pretrained(WEIGHTS/MODELS[name],local_files_only=True,
                                             add_pooling_layer=False,output_loading_info=True)
    check(not info["missing_keys"] and not info["mismatched_keys"],f"Weight load failed: {info}")
    return CategoryConditioned(encoder,name=="spanbert")


def loss_for(model,scores,rows,indices,weight):
    if not model.span_head:
        return compute_loss(model,scores,rows,indices)
    losses=[]
    for i,(r,keep) in enumerate(zip(rows,indices)):
        index={k:j for j,k in enumerate(keep)}
        sub=scores[i][keep][:,keep]
        mask=torch.ones_like(sub,dtype=torch.bool).triu()
        target=torch.zeros_like(sub)
        for a,b,_ in r["span_labels"]:
            target[index[a],index[b-1]]=1
        losses.append(F.binary_cross_entropy_with_logits(sub[mask],target[mask],pos_weight=sub.new_tensor(weight)))
    return torch.stack(losses).mean()


def span_decode(scores, decoder):
    threshold, cap = decoder["threshold"],decoder["cap"]
    found=sorted(((float(scores[i,j]),i,j+1) for i,j in (scores>=threshold).triu().nonzero().tolist()),
                 key=lambda x:(-x[0],x[1],x[2]))
    selected=[]
    for _,a,b in found:
        if all(b<=x or a>=y for x,y in selected):
            selected.append((a,b))
            if len(selected)==cap:
                break
    return selected


def prediction(row,keep,runs):
    bounds=sorted({restore_span(row,keep[a],keep[b-1]+1) for a,b in runs})
    return {"sample_id":row["sample_id"],"predicted_spans":[
        {"char_start":a,"char_end":b,"predicted_type":row["known_category"]} for a,b in bounds]}


@torch.no_grad()
def infer(model,rows,config,labeled):
    model.eval()
    outputs,total=[],0.
    batch=config["batch_size"]
    for i in range(0,len(rows),batch):
        chunk=rows[i:i+batch]
        inputs,indices=batch_input(chunk,model.encoder.config)
        scores=model(*inputs)
        check(bool(scores.isfinite().all()),"Nonfinite inference scores")
        if labeled:
            loss=float(loss_for(model,scores,chunk,indices,config["span_positive_weight"]))
            check(math.isfinite(loss),"Nonfinite Dev loss")
            total+=loss*len(chunk)
        for j,(row,keep) in enumerate(zip(chunk,indices)):
            if model.span_head:
                outputs.append((row,keep,scores[j][keep][:,keep].clone()))
            else:
                outputs.append(prediction(row,keep,bio_intervals(model.crf.decode(scores[j,keep]))))
    return outputs,total/len(rows) if labeled else None


def predictions(outputs,decoder):
    if decoder is None:
        return outputs
    return [prediction(r,keep,span_decode(scores,decoder)) for r,keep,scores in outputs]


def select(outputs,dev,is_span,config):
    options=([{"threshold":t,"cap":c} for t,c in itertools.product(config["thresholds"],config["caps"])]
             if is_span else [None])
    refs=reference(dev)
    best,sweep=None,[]
    for decoder in options:
        preds=predictions(outputs,decoder)
        report=evaluate_localization(refs,preds)
        m=report["micro"]
        ranking=(m["hit"]["f1"],m["sample_level_em"],m["span_iou"])
        sweep.append({"decoder":decoder,"ranking":ranking,"predicted_count":m["hit"]["tp"]+m["hit"]["fp"]})
        if best is None or ranking>best[0]:
            best=ranking,decoder,report,preds
    return (*best,sweep)


def save_state(path,state):
    temp=path.with_suffix(".tmp")
    torch.save(state,temp)
    temp.replace(path)


def copy_state(source,path):
    temp=path.with_suffix(".tmp")
    shutil.copyfile(source,temp)
    temp.replace(path)


def train(name,config):
    folder=OUT/name
    folder.mkdir(exist_ok=True)
    binding={"model":name,"config":config,"dataset":digest(DATA/"manifest.json"),
             "implementation":digest(Path(__file__)),"shared_model":digest(SMOKE/"run_smoke.py")}
    cfg=folder/"training_config.json"
    if cfg.exists():
        check(read(cfg)==binding,"Resume configuration mismatch")
    else:
        write(cfg,binding)
        shutil.copyfile(Path(__file__),folder/"train_baselines.py")
        shutil.copyfile(SMOKE/"run_smoke.py",folder/"shared_model.py")
    lock=folder/"locked.json"
    latest,best=folder/"latest.pt",folder/"best.pt"
    if lock.exists():
        check(digest(best)==read(lock)["checkpoint_sha256"],"Locked checkpoint changed")
        return
    train_rows,dev=(list(load_supervised(name,s)) for s in ("train","dev"))
    torch.manual_seed(config["seed"])
    model=new_model(name)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"])
    progress={"epoch":0,"stale":0,"key":None,"history":[]}
    if latest.exists():
        state=torch.load(latest,weights_only=True,map_location="cpu")
        check(state["binding"]==binding,"Resume checkpoint mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        progress=state["progress"]
        del state
        if progress["epoch"]==progress["best_epoch"]:
            copy_state(latest,best)
    for epoch in range(progress["epoch"]+1,config["epochs"]+1):
        if progress["stale"]>=config["patience"]:
            break
        start=time.perf_counter()
        order=list(range(len(train_rows)))
        random.Random(config["seed"]+epoch).shuffle(order)
        model.train()
        total=0.
        for step in range(0,len(order),config["batch_size"]):
            rows=[train_rows[j] for j in order[step:step+config["batch_size"]]]
            inputs,indices=batch_input(rows,model.encoder.config)
            optimizer.zero_grad(set_to_none=True)
            loss=loss_for(model,model(*inputs),rows,indices,config["span_positive_weight"])
            check(math.isfinite(float(loss.detach())),"Nonfinite Train loss")
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(rows)
        outputs,dev_loss=infer(model,dev,config,True)
        rank,decoder,report,preds,sweep=select(outputs,dev,model.span_head,config)
        memory=PROC.memory_info()
        record={"epoch":epoch,"train_loss":total/len(train_rows),"dev_loss":dev_loss,"dev":report["micro"],
                "decoder":decoder,"seconds":time.perf_counter()-start,"rss_bytes":memory.rss,
                "process_lifetime_peak_bytes":getattr(memory,"peak_wset",None)}
        improved=progress["key"] is None or rank>tuple(progress["key"])
        progress["history"].append(record)
        progress.update(epoch=epoch,stale=0 if improved else progress["stale"]+1)
        if improved:
            progress.update(key=list(rank),best_epoch=epoch,decoder=decoder)
        stage=folder/"dev"/str(epoch)
        write(stage/"evaluation.json",report)
        write(stage/"predictions.json",preds)
        write(stage/"decoder_sweep.json",sweep)
        state={"binding":binding,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
               "progress":progress,"rng":torch.get_rng_state()}
        save_state(latest,state)
        if improved:
            copy_state(latest,best)
        del state
        write(folder/"training_log.json",progress["history"])
        print(name,epoch,round(record["train_loss"],5),round(dev_loss,5),round(rank[0],5),improved,
              round(record["seconds"],2),decoder,flush=True)
    state=torch.load(best,weights_only=True,map_location="cpu")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    del state
    check(bool(optimizer.state),"Optimizer restoration failed")
    outputs,_=infer(model,dev,config,True)
    prior=folder/"dev"/str(progress["best_epoch"])
    check(predictions(outputs,progress["decoder"])==read(prior/"predictions.json"),"Restored Dev predictions differ")
    write(folder/"dev_results.json",read(prior/"evaluation.json"))
    write(lock,{"best_epoch":progress["best_epoch"],"epochs_completed":progress["epoch"],
                "decoder":progress["decoder"],"checkpoint_sha256":digest(best),"resume_probe":"passed",
                "dev_ranking":progress["key"]})
    print("Locked",name,progress["best_epoch"],flush=True)


def test(name,config,manifest):
    folder=OUT/name
    lock=read(folder/"locked.json")
    verify([f"{name}/test.jsonl","evaluation_only/test_gold.json"],manifest)
    rows=list(load_test_inputs(name))
    refs=list(load_final_references())
    check(len(rows)==len(refs)==154 and all((a["sample_id"],a["text"],a["known_category"])==
          (b["sample_id"],b["text"],b["gold_type"]) for a,b in zip(rows,refs)),"Test cohorts differ")
    check(all(len(r["input_ids"])<=config["max_length"] for r in rows),"Test exceeds max length")
    check(digest(folder/"best.pt")==lock["checkpoint_sha256"],"Locked checkpoint changed")
    model=new_model(name)
    state=torch.load(folder/"best.pt",weights_only=True,map_location="cpu")
    model.load_state_dict(state["model"])
    del state
    outputs,_=infer(model,rows,config,False)
    preds=predictions(outputs,lock["decoder"])
    report=evaluate_localization(refs,preds)
    check(report["micro"]["n"]==154 and report["micro"]["status"].keys()<={"ok","no_output"},
          "Invalid evaluation predictions")
    write(folder/"test_predictions.json",preds)
    write(folder/"evaluation.json",report)
    print("Test",name,report["micro"]["hit"]["f1"],flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    config=read(HERE/"config.json")
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    manifest=read(DATA/"manifest.json")
    preflight(config,manifest)
    if "--preflight-only" in sys.argv:
        return
    for name in MODELS:
        train(name,config)
    check(all((OUT/name/"locked.json").is_file() for name in MODELS),"Incomplete checkpoint lock")
    for name in MODELS:
        test(name,config,manifest)


if __name__=="__main__":
    main()

