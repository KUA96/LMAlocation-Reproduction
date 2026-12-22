from common import *
import argparse
import torch,time
parser=argparse.ArgumentParser()
parser.add_argument("--output",type=Path,required=True)
parser.add_argument("--weights",type=Path,required=True,help="Root holding bert/, roberta/, spanbert/ locked weights and tokenizers")
args=parser.parse_args()
D=args.output.resolve()
D.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(ROOT))
import train_baselines as t
from label_conversion import load_tokenizer,convert_record
verify()
t.WEIGHTS=args.weights.resolve()
dest=D/"tokenized"; t.DATA=dest;t.OUT=D/"seeds";t.OUT.mkdir(exist_ok=True)
tok_cache={}
for m,short in t.MODELS.items():
 tok=load_tokenizer(short,t.WEIGHTS/short);tok_cache[m]=tok
 for s in ("train","dev","test"):
  data=[]
  for r in (refs(s) if s!="test" else map(feature,rows(s))):
   if s!="test":
    data.append({**r,**convert_record(r,short,tok)})
   else:
    encoded=tok(r["text"],truncation=False,return_offsets_mapping=True,return_special_tokens_mask=True)
    data.append({**r,**{k:encoded[k] for k in ("input_ids","offset_mapping","special_tokens_mask")}})
  p=dest/m/f"{s}.jsonl";p.parent.mkdir(parents=True,exist_ok=True)
  p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data),encoding="utf8")
art={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob("*.jsonl")}
save(dest/"manifest.json",dict(artifact_sha256=art,v2_manifest=sha(HERE/"data_hashes.json")))
def load(m,s):
 return (json.loads(l) for l in (dest/m/f"{s}.jsonl").read_text(encoding="utf8").splitlines())
t.load_supervised=load;t.load_test_inputs=lambda m:load(m,"test")
cfg=t.read(t.HERE/"config.json")
torch.set_num_threads(cfg["threads"]);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
t.preflight(cfg,read(dest/"manifest.json"))
seeds=(42,123,2026)
save(D/"training_protocol.json",dict(config=cfg,seeds=seeds,trainer=sha(Path(t.__file__)),selection="Dev only; all nine locked before Test evaluation"))
for seed in seeds:
 t.OUT=D/"seeds"/str(seed);t.OUT.mkdir(exist_ok=True)
 for m in t.MODELS:
  print(seed,m,flush=True);t.train(m,{**cfg,"seed":seed})
assert len(list((D/"seeds").glob("*/*/locked.json")))==9
gold=refs("test")
for seed in seeds:
 for m,short in t.MODELS.items():
  for g in gold:convert_record(g,short,tok_cache[m])
save(dest/"evaluation_only/test_gold.json",gold)
art["evaluation_only/test_gold.json"]=sha(dest/"evaluation_only/test_gold.json")
t.load_final_references=lambda:iter(gold)
for seed in seeds:
 t.OUT=D/"seeds"/str(seed)
 for m in t.MODELS:
  start=time.perf_counter();t.test(m,{**cfg,"seed":seed},dict(artifact_sha256=art))
  save(t.OUT/m/"test_timing.json",dict(test_wall_seconds=time.perf_counter()-start))
