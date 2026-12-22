import argparse
import csv
import json
import sys
from pathlib import Path
from .config import Config
from .runner import run
from .terminal_trace import display, redact
from .schemas import AGENTS,Sample

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--input",type=Path)
    p.add_argument("--category",choices=AGENTS)
    p.add_argument("--config",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--responses",type=Path,help="JSON object mapping sample_id to offline reply")
    p.add_argument("--live",action="store_true",help="Run the original Agent online")
    p.add_argument("--agent-archives",type=Path,help="Sample ID keyed full Agent archives for v4")
    p.add_argument("--localizer-contexts",type=Path,help="Sample ID keyed v4 bound evidence and plans")
    p.add_argument("--joint2-replays",type=Path,help="Sample ID keyed v4 request and response records")
    p.add_argument("--v4-joint2-live",action="store_true",help="Enable real v4 joint-2 with one journaled exchange per sample")
    p.add_argument("--trace",action="store_true",help="Print each stage as it finishes")
    a=p.parse_args()
    cfg=Config(**json.loads(a.config.read_text(encoding="utf-8-sig"))) if a.config else Config()
    route=cfg.ambiguity_localizer_version
    if a.trace and hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if sum(bool(option) for option in (a.responses,a.live,a.agent_archives))!=1:
        p.error("Choose exactly one of --responses, --agent-archives and --live")
    if a.joint2_replays and a.v4_joint2_live:
        p.error("Choose archived replay or live joint-2")
    if a.joint2_replays:
        from .m123_v4_transport import replay
    if a.v4_joint2_live:
        from .m123_v4_transport import live
    if a.text is not None:
        rows=[dict(sample_id="single",requirement=a.text,ambiguity_type=a.category)]
    elif a.input.suffix.lower()==".csv":
        with a.input.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
    else:
        rows=json.loads(a.input.read_text(encoding="utf-8-sig"))
    if not isinstance(rows,list) or not rows:
        p.error("Expected a nonempty input array")
    samples=[Sample(**row) for row in rows]
    if len({x.sample_id for x in samples})!=len(samples):
        p.error("Duplicate sample IDs")
    offline=json.loads(a.responses.read_text(encoding="utf-8-sig")) if a.responses else {}
    archives=json.loads(a.agent_archives.read_text(encoding="utf-8-sig")) if a.agent_archives else {}
    contexts=json.loads(a.localizer_contexts.read_text(encoding="utf-8-sig")) if a.localizer_contexts else {}
    replays=json.loads(a.joint2_replays.read_text(encoding="utf-8-sig")) if a.joint2_replays else {}
    if not all(isinstance(x,dict) for x in (offline,archives,contexts,replays)):
        p.error("Expected sample ID keyed JSON objects")
    response_types=(str,dict)
    if a.responses and any(not isinstance(offline.get(x.sample_id),response_types) for x in samples):
        p.error("Provide a response for every sample ID")
    if a.agent_archives and any(not isinstance(archives.get(x.sample_id),dict) for x in samples):
        p.error("Provide a complete Agent archive for every sample ID")
    a.out.mkdir(parents=True,exist_ok=False)
    for index,x in enumerate(samples,1):
        folder=a.out if len(samples)==1 else a.out/f"sample-{index:04d}"
        if folder!=a.out:
            folder.mkdir()
        transport=(live(folder/"joint2") if a.v4_joint2_live else
                   replay(replays[x.sample_id]) if x.sample_id in replays else None)
        result=run(x,cfg,agent_archive=archives.get(x.sample_id),localizer_context=contexts.get(x.sample_id),
                   localizer_exchange=transport,offline=not a.live,offline_response=offline.get(x.sample_id),
                   on_stage=display if a.trace else None)
        with (folder/"result.json").open("x",encoding="utf8") as f:
            json.dump(redact(result),f,ensure_ascii=False,indent=2)
            f.write("\n")
        if a.trace:
            print("="*50+"\nPIPELINE EXECUTION FINISHED\n"+"="*50,flush=True)
        if a.v4_joint2_live and result.get("localizer_result",{}).get("delivery_status")=="delivery_unknown":
            raise SystemExit("joint-2 delivery unknown. Stopped before remaining samples.")

if __name__=="__main__":
    main()


