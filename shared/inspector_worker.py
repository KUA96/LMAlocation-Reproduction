"""Inspect one record without permitting network access."""
import contextlib
import importlib
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch

source, root, category = sys.argv[1:]
sys.path.insert(0,root)
import mechanisms.mechanism_1 as inspector_package
inspector_package.__path__ = [source]
sys.modules.pop('mechanisms.mechanism_1.independent_evidence', None)
del inspector_package.independent_evidence
job = json.load(sys.stdin)
text, loc = job['requirement'], job['localization']
with contextlib.redirect_stdout(sys.stderr), patch.object(socket.socket,'connect',side_effect=OSError('Inspector offline')):
    from mechanisms.mechanism_1 import automatic_evidence,legacy_reply_evidence,independent_evidence
    from shared.inspector_headers import _semantic_headers
    raw=loc['raw_response']
    parsed=legacy_reply_evidence.parse_reply(_semantic_headers(raw) if category=='semantic' else raw,text)
    items,evidence=automatic_evidence.extract(text,category,parsed)
    module=importlib.import_module(f'mechanisms.mechanism_1.{category}_evidence')
    assert Path(module.__file__).resolve().is_relative_to(Path(source).resolve())
    args=(text,parsed,items,evidence,independent_evidence.parser)
    failure=None
    try:
        getattr(module,'inspect_'+category)(*args)
    except Exception as exc:
        failure=f'{type(exc).__name__}: {exc}'
    doc=independent_evidence.parser()(text)
    relations=[dict(index=t.i,text=t.text,start=t.idx,end=t.idx+len(t.text),dependency=t.dep_,head=t.head.i,pos=t.pos_) for t in doc if not t.is_space]
    def audit(value,path=''):
        if isinstance(value,dict):
            for k,v in value.items():
                yield from audit(v,path+'/'+k)
        elif isinstance(value,list):
            for i,v in enumerate(value):
                yield from audit(v,path+'/'+str(i))
        elif isinstance(value,str) and value in ('supported','contradicted','unknown'):
            yield dict(path=path,observation=value,authority='local_inspector_diagnostic')
    labels=list(audit(evidence))
    out=dict(evidence_status='partial' if failure else 'available',evidence=evidence,
             entry=module.__file__,originals=[dict(id=f'E{i}',text=x['text']) for i,x in enumerate(items,1)],
             structural_relations=relations,source_coordinates=[r for r in relations if any(r['start']<b and a<r['end'] for a,b in loc['source_trigger']['spans'])],
             supporting_evidence=[x for x in labels if x['observation']=='supported'],
             contradicting_evidence=[x for x in labels if x['observation']=='contradicted'],
             unknown_items=[failure] if failure else [])
json.dump(out,sys.stdout,ensure_ascii=False,default=str)
