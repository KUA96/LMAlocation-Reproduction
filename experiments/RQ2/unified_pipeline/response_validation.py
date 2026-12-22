"""Strict response validation from the formal Unified experiment."""
import json

def parse(raw,row):
 def unique(items):
  d=dict(items)
  if len(d)!=len(items):raise ValueError('duplicate_key')
  return d
 x=json.loads(raw,object_pairs_hook=unique)
 if not isinstance(x,dict) or set(x)!={'sample_id','category','requirement','spans','explanation','readings','cause','status'}:raise ValueError('invalid_fields')
 if any(x[k]!=row[k] for k in ('sample_id','category','requirement')):raise ValueError('echo_mismatch')
 if not all(isinstance(x[k],str) and x[k].strip() for k in ('explanation','cause')):raise ValueError('missing_explanation')
 rr=x['readings']
 if not isinstance(rr,list) or len(rr)!=2 or not all(isinstance(z,str) and z.strip() for z in rr) or rr[0].strip()==rr[1].strip():raise ValueError('invalid_readings')
 if not isinstance(x['spans'],list) or x['status']!=('ok' if x['spans'] else 'empty'):raise ValueError('invalid_status')
 last=0;t=row['requirement']
 for s in x['spans']:
  if not isinstance(s,dict) or set(s)!={'text','start','end'}:raise ValueError('invalid_span')
  a,b=s['start'],s['end']
  if type(a)!=int or type(b)!=int or not last<=a<b<=len(t) or not t[a:b].strip():raise ValueError('invalid_coordinates')
  if t[a:b]!=s['text']:raise ValueError('recut_mismatch')
  last=b
 return x
