"""Experiment-only generalist and direct localization contract."""
import json, os
from openai import OpenAI
from pipeline import localization
from mechanisms.m123_v4.contracts import GROUPS,spans

GENERAL = """Analyze the ambiguity of the supplied English requirement under the given category. Treat rules and NLP observations as hypotheses. Identify the smallest source spans needed to mark the ambiguity, state two distinct interpretations, and explain what permits both. Return only JSON with exactly these keys: category (copy the supplied category), spans (array of objects with text, start, end), readings (array of two nonempty interpretation strings), reason (nonempty string). Copy each marked substring verbatim. Use zero-based half-open Python character indices in requirement only. Preserve separate segments. Use an empty spans array if you cannot locate a trigger. Do not rewrite the requirement as a span."""
LABELS={
 'lexical':('Sense A','Sense B'),'syntactic':('Parse Path 1','Parse Path 2'),
 'semantic':('Reading A','Reading B'),'pragmatic':('Context A','Context B'),
 'syntax':('Pattern A','Pattern B'),'language_error':('Fix A','Fix B')}
def load(category,offline,*args):
    shell={'SYS_PROMPT':GENERAL}
    if category=='syntactic':
        # Retain the existing local syntactic pattern detector only.
        shell['AmbiguityPatternDetector']=localization_original(category,offline)['AmbiguityPatternDetector']
    return shell
localization_original=localization.load

def prompt(sample,_agent,prep,patterns,_config):
    user=json.dumps(dict(requirement=sample.requirement,category=sample.ambiguity_type,nlp=prep,patterns=patterns),ensure_ascii=False)
    return dict(system=GENERAL,user=user,original_system=GENERAL,original_user=user,
                nlp_injection=prep,pattern_injection=patterns,syntactic_injection=(patterns or {}).get('syntactic_patterns',[]))

def metadata(_agent,_offline):
    return dict(mode='live',agent='generalist',model='deepseek-flash',temperature=.5,seed=123,base_url='https://api.deepseek.com',http_status=None)

def call(payload,metadata):
    with OpenAI(api_key=os.environ['LMA_API_KEY'],base_url=payload['base_url'],max_retries=0,timeout=180) as client:
        args={k:v for k,v in payload.items() if k!='base_url'}
        reply=client.chat.completions.with_raw_response.create(**args)
        metadata['http_status']=reply.status_code
        body=reply.parse().model_dump(mode='json')
        return body['choices'][0]['message']['content'] or '',body

def decode(raw,text,category):
    def unique(items):
        out=dict(items)
        if len(out)!=len(items):raise ValueError('Duplicate response keys')
        return out
    v=json.loads(raw,object_pairs_hook=unique)
    if not isinstance(v,dict) or set(v)!= {'category','spans','readings','reason'} or v['category']!=category:
        raise ValueError('Invalid or mismatched response category/fields')
    rr=v['readings']
    if not isinstance(rr,list) or len(rr)!=2 or not all(isinstance(x,str) and x.strip() for x in rr) or rr[0].strip()==rr[1].strip():
        raise ValueError('Two distinct readings required')
    if not isinstance(v['reason'],str) or not v['reason'].strip() or not isinstance(v['spans'],list):
        raise ValueError('Invalid reason or spans')
    if any(not isinstance(x,dict) or set(x)!={'text','start','end'} for x in v['spans']):
        raise ValueError('Invalid span entry')
    coords=spans([[x['start'],x['end']] for x in v['spans']],text)
    if any(text[a:b]!=x['text'] for (a,b),x in zip(coords,v['spans'])):
        raise ValueError('Span recut mismatch')
    return v,coords

def adapter(v,coords):
    category=v['category']; field=GROUPS[category][0]
    block='\n'.join(f'{label}: {txt}' for label,txt in zip(LABELS[category],v['readings']))
    declared=json.dumps([x['text'] for x in v['spans']],ensure_ascii=False)
    parsed={field:block,'Minimal Trigger Span':declared,'Reason Analysis':v['reason']}
    return dict(parsed=parsed,category_specific_fields=parsed,raw_trigger_span=declared,reason_analysis=v['reason'],
        candidate_interpretations=dict(field=field,raw=block)),dict(status='explicit_components',
        mapping_status='success' if coords else 'invalid_quote',spans=list(coords),
        components=[dict(text=x['text'],span=[x['start'],x['end']]) for x in v['spans']],declarations=[declared])

