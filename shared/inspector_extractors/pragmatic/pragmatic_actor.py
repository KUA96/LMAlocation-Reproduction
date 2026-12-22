"""Role-labelled actor/action edges with explicit exclusivity."""
import re

ROLES={'is responsible for':'responsibility','is accountable for':'responsibility',
       'performs':'execution','executes':'execution','authorizes':'authorization',
       'approves':'authorization','bears the consequences of':'outcome'}
PATTERN=re.compile(r'(only )?(?:the )?([\w -]+?) ('+'|'.join(ROLES)+r') (.+)')

def parse(text):
    edges=[]
    for sentence in text.lower().strip().rstrip('.').split('. '):
        negative=bool(re.search(r'\b(?:does not|is not)\b',sentence))
        sentence=sentence.replace(' does not perform ',' performs ').replace(' does not authorize ',' authorizes ').replace(' is not ',' is ')
        m=PATTERN.fullmatch(sentence)
        if not m or re.search(r'\b(not|or|unless|if|may|can|and)\b',m[2]) or re.search(r'\b(if|unless|or|except)\b',m[4]):
            return []
        actions=sorted(set(m[4].split(' and ')))
        edges.append(dict(negative=negative,actor=m[2],role=ROLES[m[3]],actions=actions,only=bool(m[1])))
    return edges

def inspect(source,text):
    facts,claims=parse(source),parse(text)
    data=dict(source=facts,claim=claims)
    if not facts or not claims:
        return None,data,'No explicit role assignment'
    actors={f['actor'] for f in facts}
    actions={v for f in facts for v in f['actions']}
    anchored=True
    conflict=False
    supported=True
    for c in claims:
        anchored &= c['actor'] in actors and set(c['actions'])<=actions
        for f in facts:
            if (c['actor']==f['actor'] and c['role']==f['role'] and c['negative']!=f['negative']
                    and set(c['actions']).intersection(f['actions'])):
                conflict=True
            if (not c['negative'] and not f['negative'] and c['role']==f['role'] and c['actor']!=f['actor'] and (c['only'] or f['only'])
                    and set(c['actions']).intersection(f['actions'])):
                conflict=True
        supported &= any(c['negative']==f['negative'] and c['actor']==f['actor'] and c['role']==f['role']
                         and c['actions']==f['actions'] and (not c['only'] or f['only']) for f in facts)
    if anchored:
        data['edges']=sorted({(c['actor'],c['role'],action,c['only'],c['negative']) for c in claims for action in c['actions']})
    if conflict and anchored:
        return False,data,'Polarity or exclusive assignment conflicts'
    if not anchored or not supported:
        return None,data,'Actor, role or complete action scope not established'
    return True,data,'Explicit role and action scope'

def compare(a,b):
    if not a.get('edges') or not b.get('edges'):
        return None,'Unanchored actor or action'
    return a['edges']!=b['edges'],'Compare actor, duty, execution, authorization, outcome and scope'

