"""Explicit or entailed premises of simple acceptance rules."""
import re

def parse(s):
    m=re.fullmatch(r'if (and only if )?([^,]+), (do not )?([\w -]+)',s)
    if not m or re.search(r'\b(or|unless|except)\b',s):
        return None
    parts=sorted(set(m[2].split(' and ')))
    limit=re.fullmatch(r'([\w -]+?) (?:is at least |>=\s*)(\d+)',m[2])
    if limit and len(parts)>1:
        return None
    premise=['minimum',limit[1],int(limit[2])] if limit else ['facts',*parts]
    return dict(premise=premise,effect=m[4],positive=not m[3],exact=bool(m[1]))

def inspect(source,text):
    expressions=source.lower().strip().rstrip('.').split('. ')
    facts=[parse(s) for s in expressions]
    literal=text.lower().strip().rstrip('.')
    claim=parse(literal)
    data=dict(source=facts,claim=claim,basis='unconfirmed')
    if not claim or not all(facts):
        return None,data,'No verifiable premise and consequence'
    for fact in facts:
        if fact['effect']!=claim['effect']:
            continue
        x,y=fact['premise'],claim['premise']
        if x==y and fact['positive']!=claim['positive']:
            data['basis']='conflict'
            return False,data,'Opposite consequences under the same premise'
        if fact['positive']!=claim['positive']:
            continue
        if fact==claim:
            data['basis']='explicit' if literal in expressions else 'inferred'
            return True,data,'Source rule or equivalent normalization'
        if x[0]==y[0]=='minimum' and x[1]==y[1]:
            if fact['exact'] and (claim['exact'] or y[2]<x[2]):
                data['basis']='conflict'
                return False,data,'Changed necessary and sufficient threshold'
            if not claim['exact'] and y[2]>=x[2]:
                data['basis']='inferred'
                return True,data,'Stronger numeric premise entails the sufficient condition'
    return None,data,'Additional assumption or obligation lacks support'

def compare(a,b):
    if any(d.get('basis','unconfirmed')=='unconfirmed' for d in (a,b)):
        return None,'Premise lacks source evidence'
    return a['claim']!=b['claim'],'Compare normalized premises, necessity, effect and polarity'

