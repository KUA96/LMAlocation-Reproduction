"""Truth tables for bounded, explicit if clauses. Never evaluate input code."""
import re
from itertools import product

def expression(s):
    tokens = re.split(r'(\(|\)|\band\b|\bor\b)',s)
    tokens = [x.strip() for x in tokens if x.strip()]
    ops,values=[],[]
    mixed=False
    levels=[set()]
    def reduce_once():
        right=values.pop()
        values.append((ops.pop(),values.pop(),right))
    atoms=set()
    need=True
    for t in tokens:
        if t=='(' and need:
            ops.append(t)
            levels.append(set())

        elif t==')' and not need:
            while ops[-1]!='(':
                reduce_once()
            ops.pop()
            mixed |= len(levels.pop())>1
        elif t in ('and','or') and not need:
            levels[-1].add(t)
            while ops and ops[-1]!='(':
                reduce_once()
            ops.append(t)
            need=True
        elif need and t not in ('and','or') and re.fullmatch(r'[\w -]+',t):
            atoms.add(t)
            values.append(t)
            need=False
        else:
            raise ValueError
    if len(levels)!=1 or need or len(atoms)>7:
        raise ValueError
    while ops:
        reduce_once()
    return values[0],atoms,mixed or len(levels[0])>1

def truth(tree,env):
    if isinstance(tree,str):
        return env[tree]
    op,l,r=tree
    return (truth(l,env) and truth(r,env)) if op=='and' else (truth(l,env) or truth(r,env))

def parse(text):
    rules={}
    atoms=set()
    uncertain=False
    for clause in text.lower().strip().rstrip('.').split('. '):
        m=re.fullmatch(r'if (.+?), (.+)',clause)
        if m:
            tree,names,mixed=expression(m[1])
            atoms.update(names)
            actions=m[2].split(' and ')
            uncertain |= mixed
        elif clause.startswith('always '):
            tree=None
            actions=[clause[7:]]
        else:
            raise ValueError
        for action in actions:
            if not re.fullmatch(r'[\w -]+',action) or action in rules:
                raise ValueError
            rules[action]=tree
    if len(atoms)>7 or not atoms:
        raise ValueError
    return rules,sorted(atoms),uncertain

def inspect(source,text):
    try:
        orig,names,mixed=parse(source)
        claim,other,ambiguous=parse(text)
    except (IndexError,ValueError):
        return None,{},'Incomplete condition or result'
    evidence=dict(atoms=names,source=orig,claim=claim)
    if ambiguous or names!=other or sorted(orig)!=sorted(claim):
        return None,evidence,'Unconfirmed atoms, grouping or action coverage'
    def table(rules):
        return [[action for action in sorted(rules)
                 if rules[action] is None or truth(rules[action],dict(zip(names,bits)))]
                for bits in product([False,True],repeat=len(names))]
    evidence['table']=table(claim)
    # Do not assign precedence to unmarked mixed connectives.
    if mixed or (len(orig)>1 and len(set(orig.values()))==1):
        return None,evidence,'Unresolved grouping or coordinated result scope'
    evidence['expected']=table(orig)
    return table(orig)==table(claim),evidence,'Compare complete condition-to-action mappings'

def compare(a,b):
    if 'table' not in a or 'table' not in b or a['atoms']!=b['atoms']:
        return None,'No common complete trigger table'
    for i,(x,y) in enumerate(zip(a['table'],b['table'])):
        if x!=y:
            env=dict(zip(a['atoms'],format(i,'0%db'%len(a['atoms']))))
            return True,f'Trigger {env} gives {x} versus {y}'
    return False,'Same actions for every trigger assignment'

