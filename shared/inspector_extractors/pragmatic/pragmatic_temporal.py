"""Simple event precedence, clock schedules and relative deadlines."""
import re

def parse(text):
    s = ' '.join(text.lower().strip().rstrip('.').split())
    guard = None
    if s.startswith('if '):
        condition,sep,s = s.partition(', ')
        if not sep:
            return None
        guard=condition[3:]
    # One simple clause. Unsupported modifiers must not disappear.
    m = re.fullmatch(r'(.+?) within (\d+) (seconds?|minutes?|hours?|days?) (after|before) (.+)', s)
    if m:
        action, amount, unit, direction, event = m.groups()
        seconds = int(amount)*dict(second=1,minute=60,hour=3600,day=86400)[unit.rstrip('s')]
        return dict(guard=guard,action=action,kind='deadline',direction=direction,anchor=event,value=seconds)
    m = re.fullmatch(r'(.+) at ([01]?\d|2[0-3]):([0-5]\d)', s)
    if m:
        return dict(guard=guard,action=m[1],kind='clock',value=int(m[2])*60+int(m[3]))
    m = re.fullmatch(r'(.+?) (before|after) (.+)',s)
    if m and not re.search(r'\b(before|after|within|unless|if|not)\b',m[1]+' '+m[3]):
        return dict(guard=guard,action=m[1],kind='order',direction=m[2],anchor=m[3])
    return None

def inspect(source,text):
    original,claim = parse(source),parse(text)
    evidence = dict(source=original,claim=claim)
    if not original or not claim or original['kind']!=claim['kind']:
        return None,evidence,'Time relation not fully parsed'
    guard=claim['guard']
    if guard!=original['guard']:
        if not guard or not original['guard'] or guard not in original['guard'].split(' or '):
            return None,evidence,'Unanchored time condition'
    actions = original['action'].split(' and ')
    focus = claim['action']
    anchor = claim.get('anchor')
    event = original.get('anchor')
    flip = original['kind']=='order' and focus==event and anchor==original['action']
    if flip:
        focus,anchor = anchor,focus
    if focus!=original['action'] and focus not in actions:
        return None,evidence,'Unanchored event'
    if event and anchor not in event.split(' or '+original['direction']+' '):
        return None,evidence,'Unanchored boundary event'
    direction = claim.get('direction')
    if flip:
        direction = 'before' if direction=='after' else 'after'
    evidence['relation'] = [guard,original['kind'],sorted(focus.split(' and ')),direction,anchor,claim.get('value')]
    if guard!=original['guard']:
        return None,evidence,'Partial event condition'
    if len(actions)>1:
        return None,evidence,'Attachment to one or all coordinated events is unresolved'
    if direction!=original.get('direction') or claim.get('value')!=original.get('value'):
        return False,evidence,'Reversed order or changed explicit time bound'
    return True,evidence,'Source events and time boundary align'

def compare(a,b):
    if not a.get('relation') or not b.get('relation'):
        return None,'Missing temporal witness'
    return a['relation']!=b['relation'],'Compare scope, ordering, clock point, deadline seconds and start event'

