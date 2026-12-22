"""Extract claims, without licensing them. Offsets are half-open source coordinates."""
import re
from itertools import product

LINK = re.compile(
    r'\b(?:coordinates?|connects?|joins?|links?|attaches?\s+to|attached\s+to|'
    r'modif(?:ies|y)|is adjoined[^,;()]*?\bto|coordinated (?:NP|VP) is|'
    r'is (?:the )?(?:subject|object) of)\b|连接|附着到|修饰', re.I)
ORD = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, '第一': 1, '第二': 2}


def extract_relations(doc, text, conflict, syntax):
    from .syntactic_evidence import QUOTES, map_source, coordinates
    body = re.split(r'(?:^|[.;\n。])\s*(?:meaning|paraphrase|语义转述)\s*[:：]', text, 1, re.I)[0]
    mentions = [(m.start(), m.end(), next(g for g in m.groups() if g)) for m in QUOTES.finditer(body)]
    masked = QUOTES.sub(lambda m: ' ' * len(m[0]), body)
    links = [match for match in LINK.finditer(masked)
             if not (match[0]=='修饰' and re.match(r'\s*[）)]',masked[match.end():]))]
    nodes = syntax.get('constituents', [])
    results = []
    last_part = None

    def spans(value):
        return map_source(doc, value) if value else []

    def mark(s):
        return dict(coordinates(s), text=s.text, head=s.root.i, pos=s.root.pos_,
                    dependency=s.root.dep_, governor=s.root.head.i,
                    labels=[label for n in nodes if n['span'] == coordinates(s) for label in n['labels']])

    def add(kind, names, claims, choices, function, level, excerpt, alternative=False):
        unique = {tuple((s.start, s.end) for s in group): group for group in choices}
        group = next(iter(unique.values())) if len(unique) == 1 else ()
        coords = [mark(s) for s in group]
        # Retain all competing alignments with tree and dependency support.
        # A preferred tree alone cannot suppress a claimed alternative.
        competing = [[mark(s) for s in candidate] for candidate in unique.values()] if not group else []
        args = dict(zip(names, coords))
        status = 'complete' if group else 'partial' if any(spans(x) for x in claims) else 'unresolved'
        if group and kind == 'coordination':
            left, cc, right = group
            args['scope'] = mark(doc[left.start:right.end])
            if not level:
                level = 'clause' if all(any(t.pos_ in ('VERB','AUX') for t in part)
                                        for part in (left, right)) else 'NP' if all(
                    part.root.pos_ in ('NOUN','PROPN','PRON') for part in (left,right)) else 'phrase'
            if not function:
                function = level + ' coordination'
        elif group:
            part, target = group
            tag = part[0].tag_
            if tag in ('VBN','VBG'):
                kind = 'modification'
                args['participle'] = tag
            shape = tag if tag in ('VBN','VBG') else 'PP' if part[0].pos_ == 'ADP' else part.root.pos_
            parent = 'VP' if target.root.pos_ in ('VERB','AUX') else 'NP' if target.root.pos_ in (
                'PROPN','NOUN','PRON') else target.root.pos_
            level = shape + ' → ' + parent
            args.update(direction='post' if part.start >= target.end else 'pre' if part.end <= target.start else 'overlap',
                        preferred_edge=part.root.head == target.root,
                        preferred_parent_labels=[label for n in nodes if coordinates(part) in n.get('children', [])
                                                 for label in n['labels']])
        args['level'] = level
        if group:
            signature = (kind, tuple(unique), level, function if kind == 'coordination' else '')
            for prev in results:
                if prev.get('_signature') == signature:
                    prev['evidence'].append(excerpt)
                    return
        else:
            signature = None
        results.append(dict(relation_id='R'+str(len(results)+1), relation_type=kind,
                            constituents=[s.text for s in group] or claims, relation_arguments=args,
                            syntactic_function=function, hierarchy=[], source_spans=coords,
                            alignment_status='unique' if group else 'ambiguous' if len(unique)>1 else 'unresolved',
                            alternatives=competing,
                            candidate_spans=[[mark(s) for s in spans(x)] for x in claims] if not group else [],
                            extraction_status=status, evidence=[excerpt], alternative=alternative,
                            _signature=signature))

    for n, link in enumerate(links):
        start = links[n-1].end() if n else 0
        stop = links[n+1].start() if n+1 < len(links) else len(body)
        before = [q for q in mentions if start <= q[0] and q[1] <= link.start()]
        after = [q for q in mentions if link.end() <= q[0] < stop]
        cue = link[0].lower()
        excerpt = body[before[-1][0] if before else link.start():stop].strip()
        tail = masked[link.end():stop]
        prior = before[-1][2] if before else ''
        if re.match(r'coord|connect|join|link|连接', cue):
            level = 'clause' if re.search(r'\bclause\b', tail.split(';')[0], re.I) else ''
            role = re.search(r'\b(subject|object)\s+NP', tail, re.I)
            function = role[1].lower() if role else ''
            if cue.startswith('coordinated'):
                left, right = ([q[2] for q in after]+['',''])[:2]
                cc = ''
                level = cue.split()[1].upper()
            elif len(prior.split()) > 1 and spans(prior) and spans(prior)[0][0].pos_ == 'CCONJ':
                cc, right = prior.split(None,1)
                left = after[0][2] if after else ''
                if len(after)>1 and re.search(r'\b(?:inside|level of)\b', body[after[0][1]:after[1][0]], re.I):
                    parent = after[1][2]
                    function = parent.split()[0] if parent else ''
            else:
                cc = prior
                left, right = ([q[2] for q in after]+['',''])[:2]
            bare = re.search(r'\b(first|second|third|fourth)\s+(and|or)\s*$', masked[start:link.start()], re.I)
            if bare:
                cc = bare[2]
            possible = spans(cc) if cc else [doc[t.i:t.i+1] for t in doc if t.pos_=='CCONJ']
            ordinal = re.search(r'(first|second|third|fourth|第一|第二)(?:个)?\s*$',
                                masked[start:before[-1][0]], re.I) if before and cc else None
            ordinal = bare or ordinal
            if ordinal:
                idx = ORD[ordinal[1].lower()]-1
                possible = possible[idx:idx+1]
            candidates = [(l,c,r) for l,c,r in product(spans(left),possible,spans(right))
                          if l.end==c.start and c.end==r.start and c.root.pos_=='CCONJ']
            add('coordination', ('left','coordinator','right'), [left,cc,right], candidates,
                function, level, excerpt)
            continue
        alternate = 'adjoined' in cue
        part = last_part if alternate and last_part else prior
        last_part = part
        # A bare ordinal description may be restated immediately with an explicit target.
        if after and ',' in masked[link.end():after[0][0]] and after[0][2]==part and n+1<len(links):
            continue
        target = after[0][2] if after and not re.search(r'[;,]',masked[link.end():after[0][0]]) else ''
        targets = [target]
        for prev, nxt in zip(after,after[1:]):
            if not re.fullmatch(r'\s*(?:or|或)\s*',body[prev[1]:nxt[0]],re.I):
                break
            targets.append(nxt[2])
        fn = re.search(r'(?:\bas\s+(?:an? )?)?((?:adverbial/instrumental |postmodifying |locative )?'
                       r'(?:postmodifier|modifier|complement|locative|subject|object))\b', cue+' '+tail,re.I)
        for pos, name in enumerate(targets):
            kind = 'other' if cue.startswith('is ') and not alternate else 'attachment'
            add(kind, ('constituent','target'), [part,name], product(spans(part),spans(name)),
                fn[1].lower() if fn else 'modifier', '', excerpt, alternate or pos>0)

    # Preserve a compact quoted coordination used by the legacy Chinese prompt.
    if not results and '并列' in body and len(mentions) >= 2:
        edge, left = mentions[0][2], mentions[1][2]
        parts = edge.split(None, 1)
        if len(parts)==2:
            cc, right = parts
            choices = [(l,c,r) for l,c,r in product(spans(left),spans(cc),spans(right))
                       if l.end==c.start and c.end==r.start and c.root.pos_=='CCONJ']
            add('coordination', ('left','coordinator','right'), [left,cc,right], choices, '', '', body)
    if not results and body.strip():
        add('other', (), [q[2] for q in mentions], [], '', '', body)
    for row in results:
        row.pop('_signature')
        args = row['relation_arguments']
        if row['relation_type']=='coordination' and args.get('scope'):
            function = row['syntactic_function']
            scope = args['scope']
            governors = [s for s in spans(function) if s.end <= scope['token_start']]
            if len(governors)==1 and function not in ('subject','object'):
                args['governor'] = mark(governors[0])
                row['syntactic_function'] = ('object of preposition' if governors[0].root.pos_=='ADP'
                                             else 'object of verb')
        intervals = row['source_spans']
        if not intervals:
            continue
        lo, hi = min(x['char_start'] for x in intervals), max(x['char_end'] for x in intervals)
        for other in results:
            if other is row:
                continue
            for role in ('left','right','constituent','target'):
                outer = other['relation_arguments'].get(role)
                if outer and outer['char_start']<=lo and hi<=outer['char_end'] and not (
                        row['alternative'] or other['alternative']):
                    row['hierarchy'].append(dict(parent=other['relation_id'],role=role))
    def identity(row):
        args = row['relation_arguments']
        return (row['relation_type'], tuple((s['char_start'],s['char_end']) for s in row['source_spans']),
                args['level'],row['syntactic_function'] if row['relation_type']=='coordination' else '',
                args.get('governor',{}).get('char_start',-1))
    ids = {x['relation_id']:identity(x) for x in results}
    key = sorted((identity(x),tuple(sorted((ids[y['parent']],y['role']) for y in x['hierarchy'])))
                 for x in results if x['extraction_status']=='complete')
    kinds = {x['relation_type'] for x in results if x['source_spans']}
    hint = 'coordination' if re.search('coordination|并列',conflict or '',re.I) else 'attachment'
    if re.search('attachment|附着',conflict or '',re.I) and 'attachment' in kinds:
        hint = 'attachment'
    primary = hint if hint in kinds else next(iter(kinds)) if len(kinds)==1 else 'unresolved'
    return dict(relations=results,primary_relation=primary,conflict_hint=conflict,
                extraction_status='complete' if key and len(key)==len(results) else
                'partial' if any(x['extraction_status']!='unresolved' for x in results) else 'unresolved',
                structure_key=key or None)

