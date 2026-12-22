"""Source-aligned claim graph for the syntactic Inspector only."""
import re
from . import syntactic_evidence as syn
from .relations import extract_relations
from .pd import plausible_if, distinct_if

S,C,U = 'supported','contradicted','unknown'

def segment(doc,x):
    return doc[x['token_start']:x['token_end']]

def mark(s):
    return dict(syn.coordinates(s),text=s.text)

def simple_clause(span):
    # Local reconstruction only for a bounded active S V O pattern.
    verbs=[t for t in span if t.tag_ in ('VBD','VBZ','VBP')]
    if len(verbs)!=1:return
    v=verbs[0]
    def nominal(s):
        if not s or s[-1].pos_ not in syn.NOMINAL:return
        if any(t.pos_ not in syn.NOMINAL|{'DET','ADJ','CCONJ'} for t in s):return
        return [t.i for t in s if t.pos_ in syn.NOMINAL and t.dep_!='compound']
    left,right=nominal(span.doc[span.start:v.i]),nominal(span.doc[v.i+1:span.end])
    if left and right:return dict(event=v.i,subjects=left,objects=right)

def inspect_edge(doc,row,syntax,text):
    args=row['relation_arguments']
    spans=[segment(doc,x) for x in row['source_spans']]
    row.update(source_span=None,target_span=None,target_head=None,semantic_interpretation=None,
               evidence_source=['Agent claim'],status=U,parser_evidence={},level=args.get('level'))
    if not spans:
        row['reason']='Missing or nonunique span'
        return
    nodes=syntax.get('constituents',[])
    part,target=spans[0],spans[-1]
    row.update(source_span=mark(part),target_span=mark(target),target_head=target.root.text)
    def accept(kind,anchor,values,basis):
        row.update(status=S,reason=basis,semantic_interpretation=dict(kind=kind,anchor=anchor,values=values))
        row['evidence_source'].append(basis)
    if len(spans)==3:
        left,cc,right=spans
        direct=right.root.dep_=='conj' and right.root.head==left.root
        group=segment(doc,args['scope'])
        tree=[x['labels'] for x in nodes if x['span']==syn.coordinates(group)]
        row['parser_evidence']=dict(dependency_conjunction=direct,tree_group=tree)
        row['reason']='No verified coordination frame'
        if args['level']=='clause':
            roles=[simple_clause(z) for z in (left,right)]
            if all(roles):
                accept('events',cc.start,roles,'two finite subject-verb-object frames')
            return
        if left.root.pos_ not in syn.NOMINAL or right.root.pos_ not in syn.NOMINAL:return
        governor=left.root.head
        if args.get('governor') and governor.i!=args['governor']['head']:return
        function=row['syntactic_function']
        if function in ('subject','object'):
            return  # resolve against an enclosing clause in the second pass
        # Flat NP coordination or NP containing an embedded of-complement.
        embedded=any(t.lower_=='of' and t.head==left.root and right.root.head.head==t for t in left)
        if (direct or embedded) and governor.pos_ in {'VERB','ADP'} and left.root.dep_ in ('dobj','obj','pobj'):
            accept('selection',cc.start,[governor.i,left.root.i,right.root.i],
                   'parallel nominal arguments under a verb or preposition')
        return
    if part.end>target.start and target.end>part.start:
        row['reason']='Overlapping modifier and target'
        return
    head=target.root
    parents=[n for n in nodes if syn.coordinates(part) in n['children']]
    tree_heads=[]
    for n in parents:
        for child in n['children']:
            if child['token_end']<=part.start:
                t=segment(doc,child).root
                if ('VP' in n['labels'] and t.pos_ in syn.VERBAL or
                    'NP' in n['labels'] and t.pos_ in syn.NOMINAL):tree_heads.append(t.i)
    dep=part.root.head
    row['parser_evidence']=dict(spacy_head=dep.i,benepar_heads=tree_heads,
        parent_labels=[n['labels'] for n in parents],disagreement=bool(tree_heads and dep.i not in tree_heads))
    row['reason']='No corroborating attachment evidence'
    anchor=[part.start,part.end]
    if part[0].tag_ in ('VBN','VBG') and head.pos_ in syn.NOMINAL:
        if part[0].tag_=='VBN' and part.root.dep_=='acl' and part.start>=target.end and (
                head==dep or head.i in tree_heads):
            agents=[z.i for t in part if t.dep_=='agent' for z in t.children if z.dep_=='pobj']
            accept('passive_patient',anchor,[head.i,agents],'passive participle and aligned NP parent')
        return
    if part[0].pos_!='ADP' or part.root!=part[0] or not any(
            t.dep_=='pobj' and t.head==part[0] for t in part):return
    if part[0].lower_=='of' and head==dep and head.pos_ in syn.NOMINAL:
        accept('complement',anchor,[head.i],'of complement and noun governor')
        return
    if part[0].lower_ in ('in','at','near','inside','outside') and target.end==part.start:
        members=[t.i for t in target if t.pos_ in syn.NOMINAL and (t==head or t.dep_=='conj' and t.head==head)]
        if head.pos_ in syn.NOMINAL and dep.i in members and (
                len(members)==1 and head==dep or len(members)==2 and
                sum(t.dep_=='cc' for t in target)==1 and not any(t.pos_ in syn.VERBAL|{'ADP'} for t in target)):
            accept('location',anchor,members,'adjacent nominal or coordinated NP with final locative')
            return
        if head.pos_=='VERB' and head.i in tree_heads:
            accept('event_location',anchor,[head.i],'VP parent with locative child')
            return
    probe=dict(constituent=part.text,attachment_target=target.text)
    decision,_,_,notes=syn.check_attachment(doc,probe,syntax)
    row['attachment_witness']=probe
    if decision is True:
        kind=probe.get('interpretation_relation')
        if part[0].lower_=='with':
            tool=re.search(r'instrumental|using|工具|使用',text,re.I)
            prop=re.search(r'associated with|property of|带有|名词后置',text,re.I)
            if head.pos_=='VERB' and tool:kind='instrument'
            if head.pos_ in syn.NOMINAL and prop:kind='property'
        accept(kind or 'modifier',anchor,[head.i],notes[0])
    elif head==dep and part.root.dep_=='prep' and head.pos_ in syn.NOMINAL and part.start==target.end:
        accept('property' if part[0].lower_=='with' and re.search('带有|名词后置|associated with',text) else 'modifier',
               anchor,[head.i],'direct nominal PP edge with adjacent complement')

def resolve_nested(doc,edges):
    for edge in edges:
        if edge['syntactic_function'] not in ('subject','object'):continue
        for h in edge['hierarchy']:
            parent=next(x for x in edges if x['relation_id']==h['parent'])
            sem=parent['semantic_interpretation']
            if not sem or sem['kind']!='events':continue
            role=edge['syntactic_function']+'s'
            event=sem['values'][int(h['role']=='right')]
            ids=[x['head'] for x in edge['source_spans'][::2]]
            if event[role]==ids:
                edge.update(status=S,reason='conjuncts fill the same local argument slot',
                    semantic_interpretation=dict(kind=role,anchor=event['event'],values=ids))
                edge['evidence_source'].append('enclosing SVO frame')


ROLES={'主语':'subject','宾语':'object','施事':'agent','受事':'patient'}
def role_checks(doc,text):
    plain=re.sub(r'["“”‘’]', '', text)
    word=r'([A-Za-z][\w-]*)'
    role=r'(主语|宾语|施事|受事|subject|object|agent|patient)'
    forms=[(r'以\s*'+word+r'\s*为\s*'+word+r'\s*的\s*'+role,(1,2,3)),
           (word+r'\s*(?:是|为)\s*'+word+r'\s*的\s*'+role,(1,2,3)),
           (word+r'\s+is\s+(?:the\s+)?'+role+r'\s+of\s+'+word,(1,3,2)),
           (r'(?:the\s+)?'+role+r'\s+of\s+'+word+r'\s+is\s+'+word,(3,2,1)),
           (word+r'\s*的\s*'+role+r'\s*是\s*'+word,(3,1,2))]
    for pattern,order in forms:
        for match in re.finditer(pattern,plain,re.I):
            noun,verb,claim=[match[k] for k in order]
            role_name=ROLES.get(claim,claim.lower())
            args,verbs=[syn.map_source(doc,t) for t in (noun,verb)]
            result=dict(claim=match[0],role=role_name,status=U)
            if len(args)==len(verbs)==1:
                n,v=args[0].root,verbs[0].root
                result.update(argument=mark(args[0]),predicate=mark(verbs[0]),dependency=n.dep_)
                if n.head==v and v.pos_=='VERB' and n.dep_ in ('nsubj','nsubjpass','dobj','obj'):
                    actual='subject' if n.dep_.startswith('nsubj') else 'object'
                    if role_name in ('subject','object'):
                        result['status']=S if actual==role_name else C
                    elif v.lemma_ in ('catch','carry','categorize','label','inspect','move','wash','paint','open','close','push') and (
                            actual=='object' or n.dep_=='nsubjpass' or any(t.dep_ in ('obj','dobj') for t in v.children)):
                        agent=n.dep_=='nsubj'
                        result['status']=S if agent==(role_name=='agent') else C
                if n.head.dep_=='agent' and n.head.head==v and role_name in ('agent','patient'):
                    result['status']=S if role_name=='agent' else C
            yield result

def restatement(doc,edges,body,index):
    """Verify a restricted passive or two-clause restatement by source spans."""
    summary=body[1].strip().rstrip('.') if len(body)>1 else ''
    if re.match(r'In path \d+,',summary,re.I):
        paths=re.findall(r'(?:^|;\s*)In path (\d+),\s*([^;]+)',summary,re.I)
        selected=[s for i,s in paths if int(i)==index]
        if len(selected)!=1:return
        summary=selected[0].rstrip('.')
    for e in edges:
        sem=e['semantic_interpretation']
        if not sem:continue
        if sem['kind']=='passive_patient' and len(edges)==1 and sem['values'][1]:
            patient=segment(doc,e['target_span'])
            part=segment(doc,e['source_span'])
            form='were' if patient.root.tag_ in ('NNS','NNPS') else 'was'
            pattern=r'(?:the )?'+re.escape(patient.text.removeprefix('the '))+' '+form+' '+re.escape(part.text)
            expansion=re.search(r',\s*indicating that (.+?)\.?\s*$',body[0],re.I)
            if expansion and re.fullmatch(pattern,expansion[1],re.I) and (
                    not summary or re.fullmatch(pattern,summary,re.I)):
                return 'passive agent and patient preserved'
        if sem['kind']=='events' and len(edges)==2 and len(sem['values'])==2:
            l,cc,r=e['constituents']
            if summary.casefold()==f'{l}, {cc} {r}'.casefold() and all(x['status']==S for x in edges):
                return 'punctuated clauses preserve both argument assignments'

def audit(doc,text,trigger,syntax,structure,sources,legacy,index):
    graph=extract_relations(doc,text,structure.get('structural_conflict_node'),syntax)
    edges=graph['relations']
    for row in edges:inspect_edge(doc,row,syntax,text)
    resolve_nested(doc,edges)
    roles=list(role_checks(doc,text))
    problems=[]
    absent=[q for q,sp in sources.items() if not sp and not re.search(
        r'(?<!\w)'+re.escape(q.strip())+r'(?!\w)',doc.text,re.I)]
    # Only explicit source citations or literal structural endpoints can refute.
    false_quotes=[q for q in absent if re.search(
        r'(?:原文|原句|verbatim|source text)[^。.;，,]{0,16}["“‘\x27]'+re.escape(q),text,re.I)
        or any(q in x['constituents'] for x in edges) and not re.search(r'[\u3400-\u9fff]',q)]
    anchors=syn.map_source(doc,trigger) if trigger else []
    aligned=bool(len(anchors)==1 and all(sources.values()) and edges and all(
        e['alignment_status']=='unique' for e in edges))
    linked=aligned and any(x['token_start']<anchors[0].end and anchors[0].start<x['token_end']
        for e in edges for x in e['source_spans'])
    anchor=C if false_quotes else S if linked else U
    compatibility=C if legacy is False else S if edges and all(e['status']==S for e in edges) else U
    if false_quotes:problems.append('Absent literal target: '+str(false_quotes))
    if anchor==U:problems.append('Unresolved trigger, quotation or endpoint')
    if compatibility!=S:problems.extend(e['reason'] for e in edges if e['status']!=S)
    if legacy is False:problems.append('Independent clause claim lacks a predicate')
    if any(e['alternative'] for e in edges) or re.search(r'也可|或者|亦可|或包含|or is adjoined',text,re.I):
        problems.append('Unresolved alternative paths in one candidate')
    if any(r['status']!=S for r in roles):problems.append('Role assertion not verified: '+str(roles))
    if not roles and re.search(r'施事|受事|主语是|宾语是|\b(?:agent|patient|subject|object) of\b',text,re.I):
        problems.append('Unresolved role assertion')
    if re.search(r'假设|额外|并且|另外|此外|同时|assum|also\b|additionally|must\b|necessarily|always\b|never\b|not\b|并非|不是|并不|不一定',text,re.I):
        problems.append('Extra, modal, or negative assertion requires separate verification')
    # Audit explanatory prose conservatively. Do not certify a restatement
    # merely because one attachment or one finite clause was recognized.
    body=re.split(r'(?:meaning|paraphrase|语义转述)\s*[:：]',text,1,flags=re.I)
    verified=restatement(doc,edges,body,index)
    graph['restatement']=verified
    if len(body)>1 and not verified:problems.append('Free meaning summary not fully verified')
    sem=[x['semantic_interpretation'] for x in edges if x['semantic_interpretation']]
    kinds={x['kind'] for x in sem}
    clauses=[t.strip() for t in re.split(r'[。.;；\n]',body[0]) if t.strip()]
    if len(clauses)>1 and not all(syn.ATTACH.search(x) or syn.CONNECT.search(x) for x in clauses):
        problems.append('Additional independent assertion')
    if re.search(r'表示|意味着|说明|indicating|,\s*so\b|implies|means\b|,\s*which\b|，|,\s+and\b',body[0],re.I):
        # Only bounded instrument/property restatements with an aligned
        # object and tool have a local witness. Keep open prose unresolved.
        gloss=re.split('[，,]',body[0],1)[-1].rstrip('。.')
        allowed=False
        if kinds & {'instrument','property'} and len(edges)==1:
            pp=segment(doc,edges[0]['source_span'])
            pred=segment(doc,edges[0]['target_span']).root
            if pred.pos_ in syn.NOMINAL:pred=pred.head
            obj=[t for t in pred.children if t.dep_ in ('dobj','obj')]
            tools=[t for t in pp if t.dep_=='pobj']
            # Small bilingual dependency lexicon, not a sentence lookup.
            lex={'categorize':'分类','label':'标注','inspect':'检查','outage':'停电','tag':'标签',
                 'administrator':'管理员','file':'文件','camera':'相机','code':'编码','discrete':'离散'}
            if obj and tools and all(t.lemma_ in lex for t in (pred,obj[0],tools[0])):
                act,patient,tool=[lex[t.lemma_] for t in (pred,obj[0],tools[0])]
                adj=''.join(lex.get(t.lemma_,'?') for t in tools[0].children if t.dep_=='amod')
                actor='|'.join(lex[t.lemma_] for t in doc if t.lemma_ in lex and t.dep_ in ('dative','nsubj'))
                if 'instrument' in kinds:
                    allowed=bool(re.fullmatch(act+'时使用'+tool,gloss) or actor and re.fullmatch(
                        '表示(?:'+actor+')使用'+adj+tool+'来对'+patient+'进行'+act+'（工具/方式修饰）',gloss))
                else:
                    allowed=bool(re.fullmatch('表示对“带有'+adj+tool+'的'+patient+'”进行'+act+'（名词后置修饰）',gloss))
        if not allowed and not verified:problems.append('Unverified semantic expansion')
    if not verified and re.search(r'\b(?:because|unless|although|while|and then|despite|but|therefore)\b|还要|而且|并要求',text,re.I):
        problems.append('Unverified connecting or scope claim')
    if re.search(r'\b(?:instrumental|工具)\b',text,re.I) and kinds=={'property'}:
        problems.append('Modifier and instrument claims diverge')
    if re.search(r'\b(?:and|plus|which|implying|requiring|meaning)\b[^"“”]*$',body[0].rstrip(' .'),re.I) and not verified:
        problems.append('Possible unaccounted assertion after a relation')
    if any(x.get('status')==C for x in roles):whole=C
    elif problems or not sem:whole=U
    else:whole=S
    verdict=plausible_if(anchor==S,compatibility==S,whole==S,
        refuted=C in (anchor,compatibility,whole),unresolved=U in (anchor,compatibility,whole))
    graph.update(checks=dict(anchor=anchor,compatibility=compatibility,whole=whole),
        role_claims=roles,problems=problems,unresolved_alternatives=bool(any(x['alternative'] for x in edges) or re.search(r'也可|或者|亦可|或包含|or is adjoined',text,re.I)),
        trigger=[mark(x) for x in anchors],claims=clauses)
    structure['graph']=graph
    return verdict,problems or ['All aligned structural and bounded interpretation checks passed.']

def contrast(a,b):
    graphs=[x['graph'] for x in (a,b)]
    def describe(g):
        return [x['semantic_interpretation'] for x in g['relations'] if x['semantic_interpretation']]
    x,y=map(describe,graphs)
    structural=[g['structure_key'] for g in graphs]
    checks=dict(paths=structural,semantics=[x,y],structure_changed=structural[0]!=structural[1] if all(structural) else None)
    def done(flag,why):
        checks.update(reason=why,semantic_state=syn.DIMENSION_STATES[flag])
        return distinct_if(flag is not None,True,flag is True,flag is False),checks
    if any(not g['trigger'] or len(g['trigger'])!=1 or g['unresolved_alternatives'] for g in graphs):
        return done(None,'Trigger or alternative scope unresolved')
    trigger=graphs[0]['trigger'][0]
    def relevant(edge):
        return any(s['token_start']<trigger['token_end'] and trigger['token_start']<s['token_end'] for s in edge['source_spans'])
    for l in graphs[0]['relations']:
        for r in graphs[1]['relations']:
            if not relevant(l) or not relevant(r):continue
            u,v=l['semantic_interpretation'],r['semantic_interpretation']
            if not u or not v:continue
            pair={u['kind'],v['kind']}
            if u['kind']==v['kind']=='events' and [t['event'] for t in u['values']]==[t['event'] for t in v['values']] and u!=v:
                return done(True,'A participant moves between two event argument slots')
            if u['anchor']!=v['anchor']:continue
            if pair in ({'instrument','property'},{'perception_event_instrument','observed_object_has_or_carries_instrument'}):
                return done(True,'An event instrument and a participant modifier have different bearers')
            if u['kind']==v['kind'] and u['kind'] in ('selection','location','passive_patient') and u['values'][0]!=v['values'][0]:
                return done(True,'Different governor, patient or location bearer: '+u['kind'])
            if pair=={'location'} and set(u['values'])!=set(v['values']):
                return done(True,'Different sets of entities receive the location modifier')
    if x and x==y and all(len(g['relations'])==len(x) and not g['problems'] for g in graphs) and all(
        t['kind'] in ('instrument','property','location','perception_event_instrument','observed_object_has_or_carries_instrument') for t in x):
        return done(False,'Same source modifier, role, bearer and verified scope')
    return done(None,'No complete semantic contrast or equivalence witness')
