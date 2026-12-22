"""Semantic structure observations. No unit is declared necessary here."""
import json
import re
from pathlib import Path

RULES=json.loads(Path(__file__).with_name('semantic_rules.yaml').read_text(encoding='utf-8-sig'))
RELATIONS={'amod':'adjectival_modifier','advmod':'adverbial_modifier','det':'determiner_head',
           'quantmod':'quantifier_head','nummod':'quantity_head','prep':'pp_attachment','pobj':'pp_object',
           'nsubj':'subject','nsubjpass':'subject','dobj':'argument','obj':'argument','neg':'negation_scope',
           'conj':'coordination','cc':'coordination','advcl':'clausal_relation','mark':'clause_marker',
           'npadvmod':'temporal_or_adverbial','compound':'nominal_modifier','acl':'nominal_clause'}
def inspect(text,tokens):
    units=[]; links=[]; token_units={}
    def add(a,b,kind,relation=None,related=(),confidence='structural_hypothesis'):
        assert 0<=a<b<=len(text)
        uid=f'U{len(units)+1}'
        units.append(dict(candidate_unit_id=uid,text=text[a:b],char_start=a,char_end=b,semantic_type=kind,
                          structural_relation=relation,related_unit_ids=list(related),evidence=[text[a:b]],
                          confidence=confidence,inspector_status='detected'))
        return uid
    for kind,phrases in RULES.items():
        for phrase in phrases:
            pattern=re.escape(phrase).replace(r'\ ',r'\s+')
            pattern=(r'' if kind=='negation' and "'" in phrase or '’' in phrase else r'(?<!\w)')+pattern+r'(?!\w)'
            for m in re.finditer(pattern,text,re.I):
                add(*m.span(),kind,confidence='literal_cue')
    for t in tokens:
        token_units[t['index']]=add(t['start'],t['end'],'event' if t['pos']=='VERB' else 'structural_token')
    by={t['index']:t for t in tokens}
    for t in tokens:
        head=by.get(t['head'])
        relation=RELATIONS.get(t['dependency'])
        if relation and head and head!=t:
            links.append(dict(source=token_units[t['index']],target=token_units[head['index']],relation=relation,
                              evidence=[t['text'],head['text']],source_token=t['index'],target_token=head['index']))
            unit=next(u for u in units if u['candidate_unit_id']==token_units[t['index']])
            unit.update(structural_relation=relation,related_unit_ids=[token_units[head['index']]])
            if t['dependency'] in {'amod','det','quantmod','nummod','compound'} and head['pos'] in {'NOUN','PROPN'}:
                add(min(t['start'],head['start']),max(t['end'],head['end']),'nominal_phrase',relation,[unit['candidate_unit_id'],token_units[head['index']]])
            if t['dependency']=='advmod' and head['pos']=='VERB' and t['end']<=head['start'] and not text[t['end']:head['start']].strip():
                add(t['start'],head['end'],'event_modifier_phrase',relation,[unit['candidate_unit_id'],token_units[head['index']]])
    for unit in units:
        if unit['confidence']!='literal_cue':continue
        covered=[t for t in tokens if unit['char_start']<t['end'] and t['start']<unit['char_end']]
        unit['related_unit_ids']=[token_units[t['index']] for t in covered]
        unit['structural_relation']='cue_token_alignment'
    return dict(units=units,relations=links)
