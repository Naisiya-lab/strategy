"""Question-derived delivery contracts and checks against fallible recognized tables.

No dataset labels, references, scoring imports, or semantic answer rewriting.
"""
import ast
import json
import re
from html import unescape
from .wire_json import DECODER, _object_spans
from table_tools.html_grid import build_index
from .answer_text import normalize_structured_text


def literals(text):
    values=[]
    for a,b in _object_spans(text):
        raw=text[a:b]
        try: value=DECODER.decode(raw)
        except ValueError:
            try:
                tree=ast.parse(raw,mode='eval')
                for node in ast.walk(tree):
                    if isinstance(node,ast.Dict):
                        keys=[ast.literal_eval(k) for k in node.keys]
                        if len(keys)!=len(set(keys)):raise ValueError('Duplicate keys')
                value=ast.literal_eval(tree)
            except (ValueError,SyntaxError,TypeError):continue
        values.append(value)
    return values


def records(values):
    for value in values:
        if isinstance(value,dict):
            yield value
            yield from records(value.values())
        elif isinstance(value,(list,tuple)):yield from records(value)


def contract(question):
    match=re.search(r'''["']answer["']\s*:\s*(\[|["'])''',question)
    return {'answer_type':('list' if match[1]=='[' else 'string') if match else None,
            'json_requested':bool(re.search(r'\bjson\b',question,re.I)),
            'full_table':bool(re.search(r'(?:transcrib|transcription|convert|reconstruct).*?(?:table|html|markdown|latex)|(?:entire|whole|complete) table',question,re.I|re.S)),
            'all_merges':bool(re.search(r'all\b.*?merged|(?:find|identify|detect|list).*?merged cells',question,re.I|re.S)),
            'coordinate_base':0 if re.search(r'0[- ]based|zero[- ]based',question,re.I) else 1}


def deliver(question,candidate):
    answer=candidate.get('answer','');original=answer;errors=[];repairs=[]
    answer,representation_repairs=normalize_structured_text(answer)
    repairs.extend(representation_repairs)
    spec=contract(question);values=literals(answer)
    if not answer.strip():errors.append('Empty final answer')
    if spec['answer_type']:
        fields=[v['answer'] for v in values if isinstance(v,dict) and 'answer' in v]
        if not fields:errors.append('Missing readable final answer object')
        elif any(v!=fields[0] for v in fields):errors.append('Conflicting final answer objects')
        else:
            value=fields[0]
            if isinstance(value,str):
                match=re.search(r'\bfinal answer\s*(?:is|:)?\s*(\{.*\})[.\s]*$',value.replace('\\"','"'),re.I|re.S)
                if match:
                    nested=[v['answer'] for v in literals(match[1]) if isinstance(v,dict) and 'answer' in v]
                    if len(nested)==1:
                        value=nested[0];repairs.append('extract_explicit_terminal_answer')
            if spec['answer_type']=='list' and (not isinstance(value,list) or any(not isinstance(v,str) for v in value)):
                errors.append('Original question requires an answer list of strings')
            if spec['answer_type']=='string' and not isinstance(value,str):errors.append('Original question requires an answer string')
            if isinstance(value,str) and (re.search(r'''\{\s*["']answer["']\s*:''',value) or '\\"answer\\"' in value):
                errors.append('Nested answer or explanation remains inside the final answer field')
            if not errors and repairs:answer=json.dumps({'answer':value},ensure_ascii=False)
    elif spec['json_requested'] and not values:
        errors.append('Original question requests JSON but no complete object or array is readable')
    if not spec['answer_type']:
        keys=set(re.findall(r'''["']([a-z_\-]+)["']\s*:''',question))
        for required in ({'row_id','column_id','cell_value'},{'value','location'}, {'cell_list'}):
            if required<=keys and not any(required<=r.keys() for r in records(values)):
                errors.append('Missing requested record fields: '+', '.join(sorted(required)))
    return dict(candidate,answer=answer), {'contract':spec,'errors':errors,'repairs':repairs,
        'original_answer':original,'changed':answer!=original,'status':'invalid' if errors else 'valid',
        'scope':'delivery_only; semantic correctness not established'}


def cell_text(value):
    return ' '.join(unescape(re.sub('<[^>]*>',' ',str(value))).split())


def axis_representation(question, default='logical'):
    """Indexed lists align with logical positions unless the user requests anchors."""
    logical=bool(re.search(r'logical (?:grid|cell)|expand.*?merged|repeat.*?merged',question,re.I))
    physical=bool(re.search(r'physical (?:cells?|anchors?)|merged cells?.{0,35}(?:only once|once only)|each merged cell.{0,20}once|合并(?:单元)?格.{0,12}(?:一次|不重复)',question,re.I))
    return 'ambiguous' if logical and physical else 'physical' if physical else 'logical' if logical else default


def _structure_checks(question,answer,understanding):
    report={'scope':'recognized_table_consistency_not_visual_truth','checks':[], 'issues':[], 'uncertainties':[]}
    def issue(kind,location,observation,conflict):
        report['issues'].append({'kind':kind,'location':location,'observation':observation,'conflict':conflict,'source_stage':'unknown'})
    try:tables,_=build_index(understanding)
    except (ValueError,KeyError,TypeError):
        report['uncertainties'].append('Recognized grid unavailable; compare original image');return report
    if len(tables)!=1:
        report['uncertainties'].append('Multiple tables: output table identity must be established by checker');return report
    tid,t=next(iter(tables.items()));spec=contract(question);base=spec['coordinate_base'];shift=1-base
    rows=list(records(literals(answer)))
    def point(v):
        if isinstance(v,str):
            try:v=ast.literal_eval(v)
            except (ValueError,SyntaxError):return None
        if isinstance(v,(list,tuple)):
            v=[int(n) if isinstance(n,str) and re.fullmatch(r'[0-9]+',n) else n for n in v]
        return tuple(n+shift for n in v) if isinstance(v,(list,tuple)) and len(v)==2 and all(type(n)is int and n>=base for n in v) else None
    for r in rows:
        if 'cell_list' in r and ('row_id' in r or 'column_id' in r):
            axis='row' if 'row_id' in r else 'column';n=r[axis+'_id']
            if isinstance(n,str) and re.fullmatch(r'[0-9]+',n):n=int(n)
            report['checks'].append('ordered_axis_cells')
            if type(n)is not int or not base<=n<(t.rows if axis=='row' else t.columns)+base:
                issue('axis_bounds',tid,'Axis IDs must refer to an existing source position',str(r));continue
            n+=shift;positions=[(n,c) for c in range(1,t.columns+1)] if axis=='row' else [(v,n) for v in range(1,t.rows+1)]
            logical=[cell_text(t.grid[p].content) if p in t.grid else '' for p in positions]
            physical=[cell_text(t.grid[p].content) if p in t.grid else '' for p in positions if p not in t.grid or (t.grid[p].row,t.grid[p].column)==p]
            predicted=r['cell_list'];got=[cell_text(v) for v in predicted] if isinstance(predicted,list) else None
            convention=axis_representation(question)
            alternatives=[physical] if convention=='physical' else [logical]
            if convention=='ambiguous':
                report['uncertainties'].append(f'{axis} {n}: question contains conflicting logical and physical output requirements')
                alternatives=[logical,physical]
            if got not in alternatives:
                issue('ordered_axis_cells',f'{tid} {axis} {n}',f'Indexed axis representation: {convention}; recognized ordered cells: {alternatives[0]}; expected length: {len(alternatives[0])}',f'Predicted: {predicted}; length: {len(predicted) if isinstance(predicted,list) else "not a list"}')
                if convention!='ambiguous' and isinstance(predicted,list) and len(predicted)!=len(alternatives[0]):
                    report['issues'][-1]['axis_layout']={
                        'representation':convention,'expected_length':len(alternatives[0]),
                        'representation_source':'question' if axis_representation(question,default=None) is not None else 'host_default',
                        'matches_physical_anchors':convention=='logical' and got==physical and len(physical)<len(logical),
                        'actual_length':len(predicted),'source_table_id':tid,'axis':axis,'index':n,
                        'basis':'recognized_grid; source recognition may be corrected from image',
                        'resolution':('The question does not specify merged-cell serialization. An exact physical-anchor list can be resolved with source evidence; the default logical length alone does not establish an error.'
                                      if axis_representation(question,default=None) is None and got==physical and len(physical)<len(logical) else
                                      'Preserve the axis representation. If source recognition is wrong, report an understand-stage issue with image evidence so it can be corrected; a declared alternative length does not resolve this conflict.')}
        if {'value','location'}<=r.keys():
            report['checks'].append('coordinate_readback');loc=point(r['location'])
            if r['location']=='DOES NOT EXIST':
                if any(cell_text(c.content)==cell_text(r['value']) for c in t.cells):
                    issue('coordinate_readback',tid,'Target appears in recognized table',str(r))
            elif loc is None or loc not in t.grid or cell_text(t.grid[loc].content)!=cell_text(r['value']):
                issue('coordinate_readback',tid,'Coordinates must read back to target in recognized grid',str(r))
        if {'row_id','column_id','cell_value'}<=r.keys():
            report['checks'].append('cell_value_readback');loc=point([r['row_id'],r['column_id']])
            if loc not in t.grid or cell_text(t.grid[loc].content)!=cell_text(r['cell_value']):
                issue('cell_value_readback',tid,'Cell value differs from recognized grid or coordinate is invalid',str(r))
    merges=[r for r in rows if {'top-left','bottom-right'}<=r.keys()]
    explicit_empty=bool(re.fullmatch(r'\s*(?:\[\]|None|null)\s*',answer) or re.search(r'no merged cells?',answer,re.I))
    if merges or (spec['all_merges'] and explicit_empty):
        report['checks'].append('merged_spans');actual=set();expected={(c.row,c.column,c.bottom,c.right) for c in t.cells if c.rowspan>1 or c.colspan>1}
        for r in merges:
            a,b=point(r['top-left']),point(r['bottom-right'])
            if not a or not b or a[0]>b[0] or a[1]>b[1] or b[0]>t.rows or b[1]>t.columns:
                issue('span_bounds',tid,'Merged corners must be ordered and inside table',str(r));continue
            span=a+b
            if span in actual:issue('duplicate_span',tid,'Merged region should be emitted once',str(span))
            actual.add(span)
        if actual-expected or (spec['all_merges'] and expected-actual):
            issue('merged_spans',tid,f'Explicit recognized spans: {sorted(expected)}',f'Candidate spans: {sorted(actual)}; verify both against original image')
    if spec['full_table']:
        report['checks'].append('full_table_structure')
        # Reuse syntax/structure checking, never task-label routing or answer rewriting.
        from .task_checks import check
        checked=check('TR',answer,understanding)
        for error in checked['errors']:issue('full_table_structure',tid,'Complete transcription must preserve source structure',error)
        if not checked['covered']:report['uncertainties'].append(checked.get('reason','Transcription format not fully checked'))
    report['checks']=sorted(set(report['checks']))
    return report


def structure_checks(question,answer,understanding):
    report=_structure_checks(question,answer,understanding)
    report['status']=('conflict' if report['issues'] else 'uncertain' if report['uncertainties']
                      else 'consistent' if report['checks'] else 'not_checked')
    report['visual_fidelity']='not_checked_by_program'
    return report


def checker_context(row,indexed,extraction,candidate,resolution,validation):
    from .communication import wire_subtables
    spec=contract(row['question'])
    catalog=[{k:v for k,v in t.items() if k in ('id','row_count','column_count')} for t in indexed.get('tables',[])]
    full=spec['full_table'] or spec['all_merges'] or not indexed.get('index_available',False)
    tables=indexed.get('tables',[]) if full else wire_subtables(extraction)
    return {'task':row['question'],'candidate':{'answer':candidate['answer']},
            'table_catalog':catalog,'evidence_tables':tables,
            'selection_resolution':extraction['selection_resolution'],
            'coordinate_resolution':resolution['resolved_references'],
            'deterministic_checks':dict(validation,delivery={k:v for k,v in validation['delivery'].items() if k!='original_answer'}),
            'evidence_manifest':{'coverage':'full_recognized_tables' if full else 'selected_regions',
                'recognition_fidelity':'not_established_by_program',
                'conflict_locations':[i.get('location') for i in (validation.get('structure') or {}).get('issues',[])],
                'omitted':['selector interpretation','solver explanation outside answer','duplicate full HTML/index'],
                'read_more':{'action':'read_table','source_table_id':'use an id from table_catalog'},
                'note':'Recognition is fallible. Check the original question and image independently; consistency does not prove truth.'}}
