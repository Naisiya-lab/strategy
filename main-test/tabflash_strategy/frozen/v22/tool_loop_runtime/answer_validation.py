"""Reference-free final answer contract checks shared by normal and fallback paths.

These checks establish syntax, not visual truth. Never import evaluation data here.
"""
import ast
import json
import re


def dictionaries(text):
    decoder = json.JSONDecoder()
    found = []
    for i, char in enumerate(text):
        if char != '{':
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except ValueError:
            end = text.find('}', i)
            try:
                obj = ast.literal_eval(text[i:end + 1])
            except (ValueError, SyntaxError):
                continue
        if isinstance(obj, dict):
            found.append(obj)
    return found


def validate(task, candidate):
    task = task.removeprefix('OOD_')
    answer = candidate.get('answer', '')
    original = answer
    objects = dictionaries(answer)
    errors = []
    if task in ('TQA', 'TFV'):
        values = [x['answer'] for x in objects if 'answer' in x]
        if values:
            value = values[-1]
            if isinstance(value, str):
                nested = [x['answer'] for x in dictionaries(value) if 'answer' in x]
                if nested:
                    value = nested[-1]
                if isinstance(value, str):
                    value = re.sub(r'^\s*\([A-Z]\)\s*', '', value).strip()
                    if task == 'TFV':
                        match = re.fullmatch(r'(refuted|entailed|neutral|upholds|supports|true|false)(?:\s*\([^)]*\))?', value, re.I)
                        if match:
                            value = match[1].lower()
            answer = json.dumps({'answer': value}, ensure_ascii=False)
    required = {'TCE': {'row_id', 'column_id', 'cell_value'},
                'TCL': {'value', 'location'}, 'MCD': {'top-left', 'bottom-right'}}
    if task in required:
        rows = [x for x in objects if required[task] <= x.keys()]
        empty_mcd = task == 'MCD' and bool(re.search(r'no merged cell|^\s*(?:\[\]|None)\s*$', answer, re.I))
        if not rows and not empty_mcd:
            errors.append('Missing task-specific answer fields')
        for row in rows:
            if task == 'TCE':
                if any(not str(row[k]).isdigit() or int(row[k]) < 1 for k in ('row_id', 'column_id')):
                    errors.append('Cell indices must be positive integers')
            for key in (('location',) if task == 'TCL' else ('top-left', 'bottom-right') if task == 'MCD' else ()):
                value = row[key]
                if task == 'TCL' and value == 'DOES NOT EXIST':
                    continue
                if not isinstance(value, (list, tuple)) or len(value) != 2 or any(type(x) is not int or x < 1 for x in value):
                    errors.append('Coordinates must be two positive integers')
    if task == 'RCE':
        rows = [x for x in objects if 'cell_list' in x and ('row_id' in x or 'column_id' in x)]
        if not rows or any(not isinstance(x['cell_list'], list) for x in rows):
            errors.append('RCE requires an axis ID and a cell_list array, including empty placeholders')
    return dict(candidate, answer=answer), {'task': task, 'errors': errors,
        'changed': original != answer, 'original_answer': original,
        'scope': 'output_contract_only; not evidence of visual correctness'}
