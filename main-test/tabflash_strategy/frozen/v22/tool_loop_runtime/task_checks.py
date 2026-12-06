"""Checks against recognized HTML only; never claim image-level correctness."""
import re
from html import unescape, escape
from .answer_validation import dictionaries
from table_tools.html_grid import build_index


def text(value):
    return ' '.join(unescape(re.sub('<[^>]*>', ' ', str(value))).split()).casefold()


def check(task, answer, understanding):
    task = task.removeprefix('OOD_')
    report = {'task': task, 'errors': [], 'covered': False, 'scope': 'recognized_html_consistency'}
    try:
        tables, _ = build_index({'coverage': 'unspecified', 'uncertainties': [], **understanding})
    except (ValueError, KeyError, TypeError):
        return report
    # Multiple source tables have no unique image-wide coordinate convention.
    if len(tables) != 1:
        report['reason'] = 'ambiguous_multiple_source_tables'
        return report
    table = next(iter(tables.values()))
    objects = dictionaries(answer)
    if task == 'TCL':
        rows = [x for x in objects if {'value', 'location'} <= x.keys()]
        report['covered'] = bool(rows)
        for row in rows:
            loc = row['location']
            if loc == 'DOES NOT EXIST':
                if any(text(c.content) == text(row['value']) for c in table.cells):
                    report['errors'].append('Claimed absent value exists in recognized table')
                continue
            if not isinstance(loc, (tuple, list)) or len(loc) != 2 or any(type(v) is not int for v in loc):
                report['errors'].append('Malformed location')
                continue
            cell = table.grid.get(tuple(loc))
            if cell is None or text(cell.content) != text(row['value']):
                report['errors'].append('Coordinate does not read back to target value: ' + repr(row))
    elif task == 'TCE':
        rows = [x for x in objects if {'row_id', 'column_id', 'cell_value'} <= x.keys()]
        report['covered'] = bool(rows)
        for row in rows:
            try:
                cell = table.grid.get((int(row['row_id']), int(row['column_id'])))
            except (TypeError, ValueError):
                cell = None
            if cell is None or text(cell.content) != text(row['cell_value']):
                report['errors'].append('Cell value differs from recognized table: ' + repr(row))
    elif task == 'RCE':
        rows = [x for x in objects if 'cell_list' in x and ('row_id' in x or 'column_id' in x)]
        report['covered'] = bool(rows)
        for row in rows:
            axis = 'row' if 'row_id' in row else 'column'
            try:
                index = int(row[axis + '_id'])
                positions = [(index, c) for c in range(1, table.columns + 1)] if axis == 'row' else [(r, index) for r in range(1, table.rows + 1)]
                # Source physical cells: retain explicit empties, omit slots covered by spans.
                expected = [text(table.grid[p].content) for p in positions if p in table.grid and (table.grid[p].row, table.grid[p].column) == p]
                predicted = row['cell_list']
                if not isinstance(predicted, list) or [text(x) for x in predicted] != expected:
                    report['errors'].append('Extraction differs from physical cells (including explicit empty cells): ' + repr(row))
            except (TypeError, ValueError):
                report['errors'].append('Invalid axis index')
    elif task == 'MCD':
        expected = {(c.row, c.column, c.bottom, c.right) for c in table.cells if c.rowspan > 1 or c.colspan > 1}
        found = set()
        for row in objects:
            if {'top-left', 'bottom-right'} <= row.keys():
                try:
                    found.add(tuple(row['top-left']) + tuple(row['bottom-right']))
                except TypeError:
                    pass
        report['covered'] = bool(found) or bool(re.search(r'no merged cell|^\s*(?:\[\]|None)\s*$', answer, re.I))
        if report['covered'] and found != expected:
            report['errors'].append('Merged regions differ from explicit rowspan/colspan anchors')
    elif task == 'TR':
        try:
            markup_match = re.search(r'<table\b.*?</table>', answer, re.S | re.I)
            if markup_match:
                markup = markup_match.group()
                compare_tags = True
            else:
                compare_tags = False
                rows = []
                if '\\begin{tabular}' in answer:
                    body = re.search(r'\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}', answer, re.S)
                    if not body:
                        raise ValueError('Unclosed tabular')
                    if re.search(r'(?<!\\)%', body[1]):
                        raise ValueError('Unescaped LaTeX percent')
                    if '\\multicolumn' in body[1] or '\\multirow' in body[1]:
                        report['reason'] = 'merged_latex_requires_model_check'
                        return report
                    cleaned = re.sub(r'\\(?:hline|toprule|midrule|bottomrule)', '', body[1])
                    for row in re.split(r'\\\\', cleaned):
                        if row.strip():
                            rows.append([re.sub(r'\\([%_&#$])', r'\1', cell).strip() for cell in re.split(r'(?<!\\)&', row)])
                else:
                    for line in answer.splitlines():
                        if line.strip().startswith('|') and line.strip().endswith('|'):
                            cells = line.strip()[1:-1].split('|')
                            if not all(re.fullmatch(r'\s*:?-+:?\s*', c) for c in cells):
                                rows.append([c.strip() for c in cells])
                if not rows:
                    raise ValueError('Missing table format')
                markup = '<table>' + ''.join('<tr>' + ''.join('<td>'+escape(c)+'</td>' for c in row) + '</tr>' for row in rows) + '</table>'
            rebuilt, _ = build_index({'tables': [{'id': 'output', 'html': markup}], 'coverage': 'unspecified', 'uncertainties': []})
            other = next(iter(rebuilt.values()))
            def signature(t):
                return [(c.row,c.column,c.rowspan,c.colspan,c.tag if compare_tags else '',text(c.content)) for c in t.cells]
            report['covered'] = True
            if signature(table) != signature(other):
                report['errors'].append('Reconstructed HTML changes cells, header tags or spans')
        except (ValueError, AttributeError):
            report['errors'].append('Invalid reconstructed HTML')
    return report


TASK_RULES = '''Use the task's requested output schema exactly. Do not place explanations or choice prefixes inside a short answer field. For TCE read cell contents; coordinate mapping returns positions, never values. For TCL give original table coordinates and verify the target value at that position. RCE preserves explicit empty cells and physical merged-cell anchors; never compress a row by meaning. MCD needs explicit rowspan/colspan or concrete border evidence: a colored band alone does not establish a merge. TR preserves the entire table including header tags, empty cells and spans. Coordinate requests use subtable-local 1-based positions, never original positions; component row/column is scalar and position/top_left is a pair.'''
