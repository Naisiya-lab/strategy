"""Small, allowlisted facts already present at the current execution stage."""
import re


def recognized_axis_evidence(context):
    """Optional recall evidence, derived from question and current recognized HTML.

    This is not image truth or an instruction to expand cells. Only explicit row
    output contracts are recognized here; other questions retain normal retrieval.
    """
    from tool_loop_runtime.delivery import axis_representation
    from table_tools.html_grid import Table
    question = context.get('task', context.get('question', ''))
    if not isinstance(question, str): return []
    keys = set(re.findall(r'''["']([a-z_]+)["']\s*:''', question))
    if not {'row_id', 'cell_list'} <= keys or 'column_id' in keys:
        return []
    if axis_representation(question) != 'logical': return []
    evidence = []
    for sub in context.get('subtables', []):
        if not isinstance(sub, dict) or not isinstance(sub.get('html'), str): continue
        try:
            table = Table(str(sub.get('id', 'subtable')), sub['html'])
        except (ValueError, TypeError, KeyError):
            continue
        spans = [c for c in table.cells if c.colspan > 1]
        if spans:
            evidence.append({'fact': 'merged cell', 'basis': 'recognized_subtable_colspan_not_image_truth',
                'source_table_id': sub.get('source_table_id'), 'table_version': sub.get('table_version'),
                'subtable_id': sub.get('id'), 'operation_basis': 'original_question_row_id_and_cell_list',
                'positions': [{'row': c.row, 'column': c.column, 'colspan': c.colspan} for c in spans],
                'scope': 'Selected context contains spans; target-row relevance still requires role judgment'})
    return evidence


def stage_facts(context):
    facts = set()
    def codes(value):
        if isinstance(value, dict):
            code = value.get('code', value.get('kind'))
            if isinstance(code, str) and re.fullmatch(r'[a-z][a-z0-9_]{0,63}', code):
                facts.add(code)
            for key in ('issues', 'errors', 'violations', 'structural', 'structure', 'content',
                        'coordinate_errors', 'delivery', 'error', 'response', 'tool_response', 'checks'):
                if key in value:
                    codes(value[key])
        elif isinstance(value, list):
            for item in value:
                codes(item)
    for field in ('deterministic_checks', 'answer_validation', 'tool_execution_feedback'):
        codes(context.get(field))
    if context.get('mapping_available') is True:
        facts.add('coordinate_mapping_available')
    for table in context.get('subtables', []):
        if isinstance(table, dict) and table.get('source_rows') and table.get('source_columns'):
            facts.add('coordinate_mapping_available')
    if context.get('coordinate_resolution'):
        facts.add('coordinate_resolution_available')
    manifest = context.get('evidence_manifest')
    if isinstance(manifest, dict) and manifest.get('coverage') in ('full_recognized_tables', 'selected_regions'):
        facts.add(manifest['coverage'])
    if context.get('execution_status') == 'model_fallback':
        facts.add('model_fallback')
    return sorted(facts)
