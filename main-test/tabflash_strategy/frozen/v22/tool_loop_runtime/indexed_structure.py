"""Label recognized structure once; never infer pixels or grade answers."""
from copy import deepcopy
import re
from table_tools.html_grid import Table, TableToolError


def annotate(understanding):
    result = deepcopy(understanding)
    statuses = []
    for item in result['tables']:
        try:
            table = Table(item['id'], item['html'])
            # Row is explicit on tr, column on each cell. Spans retain their
            # original HTML meaning; omit redundant local/cell-id attributes.
            markup = re.sub(r' data-(?:local-row|local-col|cell-id)="[^"]*"', '', table.html)
            markup = re.sub(r'(<(?:td|th)\b[^>]*?) data-source-row="[^"]*"', r'\1', markup)
            item['html'] = markup
            statuses.append({'table_id': item['id'], 'status': 'indexed',
                             'rows': table.rows, 'columns': table.columns})
        except (TableToolError, ValueError) as exc:
            # Keep the original transcription. Do not pad a ragged table or
            # manufacture a coordinate system after a failed parse.
            statuses.append({'table_id': item['id'], 'status': 'unindexed', 'error': str(exc)})
    result['logical_coordinates'] = {
        'tables': statuses,
        'meaning': '1-based positions in the recognized HTML: data-source-row on tr, '
                   'data-source-col on cells; rowspan/colspan cover positions from that anchor. '
                   'All declared rows, headers and explicit blanks count; captions do not. '
                   'These labels describe this transcription, not verified image truth. '
                   'Use the original image to resolve a transcription conflict; do not silently recount rows.'}
    return result
