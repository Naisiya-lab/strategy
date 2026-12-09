"""Versioned metadata routing; never a solver task classifier or prompt input."""
MAPPING_VERSION = 'table_domains_v1'
DOMAINS = ('cells', 'ordered_extraction', 'structure', 'reasoning', 'transcription', 'generation', 'unknown')
MAPPING = {'TCE':'cells', 'TCL':'cells', 'RCE':'ordered_extraction',
           'TSD':'structure', 'MCD':'structure', 'TQA':'reasoning', 'TFV':'reasoning',
           'TR':'transcription', 'T2T':'generation', 'TOTTO':'generation'}


def domain_metadata(row):
    label = str(row.get('task_type') or '')
    normalized = label.upper().removeprefix('OOD_')
    # Dataset adapters may append a subtype (e.g. RCE_row); it is not a new ability.
    operation = normalized.split('_', 1)[0]
    return {'domain':MAPPING.get(operation, 'unknown'), 'mapping_version':MAPPING_VERSION,
            'external_type':label, 'source':row.get('dataset_name'),
            'distribution':'ood' if label.upper().startswith('OOD_') else 'unspecified'}


def domain_of(row):
    return domain_metadata(row)['domain']
