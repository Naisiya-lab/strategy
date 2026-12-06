"""Freeze maintenance code; historical verification reads archived sources only."""
from pathlib import PurePosixPath
import hashlib

from .storage import Objects


def capture_implementation(library):
    # Use the same conservative code boundary as the task runner. This includes
    # transitive evidence/provider dependencies; reference sources are not runtime code.
    from tool_loop_runtime.runner import BASE, code_files
    objects = Objects(library.root / 'implementation_objects')
    files = {}
    for path in code_files():
        content = path.read_bytes()
        relative = path.relative_to(BASE).as_posix()
        files[relative] = {'source_sha256': hashlib.sha256(content).hexdigest(),
                           'object': objects.put(content.decode('utf-8'))}
    if not files:
        raise ValueError('Maintenance implementation sources are missing')
    return {'schema': 'maintenance_implementation_v1', 'files': files}


def verify_implementation(library, implementation):
    if implementation.get('schema') != 'maintenance_implementation_v1' or not implementation.get('files'):
        raise ValueError('Invalid maintenance implementation binding')
    objects = Objects(library.root / 'implementation_objects')
    for relative, record in implementation['files'].items():
        path = PurePosixPath(relative)
        if path.is_absolute() or '..' in path.parts or '\\' in relative or ':' in relative:
            raise ValueError('Invalid maintenance source path')
        source = objects.get(record['object'])
        if not isinstance(source, str) or hashlib.sha256(source.encode('utf-8')).hexdigest() != record['source_sha256']:
            raise ValueError('Archived maintenance source changed')

