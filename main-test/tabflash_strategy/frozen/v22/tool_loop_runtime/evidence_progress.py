"""Track delivered text ranges, not request wording or answer correctness."""


def add_range(ranges, start, end):
    if end <= start:
        return list(ranges), 0
    covered = sum(max(0, min(end, b) - max(start, a)) for a, b in ranges)
    merged = []
    for a, b in sorted([*ranges, [start, end]]):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged, end - start - covered


def expose(state, owner, ref, start, end):
    documents = state.setdefault('evidence_read_ranges', {}).setdefault(owner, {})
    ranges, novel = add_range(documents.get(ref, []), start, end)
    documents[ref] = ranges
    return novel


def expose_cells(state, owner, ref, table_id, positions, operation):
    """Count distinct queried locations, never infer truth from cell values."""
    ledger = state.setdefault('cell_observation_progress', {}).setdefault(owner, {})
    version = ledger.setdefault(ref, {}).setdefault(table_id, {'positions': [], 'operations': {}})
    if operation in version['operations']:
        return version['operations'][operation]
    seen = {tuple(p) for p in version['positions']}
    requested = {tuple(p) for p in positions}
    novel = len(requested - seen)
    version['positions'] = [list(p) for p in sorted(seen | requested)]
    version['operations'][operation] = novel
    return novel
