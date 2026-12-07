"""Narrow, auditable checks for observed strategy contamination patterns.

These checks do not establish factual correctness or replace held-out evaluation.
"""
import re


def memory_risks(entry):
    do = entry.get('do', '').lower()
    avoid = entry.get('avoid', '').lower()
    text = do + ' ' + avoid
    risks = []
    if do.strip() and do.split() == avoid.split():
        risks.append('identical_do_and_avoid')
    if re.search(r'\brepeat\b.{0,90}\b(?:merged|value)\b.{0,80}\b(?:across|spanned|positions)\b', do):
        risks.append('prescribes_unverified_merged_value_repetition')
    if re.search(r'\b(?:emit|output)\b.{0,80}\b(?:single element|single-element)\b', do) and 'merged' in (entry.get('condition','').lower() + do):
        risks.append('prescribes_unverified_merged_value_collapse')
    if re.search(r'\bselect\b.{0,65}\b(?:adds? no|no new|nothing|unnecessary|useless)\b', text) or re.search(r'\b(?:do not|never) add (?:a )?select\b', text):
        risks.append('unvalidated_blanket_selection_exclusion')
    if re.search(r'\b(?:resolve|fix|establish)\b.{0,45}\b(?:indexing|counting|serialization|column-indexing) convention\b', do) and not re.search(r'\b(?:explicit question|explicit task|task specifies|question specifies)\b', do):
        risks.append('claims_structure_can_set_unstated_convention')
    return risks


def assignment_risks(text):
    # Target asserted counts, not task-specified target indices such as row 11.
    number = r'(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)'
    if re.search(r'\b' + number + r'\s+(?:data|simple|grid)\s+(?:rows|columns)\b', text, re.I):
        return ['assignment_contains_unverified_table_count']
    return []


ROLE_QUESTIONS = {
    'understand': 'Independently enumerate the relevant row and column boundaries, header associations and spans from the original image. Determine rather than assume their counts. Separate visible geometry from any unstated indexing or serialization convention and report uncertainty.',
    'select': 'Find all evidence needed by the original question, preserving headers, units and relevant context; do not assume counts or answers from an assignment.',
    'solve': 'Answer the original question from original evidence. Independently verify relevant counts, indexing and spans; preserve uncertainty about unstated conventions.',
    'check': 'Independently verify the candidate against the original question and image, including counts, indexing and spans; do not assume any assigned count is true.'}
