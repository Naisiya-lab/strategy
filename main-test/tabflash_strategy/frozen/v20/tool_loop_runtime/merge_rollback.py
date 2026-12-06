"""Explicit merged-corner requests use the previous contract-v2 execution policy.

Route solely on the original question's requested output; never dataset metadata.
The frozen previous prompts are included in runner snapshots.
"""
import re


def requested(question):
    q=question.casefold()
    return (bool(re.search(r'merged?\s+(?:cell|area|region)|cells?\s+(?:that\s+are\s+|are\s+)?merged',q))
            and 'top-left' in q and 'bottom-right' in q
            and not re.search(r'0[- ]based|zero[- ]based|(?:start|begin)s? (?:from|at) (?:0|zero)',q))


def prompts_for(prompts):
    return {role:prompts['merge_'+role] for role in
            ('understand','select','solve','check','select_direct','solve_direct')}


def validate(candidate,understanding):
    from .answer_validation import validate as output_check
    from .task_checks import check
    candidate,delivery=output_check('MCD',candidate)
    consistency=check('MCD',candidate['answer'],understanding)
    return candidate,delivery,consistency
