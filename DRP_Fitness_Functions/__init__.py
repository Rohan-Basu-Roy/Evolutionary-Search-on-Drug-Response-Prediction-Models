"""
Drug-response-prediction models used as evolutionary fitness functions.

Each subpackage wraps one surrogate model behind the same two-method contract,
which is all any optimizer in this repository needs:

    calculate(smiles)            -> dict
    calculate_batch(smiles_list) -> list[dict]

A successful result carries the objective plus descriptors. A molecule rejected
by a pre-inference screen carries ``error``, ``penalty: True`` and
``penalty_fitness`` instead, so a caller gets one result per input, in order,
and never has to align two lists.

Available now:

``gpdrp``
    GPDRP, a graph neural network predicting ln(IC50) from a molecular graph
    and a cell line's gene expression. Objective ``lnic50``, minimized.

Because the contract is just those two methods, the search side never learns
which surrogate it is talking to, and a second model is a new subpackage rather
than a change to any optimizer.
"""

from __future__ import annotations

from typing import Dict, Tuple

#: Fitness functions available here, with the objective each reports and the
#: direction to optimize it. Keys are what a ``--fitness-mode`` flag accepts.
FITNESS_FUNCTIONS: Dict[str, Dict[str, object]] = {
    'gpdrp': {
        'objective': 'lnic50',
        'maximize': False,
        'description': 'GPDRP GNN: predicted ln(IC50) for a (molecule, cell line) pair',
    },
}


def available() -> Tuple[str, ...]:
    """Names of the registered fitness functions."""
    return tuple(sorted(FITNESS_FUNCTIONS))


def get_interface(name: str, **kwargs):
    """Build a fitness function by name.

    Imported lazily so that loading this package does not drag in one model's
    dependencies when another was wanted.
    """
    if name not in FITNESS_FUNCTIONS:
        raise ValueError(
            f'Unknown fitness function {name!r}. Available: {list(available())}'
        )
    if name == 'gpdrp':
        from .gpdrp import GPDRPInterface
        return GPDRPInterface(**kwargs)
    raise AssertionError(f'registered but not constructible: {name!r}')


__all__ = ['FITNESS_FUNCTIONS', 'available', 'get_interface']
