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
        # Module exposing add_arguments(parser) / build(args) / describe(args).
        # Lets an optimizer offer this model's flags without knowing them.
        'cli': 'DRP_Fitness_Functions.gpdrp.cli',
    },
}


def available() -> Tuple[str, ...]:
    """Names of the registered fitness functions."""
    return tuple(sorted(FITNESS_FUNCTIONS))


def _entry(name: str) -> Dict[str, object]:
    if name not in FITNESS_FUNCTIONS:
        raise ValueError(
            f'Unknown fitness function {name!r}. Available: {list(available())}'
        )
    return FITNESS_FUNCTIONS[name]


def objective_of(name: str) -> Tuple[str, bool]:
    """``(objective_property, maximize)`` for a fitness function.

    An optimizer uses this so the objective and its direction come from the
    model rather than being retyped on every command line.
    """
    entry = _entry(name)
    return str(entry['objective']), bool(entry['maximize'])


def description_of(name: str) -> str:
    """One-line description, for help text."""
    return str(_entry(name)['description'])


def get_cli(name: str):
    """The fitness function's CLI adapter module.

    Exposes ``add_arguments(parser)``, ``build(args)`` and ``describe(args)``.
    Imported lazily so naming one model never loads another's dependencies.
    """
    import importlib
    return importlib.import_module(str(_entry(name)['cli']))


def get_interface(name: str, **kwargs):
    """Build a fitness function directly, bypassing the CLI adapter."""
    _entry(name)
    if name == 'gpdrp':
        from .gpdrp import GPDRPInterface
        return GPDRPInterface(**kwargs)
    raise AssertionError(f'registered but not constructible: {name!r}')


__all__ = [
    'FITNESS_FUNCTIONS',
    'available',
    'objective_of',
    'description_of',
    'get_cli',
    'get_interface',
]
