"""
GPDRP as a fitness function: SMILES in, predicted ln(IC50) out.

GPDRP is a graph neural network that predicts drug response (ln IC50) for a
(molecule, cell line) pair from the molecular graph and the cell line's gene
expression. Used as an evolutionary fitness function the objective is
``lnic50``, **minimized** -- a lower predicted IC50 is a more potent compound.

    from DRP_Fitness_Functions.gpdrp import GPDRPInterface

    with GPDRPInterface(cell_line='22RV1', mode='single') as fitness:
        results = fitness.calculate_batch(['CC(=O)Nc1ccccc1'])

Check the local setup first::

    python -m DRP_Fitness_Functions.gpdrp

The environment boundary
------------------------
GPDRP requires torch 1.11 and torch-geometric 2.0, which will not coexist with
the newer RDKit the search side uses. Inference therefore runs in a separate
conda environment, as persistent subprocesses, and this package straddles that
line:

* **Search side** (this environment: RDKit, NumPy) -- ``interface.py``,
  ``worker.py``, ``config.py``, ``filters/``
* **GPDRP side** (the ``GPDRP`` environment: torch, torch-geometric) --
  ``inference.py``, ``server.py``

The two files on the GPDRP side are plain scripts, not package modules: no
relative imports and nothing from the rest of this package. Configuration
crosses the boundary as the ``GPDRP_DIR`` environment variable, and data
crosses as the line-delimited JSON protocol documented in ``server.py``.
Adding a package import to either file breaks the worker, and it surfaces only
as a startup timeout.

Names here are resolved lazily, so importing this package does not load RDKit
or locate the GPDRP checkout until something is actually used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

#: Objective this fitness function reports, and the direction to optimize it.
OBJECTIVE = 'lnic50'
MAXIMIZE = False

#: Submodules reachable as attributes of this package.
_LAZY_SUBMODULES = frozenset({'config', 'filters', 'interface', 'worker'})

#: Attribute name -> submodule it lives in. Consulted by ``__getattr__``.
_LAZY_ATTRS = {
    'GPDRPInterface': 'interface',
    'DEFAULT_CELL_LINE': 'interface',
    'DEFAULT_QED_MIN': 'interface',
    'DEFAULT_SA_MAX': 'interface',
    'IV_PROFILE': 'interface',
    'GPDRPWorker': 'worker',
    'GPDRPWorkerPool': 'worker',
    'GPDRPWorkerError': 'worker',
    'structural_screen': 'filters',
    'motif_screen': 'filters',
    'PENALTY_FITNESS': 'filters',
    'penalty_fitness': 'filters',
    'FILTER_MODES': 'filters',
    'MOTIF_SETS': 'filters',
    'DEFAULT_MOTIF_SET': 'filters',
}

if TYPE_CHECKING:  # import for type checkers only, not at runtime
    from . import config
    from .filters import (
        DEFAULT_MOTIF_SET,
        FILTER_MODES,
        MOTIF_SETS,
        PENALTY_FITNESS,
        motif_screen,
        penalty_fitness,
        structural_screen,
    )
    from .interface import (
        DEFAULT_CELL_LINE,
        DEFAULT_QED_MIN,
        DEFAULT_SA_MAX,
        IV_PROFILE,
        GPDRPInterface,
    )
    from .worker import GPDRPWorker, GPDRPWorkerError, GPDRPWorkerPool


def __getattr__(name: str) -> Any:
    """Resolve a public name by importing the submodule that defines it.

    Keeps ``import DRP_Fitness_Functions.gpdrp`` from pulling in RDKit, and
    keeps ``python -m DRP_Fitness_Functions.gpdrp.filters.structural`` from
    warning that the module was already imported.
    """
    import importlib

    # `from . import config` would route back through this function via the
    # import system's fromlist handling and recurse until the stack blows.
    # importlib.import_module goes straight to the module.
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f'.{name}', __name__)

    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    return getattr(importlib.import_module(f'.{module_name}', __name__), name)


__all__ = [
    'GPDRPInterface',
    'OBJECTIVE',
    'MAXIMIZE',
    'DEFAULT_CELL_LINE',
    'DEFAULT_QED_MIN',
    'DEFAULT_SA_MAX',
    'IV_PROFILE',
    # screens
    'structural_screen',
    'motif_screen',
    'PENALTY_FITNESS',
    'penalty_fitness',
    'FILTER_MODES',
    'MOTIF_SETS',
    'DEFAULT_MOTIF_SET',
    # transport
    'GPDRPWorker',
    'GPDRPWorkerPool',
    'GPDRPWorkerError',
    # configuration
    'config',
]
