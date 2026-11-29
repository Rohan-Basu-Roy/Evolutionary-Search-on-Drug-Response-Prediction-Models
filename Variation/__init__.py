"""
variation -- molecular variation operators for evolutionary search.

Everything an optimizer needs in order to *propose* molecules: mutation,
crossover, validation, and initial-population synthesis. Nothing in this
package knows how a molecule is scored, which is what keeps the fitness side
(GPDRP inference and its screens) swappable independently.

Typical use::

    from Variation import MoleculeGenerator

    generator = MoleculeGenerator(seed=42, atom_set='gpdrp', encoding='smiles')
    child = generator.mutate_as_smiles('CC(=O)Nc1ccccc1')

Three things are pluggable, each through a registry, each without editing the
code that consumes it:

* **chemistry boxes** -- :func:`register_atom_set` (:mod:`Variation.atom_sets`)
* **encodings** -- :func:`register_encoding` (:mod:`Variation.encodings`)
* **base-molecule libraries** -- :func:`register_base_library` (:mod:`Variation.seeds`)

Only the SMILES encoding ships today. The ``gpdrp`` chemistry box is the
default: the element set and size window the GPDRP surrogate was fit on.
"""

from .atom_sets import (
    DEFAULT_ATOM_SET,
    MAX_VALENCE,
    AtomSet,
    available_atom_sets,
    get_atom_set,
    register_atom_set,
    resolve_atom_set,
)
from .crossover import MoleculeCrossover
from .encodings import (
    DEFAULT_ENCODING,
    Encoding,
    available_encodings,
    get_encoding,
    register_encoding,
)
from .generator import MoleculeGenerator
from .mutation import OPERATOR_IDS, OPERATOR_NAMES, MoleculeMutator
from .seeds import base_molecules, register_base_library

__all__ = [
    # main entry point
    'MoleculeGenerator',
    # operators
    'MoleculeMutator',
    'MoleculeCrossover',
    'OPERATOR_IDS',
    'OPERATOR_NAMES',
    # chemistry boxes
    'AtomSet',
    'MAX_VALENCE',
    'DEFAULT_ATOM_SET',
    'get_atom_set',
    'resolve_atom_set',
    'register_atom_set',
    'available_atom_sets',
    # encodings
    'Encoding',
    'DEFAULT_ENCODING',
    'get_encoding',
    'register_encoding',
    'available_encodings',
    # seed libraries
    'base_molecules',
    'register_base_library',
]
