"""
Molecular encodings: the representation a search actually mutates.

Only SMILES is implemented here. The abstraction exists so that adding another
representation -- SELFIES, SAFE, SLICES, a learned latent code -- is a new
module plus one :func:`register_encoding` call, with no change to the
generator, the optimizers, or the run scripts.

An encoding owns four things:

* how to get into the representation from SMILES (:meth:`Encoding.from_smiles`)
* how to get back out (:meth:`Encoding.to_smiles`)
* how to perturb a solution *in* the representation (:meth:`Encoding.mutate`)
* how to tell whether a solution is valid (:meth:`Encoding.validate`)

Everything else is shared. Crossover is not an encoding concern: it runs on
RDKit molecules in :mod:`variation.crossover`, and a non-SMILES encoding
reaches it by decoding, crossing, and re-encoding.

Why round-trip through SMILES at all: the fitness side of this project --
the structural and motif screens, and GPDRP inference itself -- speaks SMILES.
Keeping SMILES as the interchange format means a new encoding changes how the
search *moves* without touching how anything is *scored*.

To add one::

    # variation/encodings/selfies.py
    from . import Encoding, register_encoding

    class SelfiesEncoding(Encoding):
        name = 'selfies'
        def from_smiles(self, smiles): ...
        def to_smiles(self, solution): ...
        def mutate(self, solution): ...
        def validate(self, solution, max_atoms=30): ...

    register_encoding(SelfiesEncoding)

then import it once at startup, or add it to ``_load_builtins`` below.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Type, Union

from ..atom_sets import AtomSet, resolve_atom_set
from ..mutation import MoleculeMutator


class Encoding(ABC):
    """Base class for a molecular representation.

    Subclasses set a class-level :attr:`name` and implement the four abstract
    methods. The adaptive-mutation hooks at the bottom are optional: an
    encoding without per-operator weights inherits no-ops and the generator's
    adaptive machinery becomes inert rather than breaking.

    Args:
        atom_set: Chemistry box, or the name of a registered one.
        mutation_weights: Encoding-specific operator weights. Ignored by
            encodings that do not have weighted operators.
    """

    #: Registry key, and the value accepted by ``--encoding``.
    name: str = ''

    def __init__(
        self,
        atom_set: Union[str, AtomSet] = 'gpdrp',
        mutation_weights: Optional[Dict[str, float]] = None,
    ):
        self.atom_set = resolve_atom_set(atom_set)
        # Every encoding needs SMILES-level validation, because SMILES is the
        # interchange format: seed molecules arrive as SMILES, crossover
        # returns SMILES, and the fitness side consumes SMILES. Owning one
        # validator here means a new encoding inherits that gate for free.
        self.smiles_validator = MoleculeMutator(atom_set=self.atom_set)

    @abstractmethod
    def from_smiles(self, smiles: str) -> Optional[str]:
        """Encode SMILES into this representation, or ``None`` if it cannot be."""

    @abstractmethod
    def to_smiles(self, solution: str) -> Optional[str]:
        """Decode a solution back to SMILES, or ``None`` if it cannot be."""

    @abstractmethod
    def mutate(self, solution: str) -> Optional[str]:
        """Apply one mutation, retrying internally until a valid result appears.

        Returns ``None`` if no valid mutant was found within the encoding's own
        attempt budget. Callers compose this into longer mutation chains rather
        than retrying it themselves.
        """

    @abstractmethod
    def validate(self, solution: str, max_atoms: int = 30) -> bool:
        """Is this solution, in this encoding, valid inside the chemistry box?"""

    def validate_smiles(self, smiles: str, max_atoms: int = 30) -> bool:
        """Validate a string interpreted as SMILES, whatever this encoding is.

        Shared implementation; an encoding only overrides this if it can
        validate SMILES more cheaply than parsing it.
        """
        return self.smiles_validator.validate(smiles, max_atoms)

    # ── optional: adaptive mutation ──────────────────────────────────────

    @property
    def mutation_weights(self) -> Dict[str, float]:
        """Current per-operator weights. Empty when not applicable."""
        return {}

    @property
    def mutation_stats(self) -> Dict[Any, Dict[str, int]]:
        """Per-operator attempt and success counts. Empty when not applicable."""
        return {}

    def success_rates(self) -> Dict[Any, float]:
        """Per-operator success rate. Empty when not applicable."""
        return {}

    def adapt_weights(
        self,
        success_rates: Dict[Any, float],
        adaptation_rate: float = 0.1,
    ) -> None:
        """Shift operator weights toward what is working. No-op by default."""
        return None


_ENCODINGS: Dict[str, Type[Encoding]] = {}
_BUILTINS_LOADED = False

DEFAULT_ENCODING = 'smiles'


def register_encoding(encoding_cls: Type[Encoding], *, overwrite: bool = False) -> None:
    """Register an encoding class under its own :attr:`Encoding.name`."""
    name = getattr(encoding_cls, 'name', '')
    if not name:
        raise ValueError(
            f"{encoding_cls.__name__} must set a non-empty class-level 'name'."
        )
    if name in _ENCODINGS and not overwrite:
        raise ValueError(
            f"encoding '{name}' is already registered; pass overwrite=True to replace it."
        )
    _ENCODINGS[name] = encoding_cls


def _load_builtins() -> None:
    """Import and register the encodings shipped with this package.

    Deferred rather than imported at module top so that
    ``variation.encodings.smiles`` can import :class:`Encoding` from this
    module without a circular import.
    """
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from .smiles import SmilesEncoding
    register_encoding(SmilesEncoding)


def available_encodings() -> Tuple[str, ...]:
    """Names of every registered encoding."""
    _load_builtins()
    return tuple(sorted(_ENCODINGS))


def get_encoding(
    name: str,
    atom_set: Union[str, AtomSet] = 'gpdrp',
    mutation_weights: Optional[Dict[str, float]] = None,
) -> Encoding:
    """Build an encoding by name."""
    _load_builtins()
    try:
        encoding_cls = _ENCODINGS[name]
    except KeyError:
        raise ValueError(
            f"Unknown encoding '{name}'. Registered: {list(available_encodings())}. "
            f"See variation/encodings/__init__.py for how to add one."
        ) from None
    return encoding_cls(atom_set=atom_set, mutation_weights=mutation_weights)


__all__ = [
    'Encoding',
    'DEFAULT_ENCODING',
    'register_encoding',
    'available_encodings',
    'get_encoding',
]
