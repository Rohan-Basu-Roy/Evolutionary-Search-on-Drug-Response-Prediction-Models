"""
Chemistry boxes: which elements a search is allowed to use, and the size and
weight window a molecule must fall inside to be considered at all.

Every constraint that used to be an ``if self.atom_set == 'gpdrp':`` branch
buried in the validator lives here instead, as data. Defining a new chemistry
box is a call to :func:`register_atom_set` and requires no change to the
mutation, crossover or validation code.

The ``gpdrp`` box is the default for this repository: it is the element set and
size window the GPDRP surrogate was fit on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional, Tuple, Union

# How many bonds each element may form. Consulted when a mutation retypes an
# atom in place, so the replacement element can carry the bonds already
# attached at that position.
MAX_VALENCE: Dict[str, int] = {
    'C': 4, 'N': 3, 'O': 2, 'S': 2, 'F': 1, 'Cl': 1, 'Br': 1, 'B': 3,
}


@dataclass(frozen=True)
class AtomSet:
    """One chemistry box.

    Args:
        name: Identifier used by ``--atom-set`` and by the registry.
        atoms: Elements a mutation may introduce anywhere, including as a
            terminal branch. Halogens belong here.
        multivalent: Subset of ``atoms`` that can carry at least two bonds, so
            is eligible for insertion *into* an existing bond. A halogen in
            this tuple would produce molecules that cannot sanitize.
        atomic_numbers: Every atomic number permitted in a valid molecule,
            including hydrogen. This is the authoritative element filter, and
            it is what rejects elements the surrogate never saw.
        mw_min: Reject below this molecular weight. Screens out the one- and
            two-atom fragments that aggressive deletion mutations produce.
        mw_max: Reject above this molecular weight.
        min_atoms: Reject molecules with fewer heavy-plus-implicit atoms.
        max_atoms: Hard ceiling on atom count. When set, it overrides whatever
            ``max_atoms`` a caller passes to ``validate()`` -- the box wins,
            because a surrogate's applicability domain is not a caller's
            preference. When ``None``, the caller's value is used.
    """

    name: str
    atoms: Tuple[str, ...]
    multivalent: Tuple[str, ...]
    atomic_numbers: FrozenSet[int]
    mw_min: float = 50.0
    mw_max: float = 900.0
    min_atoms: int = 5
    max_atoms: Optional[int] = None

    def __post_init__(self) -> None:
        # Catch a malformed registration here rather than as a stream of
        # silently-failing mutations thousands of evaluations later.
        unknown = [a for a in self.atoms if a not in MAX_VALENCE]
        if unknown:
            raise ValueError(
                f"atom set '{self.name}': no MAX_VALENCE entry for {unknown}. "
                f"Add it to variation.atom_sets.MAX_VALENCE."
            )
        stray = [a for a in self.multivalent if a not in self.atoms]
        if stray:
            raise ValueError(
                f"atom set '{self.name}': multivalent atoms {stray} are not in "
                f"the allowed atom list."
            )
        monovalent = [a for a in self.multivalent if MAX_VALENCE[a] < 2]
        if monovalent:
            raise ValueError(
                f"atom set '{self.name}': {monovalent} cannot form two bonds, so "
                f"they cannot be inserted into an existing bond."
            )
        if self.mw_min > self.mw_max:
            raise ValueError(f"atom set '{self.name}': mw_min exceeds mw_max.")

    def atom_limit(self, caller_max_atoms: int) -> int:
        """Effective atom ceiling: the box's own, else the caller's."""
        return self.max_atoms if self.max_atoms is not None else caller_max_atoms


# The GPDRP surrogate's element set. Boron is included because GDSC2 contains
# boronic drugs (bortezomib, ixazomib), so the model has training support for
# it; the structural screen caps how many boron atoms may appear.
GPDRP = AtomSet(
    name='gpdrp',
    atoms=('C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'B'),
    multivalent=('C', 'N', 'O', 'S', 'B'),
    atomic_numbers=frozenset({1, 5, 6, 7, 8, 9, 16, 17, 35}),
    mw_min=50.0,
    mw_max=900.0,
    min_atoms=5,
    max_atoms=65,
)

# Generic drug-like chemistry: GPDRP minus boron, with a tighter weight
# ceiling. Useful as an ablation against the GPDRP box.
DRUG = AtomSet(
    name='drug',
    atoms=('C', 'N', 'O', 'S', 'F', 'Cl', 'Br'),
    multivalent=('C', 'N', 'O', 'S'),
    atomic_numbers=frozenset({1, 6, 7, 8, 9, 16, 17, 35}),
    mw_min=50.0,
    mw_max=800.0,
    min_atoms=5,
    max_atoms=None,
)

_ATOM_SETS: Dict[str, AtomSet] = {s.name: s for s in (GPDRP, DRUG)}

DEFAULT_ATOM_SET = 'gpdrp'


def register_atom_set(atom_set: AtomSet, *, overwrite: bool = False) -> None:
    """Add a chemistry box to the registry so ``--atom-set <name>`` finds it."""
    if atom_set.name in _ATOM_SETS and not overwrite:
        raise ValueError(
            f"atom set '{atom_set.name}' is already registered; "
            f"pass overwrite=True to replace it."
        )
    _ATOM_SETS[atom_set.name] = atom_set


def available_atom_sets() -> Tuple[str, ...]:
    """Names of every registered chemistry box."""
    return tuple(sorted(_ATOM_SETS))


def get_atom_set(name: str) -> AtomSet:
    """Look up a chemistry box by name."""
    try:
        return _ATOM_SETS[name]
    except KeyError:
        raise ValueError(
            f"Unknown atom set '{name}'. Registered: {list(available_atom_sets())}"
        ) from None


def resolve_atom_set(atom_set: Union[str, AtomSet]) -> AtomSet:
    """Accept either a box or its name, and return the box.

    Lets every constructor in this package take ``atom_set='gpdrp'`` or a
    custom :class:`AtomSet` instance without the caller registering it first.
    """
    if isinstance(atom_set, AtomSet):
        return atom_set
    return get_atom_set(atom_set)
