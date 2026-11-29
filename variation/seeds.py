"""
Base-molecule libraries for synthesising an initial population.

These are only used when a run needs more starting molecules than it was
given. The normal path for a GPDRP run is ``--initial-population-file``, which
supplies real compounds; this module covers the shortfall when that file holds
fewer molecules than mu, or when no file is passed at all.

A base molecule is not itself a population member: it is a scaffold that gets
5-15 random mutations applied before it is offered, so the library sets the
region of chemical space a synthesised population starts from.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Drug-like scaffolds: the ring systems and substituted aromatics that actually
# recur in medicinal chemistry. This is the right starting region for a
# surrogate fit on a drug-response panel.
DRUG_LIKE: Tuple[str, ...] = (
    'c1ccccc1',             # benzene
    'c1ccncc1',             # pyridine
    'c1ccoc1',              # furan
    'c1cc[nH]c1',           # pyrrole
    'c1ccsc1',              # thiophene
    'c1ccc2[nH]ccc2c1',     # indole
    'c1ccc2ncccc2c1',       # quinoline
    'C1CCNCC1',             # piperidine
    'C1CNCCN1',             # piperazine
    'C1CCOCC1',             # tetrahydropyran
    'c1ccc(O)cc1',          # phenol
    'c1ccc(N)cc1',          # aniline
    'c1ccc(F)cc1',          # fluorobenzene
    'c1ccc(Cl)cc1',         # chlorobenzene
    'c1ccc(Br)cc1',         # bromobenzene
    'c1ccc(S)cc1',          # thiophenol
    'c1cnc2ccccc2n1',       # quinazoline
    'c1ccc(-c2ccccc2)cc1',  # biphenyl
    'c1nc2ccccc2[nH]1',     # benzimidazole
    'CC(=O)Nc1ccccc1',      # acetanilide
)

# Small aliphatics. Retained because it is what the original code used for any
# atom set other than 'drug', so a run can be reproduced exactly by
# registering it for 'gpdrp'. Not a sensible default for a drug-response
# surrogate: every molecule here falls below the gpdrp 50 Da floor and has to
# be mutated up to size before it is usable at all.
SIMPLE_ALIPHATIC: Tuple[str, ...] = (
    'C',          # methane
    'CC',         # ethane
    'CCC',        # propane
    'CCCC',       # butane
    'CCO',        # ethanol
    'CCN',        # ethylamine
    'C=C',        # ethene
    'C=CC',       # propene
    'C1CC1',      # cyclopropane
    'C1CCC1',     # cyclobutane
    'C1CCCC1',    # cyclopentane
    'C1CCCCC1',   # cyclohexane
)

# Keyed by chemistry-box name. Boron-containing scaffolds are deliberately
# absent from the gpdrp library: boron is reachable by mutation, but seeding
# with it would push the starting population straight at the sparsest corner
# of the surrogate's training support.
_LIBRARIES: Dict[str, Tuple[str, ...]] = {
    'gpdrp': DRUG_LIKE,
    'drug': DRUG_LIKE,
}

DEFAULT_LIBRARY: Tuple[str, ...] = DRUG_LIKE


def register_base_library(
    atom_set_name: str,
    molecules: Tuple[str, ...],
    *,
    overwrite: bool = False,
) -> None:
    """Associate a base-molecule library with a chemistry box."""
    if atom_set_name in _LIBRARIES and not overwrite:
        raise ValueError(
            f"a base library is already registered for '{atom_set_name}'; "
            f"pass overwrite=True to replace it."
        )
    _LIBRARIES[atom_set_name] = tuple(molecules)


def base_molecules(atom_set_name: str) -> Tuple[str, ...]:
    """Base molecules for a chemistry box, falling back to drug-like."""
    return _LIBRARIES.get(atom_set_name, DEFAULT_LIBRARY)
