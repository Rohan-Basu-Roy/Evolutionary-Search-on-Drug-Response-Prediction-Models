"""
Fragment-based crossover.

Each parent is cut at one random non-ring single bond, one fragment is taken
from each, and the two are joined. Cutting only acyclic single bonds keeps
rings intact, so offspring inherit whole ring systems from their parents rather
than arriving with half an aromatic ring each.

Crossover is encoding-agnostic: it works on RDKit molecules, so it is written
once here and reused by every encoding. An encoding that is not SMILES decodes
its parents to SMILES, crosses them, and re-encodes the child.
"""

from __future__ import annotations

import random
from typing import Optional, Union

from rdkit import Chem, RDLogger

from .atom_sets import AtomSet, resolve_atom_set
from .mutation import MoleculeMutator

RDLogger.DisableLog('rdApp.*')


def _join_fragments(
    frag_a: Chem.Mol,
    frag_b: Chem.Mol,
    bond_type: Chem.BondType = Chem.BondType.SINGLE,
) -> Optional[str]:
    """Bond two fragments together at their cut sites.

    ``Chem.FragmentOnBonds`` marks each cut with a dummy atom (atomic number
    0). This finds the real atom next to the dummy in each fragment, combines
    the two molecules, bonds those atoms, and strips the dummies.

    Returns canonical SMILES, or ``None`` if the join cannot be made.
    """
    dummies_a = [a.GetIdx() for a in frag_a.GetAtoms() if a.GetAtomicNum() == 0]
    dummies_b = [a.GetIdx() for a in frag_b.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies_a or not dummies_b:
        return None

    neighbors_a = frag_a.GetAtomWithIdx(dummies_a[0]).GetNeighbors()
    neighbors_b = frag_b.GetAtomWithIdx(dummies_b[0]).GetNeighbors()
    if not neighbors_a or not neighbors_b:
        return None

    attach_a = neighbors_a[0].GetIdx()
    attach_b = neighbors_b[0].GetIdx()
    # CombineMols concatenates index spaces, so every index from frag_b shifts
    # by the size of frag_a.
    offset = frag_a.GetNumAtoms()

    rw = Chem.RWMol(Chem.CombineMols(frag_a, frag_b))
    rw.AddBond(attach_a, attach_b + offset, bond_type)

    # Highest index first: removing an atom renumbers everything above it.
    for dummy_idx in sorted([dummies_a[0], dummies_b[0] + offset], reverse=True):
        rw.RemoveAtom(dummy_idx)

    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


class MoleculeCrossover:
    """Recombines two molecules by swapping fragments.

    Args:
        atom_set: Chemistry box, or the name of a registered one, used to
            validate offspring.
        max_attempts: How many (cut site, cut site, fragment choice) draws to
            try before giving up. Most failures are a join that cannot
            sanitize, and a different cut usually succeeds, so retrying is
            much cheaper than discarding the pairing.
    """

    def __init__(self, atom_set: Union[str, AtomSet] = 'gpdrp', max_attempts: int = 10):
        self.atom_set = resolve_atom_set(atom_set)
        self.validator = MoleculeMutator(atom_set=self.atom_set)
        self.allowed_bond_types = self.validator.allowed_bond_types
        self.max_attempts = max_attempts

    def crossover(self, smiles1: str, smiles2: str) -> Optional[str]:
        """Return one offspring as canonical SMILES, or ``None`` on failure.

        Fails when either parent cannot be parsed, when a parent has no acyclic
        single bond to cut (a lone fused ring system, say), or when no attempt
        produced a molecule that passes the chemistry box.
        """
        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)
        if mol1 is None or mol2 is None:
            return None

        cuttable1 = self._cuttable_bonds(mol1)
        cuttable2 = self._cuttable_bonds(mol2)
        if not cuttable1 or not cuttable2:
            return None

        for _ in range(self.max_attempts):
            frags1 = Chem.GetMolFrags(
                Chem.FragmentOnBonds(mol1, [random.choice(cuttable1)]), asMols=True
            )
            frags2 = Chem.GetMolFrags(
                Chem.FragmentOnBonds(mol2, [random.choice(cuttable2)]), asMols=True
            )
            # A cut that did not actually separate the molecule (it closed a
            # ring we failed to exclude) yields one piece; nothing to swap.
            if len(frags1) < 2 or len(frags2) < 2:
                continue

            child = _join_fragments(
                random.choice(frags1),
                random.choice(frags2),
                random.choice(self.allowed_bond_types),
            )
            if child and self.validator.validate(child):
                return child

        return None

    @staticmethod
    def _cuttable_bonds(mol: Chem.Mol) -> list:
        """Acyclic single bonds -- the only ones safe to cut.

        Cutting a ring bond would hand a fragment an unsatisfiable valence or
        an opened aromatic system, which the sanitizer rejects.
        """
        return [
            b.GetIdx() for b in mol.GetBonds()
            if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing()
        ]
