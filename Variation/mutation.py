"""
SMILES-level mutation operators and the molecule validator.

Seven operators act on an RDKit editable molecule and return canonical SMILES.
Each is deliberately small: it makes one local edit and lets RDKit's sanitizer
decide whether the result is a molecule at all. An operator that cannot apply
(no bonds to change, nothing left to delete) returns ``None`` rather than
raising, and the caller retries with a different operator.

Validation is separate from mutation on purpose: crossover and externally
supplied seed molecules go through the same :meth:`MoleculeMutator.validate`,
so every molecule entering a search has cleared one identical gate.
"""

from __future__ import annotations

import random
from typing import Dict, Optional, Tuple, Union

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from .atom_sets import MAX_VALENCE, AtomSet, resolve_atom_set

# Invalid intermediates are an expected, frequent outcome of random edits and
# are rejected downstream; RDKit's per-failure warnings would otherwise bury
# the run log at tens of thousands of evaluations.
RDLogger.DisableLog('rdApp.*')

# Operator identifiers. Integers rather than an enum because the per-operator
# success statistics are reported and persisted against these ids.
CHANGE_BOND = 1
ADD_ATOM_INLINE = 2
ADD_BRANCH = 3
DELETE_ATOM = 4
CHANGE_ATOM = 5
ADD_RING = 6
DELETE_RING = 7

# Order matters: the mutation-weight vector is built by iterating this mapping,
# so the names here are the keys a caller passes as ``mutation_weights``.
OPERATOR_NAMES: Dict[int, str] = {
    CHANGE_BOND: 'change_bond',
    ADD_ATOM_INLINE: 'add_atom_inline',
    ADD_BRANCH: 'add_branch',
    DELETE_ATOM: 'delete_atom',
    CHANGE_ATOM: 'change_atom',
    ADD_RING: 'add_ring',
    DELETE_RING: 'delete_ring',
}
OPERATOR_IDS: Tuple[int, ...] = tuple(sorted(OPERATOR_NAMES))


def _finalize(editable: Chem.RWMol) -> Optional[str]:
    """Sanitize an edited molecule and return canonical SMILES, else None.

    This is where chemically impossible edits die: a carbon given five bonds,
    an aromatic ring broken open, a valence that cannot be satisfied. Failure
    is the common case and is not an error.
    """
    try:
        mol = editable.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


class MoleculeMutator:
    """Applies single, local structural edits to a molecule given as SMILES.

    Args:
        atom_set: A chemistry box, or the name of a registered one. Determines
            which elements may be introduced, which may be inserted into a
            bond, and the size and weight window ``validate()`` enforces.
    """

    def __init__(self, atom_set: Union[str, AtomSet] = 'gpdrp'):
        self.atom_set = resolve_atom_set(atom_set)
        self.allowed_atoms = list(self.atom_set.atoms)
        self.multivalent_atoms = list(self.atom_set.multivalent)
        self.allowed_atomic_numbers = self.atom_set.atomic_numbers
        # Single and double only. Triple bonds are excluded here and rejected
        # again in validate(), so they cannot enter via any path.
        self.allowed_bond_types = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE]

    @property
    def atom_set_name(self) -> str:
        return self.atom_set.name

    def mutate(self, smiles: str, mutation_type: int) -> Optional[str]:
        """Apply one operator to ``smiles``.

        Returns canonical SMILES, or ``None`` if the operator did not apply or
        produced something RDKit refuses to sanitize. The result is *not*
        validated against the chemistry box -- callers pair this with
        :meth:`validate`.
        """
        if mutation_type not in OPERATOR_NAMES:
            raise ValueError(
                f"Unknown mutation type {mutation_type!r}. "
                f"Expected one of {list(OPERATOR_IDS)}."
            )

        mol = Chem.MolFromSmiles(smiles)
        # A disconnected parent has no single site to edit coherently, and
        # salts/counterions are rejected by validate() anyway.
        if not mol or len(Chem.GetMolFrags(mol)) > 1:
            return None
        rw = Chem.RWMol(mol)

        if mutation_type == CHANGE_BOND:
            return self._change_bond(rw)
        if mutation_type == ADD_ATOM_INLINE:
            return self._add_atom_inline(rw)
        if mutation_type == ADD_BRANCH:
            return self._add_branch(rw)
        if mutation_type == DELETE_ATOM:
            return self._delete_atom(rw)
        if mutation_type == CHANGE_ATOM:
            return self._change_atom(rw)
        if mutation_type == ADD_RING:
            return self._add_ring(rw)
        return self._delete_ring(rw)

    # ── operators ────────────────────────────────────────────────────────

    def _change_bond(self, rw: Chem.RWMol) -> Optional[str]:
        """Flip one bond between single and double."""
        bonds = list(rw.GetBonds())
        if not bonds:
            return None
        bond = random.choice(bonds)
        alternatives = [t for t in self.allowed_bond_types if t != bond.GetBondType()]
        if not alternatives:
            return None
        new_rw = Chem.RWMol(rw)
        new_rw.GetBondBetweenAtoms(
            bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ).SetBondType(random.choice(alternatives))
        return _finalize(new_rw)

    def _add_atom_inline(self, rw: Chem.RWMol) -> Optional[str]:
        """Splice a new atom into an existing bond, lengthening the skeleton.

        Draws only from the multivalent subset: the inserted atom needs two
        bonds, so a halogen here could never sanitize.
        """
        bonds = list(rw.GetBonds())
        if not bonds:
            return None
        bond = random.choice(bonds)
        begin_idx, end_idx = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        new_rw = Chem.RWMol(rw)
        new_idx = new_rw.AddAtom(Chem.Atom(random.choice(self.multivalent_atoms)))
        bond_in = random.choice(self.allowed_bond_types)
        bond_out = random.choice(self.allowed_bond_types)
        new_rw.RemoveBond(begin_idx, end_idx)
        new_rw.AddBond(begin_idx, new_idx, bond_in)
        new_rw.AddBond(new_idx, end_idx, bond_out)
        return _finalize(new_rw)

    def _add_branch(self, rw: Chem.RWMol) -> Optional[str]:
        """Hang a new atom off an existing one as a terminal substituent.

        Draws from the full element set, since a terminal position needs only
        one bond and halogens are valid substituents.
        """
        atoms = list(rw.GetAtoms())
        if not atoms:
            return None
        anchor = random.choice(atoms)
        new_rw = Chem.RWMol(rw)
        new_idx = new_rw.AddAtom(Chem.Atom(random.choice(self.allowed_atoms)))
        new_rw.AddBond(anchor.GetIdx(), new_idx, random.choice(self.allowed_bond_types))
        return _finalize(new_rw)

    def _delete_atom(self, rw: Chem.RWMol) -> Optional[str]:
        """Remove one heavy atom and the bonds to it."""
        atoms = [a for a in rw.GetAtoms() if a.GetSymbol() != 'H']
        if len(atoms) <= 1:
            return None
        new_rw = Chem.RWMol(rw)
        new_rw.RemoveAtom(random.choice(atoms).GetIdx())
        return _finalize(new_rw)

    def _change_atom(self, rw: Chem.RWMol) -> Optional[str]:
        """Retype one atom in place, keeping its bonds.

        Only elements whose maximum valence covers the bonds already attached
        are offered, so the common failure (swapping a four-bonded carbon for
        oxygen) never reaches the sanitizer.
        """
        atoms = [a for a in rw.GetAtoms() if a.GetSymbol() != 'H']
        if not atoms:
            return None
        atom = random.choice(atoms)
        current = atom.GetSymbol()
        bond_order_sum = sum(int(b.GetBondTypeAsDouble()) for b in atom.GetBonds())
        candidates = [
            s for s in self.allowed_atoms
            if s != current and MAX_VALENCE.get(s, 4) >= bond_order_sum
        ]
        if not candidates:
            return None
        new_rw = Chem.RWMol(rw)
        new_rw.GetAtomWithIdx(atom.GetIdx()).SetAtomicNum(
            Chem.GetPeriodicTable().GetAtomicNumber(random.choice(candidates))
        )
        return _finalize(new_rw)

    def _add_ring(self, rw: Chem.RWMol) -> Optional[str]:
        """Close a ring by bonding two currently unbonded atoms."""
        num_atoms = rw.GetNumAtoms()
        if num_atoms < 3:
            return None
        idx1, idx2 = random.sample(range(num_atoms), 2)
        if rw.GetBondBetweenAtoms(idx1, idx2) is not None:
            return None
        new_rw = Chem.RWMol(rw)
        new_rw.AddBond(idx1, idx2, random.choice(self.allowed_bond_types))
        return _finalize(new_rw)

    def _delete_ring(self, rw: Chem.RWMol) -> Optional[str]:
        """Open a ring by removing one of its bonds."""
        ring_bonds = [b for b in rw.GetBonds() if b.IsInRing()]
        if not ring_bonds:
            return None
        bond = random.choice(ring_bonds)
        new_rw = Chem.RWMol(rw)
        new_rw.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        return _finalize(new_rw)

    # ── validation ───────────────────────────────────────────────────────

    def validate(self, smiles: str, max_atoms: int = 30) -> bool:
        """Is this molecule inside the chemistry box?

        This is a cheap structural gate, not a drug-likeness or feasibility
        screen -- those run later, just before surrogate inference. Rejects:

        * disconnected structures, including salts and counterions
        * triple bonds
        * any element outside the box's atomic numbers
        * any atom carrying a formal charge
        * atom counts outside ``[min_atoms, atom_limit]``
        * molecular weights outside ``[mw_min, mw_max]``

        Args:
            max_atoms: Ceiling used only when the chemistry box does not set
                its own. The ``gpdrp`` box sets 65, so this argument has no
                effect there -- see :meth:`AtomSet.atom_limit`.
        """
        try:
            # Two cheap string rejects before paying for a parse. This runs
            # once per candidate across ~100k evaluations per seed.
            if '.' in smiles:
                return False
            if '#' in smiles:
                return False

            # Parse unsanitized first so a malformed string fails here rather
            # than inside the sanitizer.
            mol = Chem.MolFromSmiles(smiles, sanitize=False)
            if not mol:
                return False
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                return False

            # Fragments can survive a SMILES with no literal '.' in it.
            if len(Chem.GetMolFrags(mol)) > 1:
                return False

            for atom in mol.GetAtoms():
                # The authoritative element filter.
                if atom.GetAtomicNum() not in self.allowed_atomic_numbers:
                    return False
                # Charged species would need a counterion to be real, and the
                # surrogate is fit on neutral structures.
                if atom.GetFormalCharge() != 0:
                    return False

            for bond in mol.GetBonds():
                if bond.GetBondType() == Chem.BondType.TRIPLE:
                    return False

            num_atoms = mol.GetNumAtoms()
            if num_atoms > self.atom_set.atom_limit(max_atoms):
                return False
            if num_atoms < self.atom_set.min_atoms:
                return False

            mw = Descriptors.MolWt(mol)
            if mw < self.atom_set.mw_min or mw > self.atom_set.mw_max:
                return False

            return True
        except Exception:
            return False
