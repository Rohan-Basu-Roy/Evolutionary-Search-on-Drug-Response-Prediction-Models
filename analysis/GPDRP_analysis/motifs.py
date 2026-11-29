"""
The motif vocabulary: what counts as a structural motif, and how to count it.

One definition, used by both the corpus vocabulary and the per-molecule
profile. If these two disagreed the profile could report a motif the
vocabulary has never heard of, and the comparison that makes either useful --
*does the training set contain this?* -- would be meaningless.

Two vocabularies, both enumerated mechanically. Neither involves a judgement
about which substructures matter, which is the point: a motif derived this way
supports a checkable claim about the model's training support rather than a
chemical opinion.

**element x bond**
    For every bond, the ``(element, element, bond order)`` triple with the
    elements sorted: ``B-B``, ``B=C``, ``C:C``, ``C-N``. Implicit hydrogens are
    counted as pseudo-bonds (``B-H``, ``C-H``). RDKit stores hydrogen as an
    atom property rather than a bond, and B-H is the single most prevalent
    motif in the molecules an unconstrained run converges on, so leaving it out
    would hide the main signal.

**rdkit.Chem.Fragments**
    Every ``fr_*`` functional-group counter RDKit ships, called directly rather
    than reimplemented, so the count is RDKit's and not an approximation of it.

Both are counted per molecule as occurrences, so a molecule with three C-N
bonds contributes 3 to ``C-N`` and 1 to the number of molecules containing it.
Those are different statistics and the vocabulary reports both.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import Fragments

RDLogger.DisableLog('rdApp.*')

#: Bond order -> the symbol used in a motif name.
BOND_SYMBOL: Dict[object, str] = {
    Chem.BondType.SINGLE: '-',
    Chem.BondType.DOUBLE: '=',
    Chem.BondType.TRIPLE: '#',
    Chem.BondType.AROMATIC: ':',
}

#: Symbol for a bond order outside the four above (dative, unspecified).
UNKNOWN_BOND = '?'

#: Every ``fr_*`` counter RDKit ships, in a fixed order.
FRAGMENT_COUNTERS: List[Tuple[str, Callable]] = sorted(
    (name, getattr(Fragments, name))
    for name in dir(Fragments)
    if name.startswith('fr_')
)

#: Vocabulary names, for grouping output.
ELEMENT_BOND = 'element_bond'
FRAGMENTS = 'fragments'
VOCABULARIES = (ELEMENT_BOND, FRAGMENTS)


def element_bond_counts(mol) -> Counter:
    """Count every ``element<bond>element`` motif in one molecule.

    Elements are sorted within each pair so ``C-N`` and ``N-C`` are one motif,
    not two.
    """
    counts: Counter = Counter()

    for bond in mol.GetBonds():
        begin = bond.GetBeginAtom().GetSymbol()
        end = bond.GetEndAtom().GetSymbol()
        low, high = sorted((begin, end))
        symbol = BOND_SYMBOL.get(bond.GetBondType(), UNKNOWN_BOND)
        counts[f'{low}{symbol}{high}'] += 1

    # Implicit hydrogens, which RDKit holds as a count on the heavy atom.
    for atom in mol.GetAtoms():
        n_hydrogens = atom.GetTotalNumHs()
        if n_hydrogens:
            low, high = sorted((atom.GetSymbol(), 'H'))
            counts[f'{low}-{high}'] += n_hydrogens

    return counts


def fragment_counts(mol) -> Counter:
    """Count every RDKit functional-group fragment in one molecule."""
    counts: Counter = Counter()
    for name, counter in FRAGMENT_COUNTERS:
        try:
            value = counter(mol)
        except Exception:
            # A counter that cannot run on this molecule contributes nothing;
            # one failing SMARTS should not lose the other 84.
            value = 0
        if value:
            counts[name] += value
    return counts


def motif_counts(mol) -> Dict[str, Counter]:
    """Both vocabularies for one molecule, keyed by vocabulary name."""
    return {
        ELEMENT_BOND: element_bond_counts(mol),
        FRAGMENTS: fragment_counts(mol),
    }


def motif_counts_from_smiles(
    smiles: str,
    strip_salts: bool = True,
) -> Optional[Dict[str, Counter]]:
    """Both vocabularies for a SMILES string. ``None`` if it cannot be parsed.

    Args:
        strip_salts: Reduce to the largest fragment first, matching how the
            corpus vocabulary was built. Without it a counterion's bonds would
            be counted as part of the molecule.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if strip_salts:
        fragments = Chem.GetMolFrags(mol, asMols=True)
        if len(fragments) > 1:
            mol = max(fragments, key=lambda f: f.GetNumHeavyAtoms())
    return motif_counts(mol)


def vocabulary_size() -> Dict[str, int]:
    """How large each vocabulary could be, before restricting to what is seen.

    The element-by-bond space is open-ended -- it grows with the elements a
    corpus happens to contain -- so only the fragment vocabulary has a fixed
    size.
    """
    return {FRAGMENTS: len(FRAGMENT_COUNTERS)}
