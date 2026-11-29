"""
Reading the GDSC2 dataset a GPDRP checkout was built from.

One place that knows the file layout -- ``cell_ge.txt``, ``drugsmile_GDSC.csv``
and ``drug_cl_ic.csv`` -- so the training-set listing and the molecule profiler
cannot drift into two different ideas of what the data says.

Matching a molecule to the dataset goes through RDKit canonical SMILES, not
string equality: the same compound written two different ways is the same
compound, and a profile that reported "no match" for a differently-written
bortezomib would be worse than useless.
"""

from __future__ import annotations

import csv
import sys
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def canonical(smiles: str) -> Optional[str]:
    """RDKit canonical SMILES, or ``None`` if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def _data_file(gpdrp_dir: Path, name: str) -> Path:
    path = Path(gpdrp_dir) / 'data' / name
    if not path.is_file():
        raise FileNotFoundError(f'No {name} in {Path(gpdrp_dir) / "data"}')
    return path


def load_cell_lines(gpdrp_dir: Path) -> List[str]:
    """Cell lines in the feature matrix, in column order.

    Order matters: GPDRP's cell-blind split is positional over this list.
    """
    with open(_data_file(gpdrp_dir, 'cell_ge.txt')) as handle:
        header = handle.readline().split()
    # Columns 0 and 1 are GENE_SYMBOLS and GENE_title.
    return header[2:]


def load_drugs(gpdrp_dir: Path) -> Tuple[Dict[str, int], List[str]]:
    """``(drug name -> index, SMILES by index)``.

    Mirrors ``preprocess.load_drug_smile``: a repeated name keeps its first
    index, so the first SMILES listed for a name is the one the model saw.
    """
    drug_index: Dict[str, int] = {}
    smiles: List[str] = []
    with open(_data_file(gpdrp_dir, 'drugsmile_GDSC.csv')) as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            name, smile = row[0], row[1]
            if name not in drug_index:
                drug_index[name] = len(drug_index)
            smiles.append(smile)
    return drug_index, smiles


def iter_measurements(gpdrp_dir: Path) -> Iterator[Tuple[str, str, float]]:
    """Yield every ``(drug name, cell line, ln IC50)`` row.

    The ``IC50`` column holds raw natural-log IC50 -- the span across GDSC2 is
    -8.64 to +13.09 -- so these are directly comparable with what the model
    predicts after its inverse transform. No squashing is applied here.
    """
    with open(_data_file(gpdrp_dir, 'drug_cl_ic.csv')) as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                yield row[0], row[1], float(row[2])
            except ValueError:
                continue


def group_by_cell_line(
    gpdrp_dir: Path,
    drug_index: Dict[str, int],
    cell_lines: List[str],
) -> 'OrderedDict[str, List[Tuple[str, float]]]':
    """Usable measurements grouped by cell line, in first-appearance order.

    A pair survives only if both its drug and its cell line have features --
    the same condition ``preprocess.py`` applies before splitting.
    """
    known_cells = set(cell_lines)
    by_cell: 'OrderedDict[str, List[Tuple[str, float]]]' = OrderedDict()
    for drug, cell, value in iter_measurements(gpdrp_dir):
        if drug in drug_index and cell in known_cells:
            by_cell.setdefault(cell, []).append((drug, value))
    return by_cell


@lru_cache(maxsize=4)
def _measurement_table(
    gpdrp_dir_str: str,
) -> Dict[Tuple[str, str], List[float]]:
    """``(drug, cell line) -> every measured ln IC50`` for that pair.

    A list, not a mean: 3,202 GDSC2 pairs were measured twice, and the two
    values differ by a median of 1.19 log units. Collapsing them to one number
    would hide disagreement the size of the effects being chased.
    """
    table: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for drug, cell, value in iter_measurements(Path(gpdrp_dir_str)):
        table[(drug, cell)].append(value)
    return dict(table)


@lru_cache(maxsize=4)
def _canonical_index(gpdrp_dir_str: str) -> Dict[str, List[str]]:
    """``canonical SMILES -> drug name(s)`` for the dataset's molecules."""
    drug_index, smiles_by_index = load_drugs(Path(gpdrp_dir_str))
    index: Dict[str, List[str]] = defaultdict(list)
    for name, position in drug_index.items():
        key = canonical(smiles_by_index[position])
        if key is not None:
            index[key].append(name)
    return dict(index)


def find_drug(gpdrp_dir: Path, smiles: str) -> List[str]:
    """Names this molecule goes by in the dataset, matched canonically.

    Empty when the molecule is not in GDSC2 -- which is the normal case for
    anything a search invented.
    """
    key = canonical(smiles)
    if key is None:
        return []
    return list(_canonical_index(str(gpdrp_dir)).get(key, []))


def measured_values(
    gpdrp_dir: Path,
    drug_name: str,
    cell_line: str,
) -> List[float]:
    """Every measured ln(IC50) for this (drug, cell line) pair. Empty if none."""
    return list(_measurement_table(str(gpdrp_dir)).get((drug_name, cell_line), []))


def lookup(
    gpdrp_dir: Path,
    smiles: str,
    cell_line: str,
) -> Tuple[Optional[str], List[float]]:
    """Find this molecule in GDSC2 and return its values for one cell line.

    Returns:
        ``(drug name, values)``. The name is ``None`` when the molecule is not
        in the dataset at all; the list is empty when it is in the dataset but
        was never measured against this cell line. Those are different
        answers and a caller should say so differently.
    """
    names = find_drug(gpdrp_dir, smiles)
    if not names:
        return None, []
    # A canonical SMILES mapping to several names is a dataset alias; take the
    # first that actually has a measurement here.
    for name in names:
        values = measured_values(gpdrp_dir, name, cell_line)
        if values:
            return name, values
    return names[0], []


# ── the chemistry corpus ─────────────────────────────────────────────────────
#
# The drug list as a set of distinct molecular STRUCTURES, which is not the
# same as the set of dataset rows. Three reductions, each with a reason:
#
#   215 rows
#    -> 213  platinum complexes dropped
#    -> 211  salts reduced to parent, duplicate structures merged
#
# 211 is the corpus every structural statement about GDSC2 in this project is
# made against, including the motif screen's calibration.

#: Platinum coordination complexes. A topological fingerprint or a bond-motif
#: vocabulary cannot represent a metal coordination sphere: cisplatin's largest
#: fragment is [Cl][Pt][Cl], and salt-stripping oxaliplatin discards the
#: platinum entirely. Whatever they contribute is an artifact of that mangling
#: rather than a fact about the compound.
PLATINUM_COMPLEXES = ('Cisplatin', 'Oxaliplatin')


def parent_fragment(mol):
    """The largest fragment by heavy-atom count.

    Seven GDSC2 entries are recorded as salts (HCl, mesylate, bromide). The
    counterion is not part of the drug, and counting its bonds or its
    functional groups would describe the formulation rather than the molecule.
    """
    fragments = Chem.GetMolFrags(mol, asMols=True)
    if len(fragments) <= 1:
        return mol
    return max(fragments, key=lambda f: f.GetNumHeavyAtoms())


def load_corpus(
    gpdrp_dir: Path,
    strip_salts: bool = True,
    dedup: bool = True,
    exclude: Sequence[str] = PLATINUM_COMPLEXES,
) -> Tuple[List[Tuple[str, str, Any]], Dict[str, Any]]:
    """The GDSC2 drugs as distinct structures.

    Args:
        strip_salts: Reduce each entry to its largest fragment.
        dedup: Merge entries that are the same structure. Two GDSC2 pairs are
            the same compound listed as free base and salt -- Afuresertib /
            GSK2110183B, and GSK-LSD1 / GSK-LSD1-2HCl.
        exclude: Drop these by name. Pass ``()`` to keep everything, e.g. to
            reproduce a count taken over all 215 rows.

    Returns:
        ``(records, info)`` where records is ``[(name, canonical SMILES, mol)]``
        and info says exactly what was dropped, so a count is never
        unexplained.
    """
    drug_index, smiles_by_index = load_drugs(Path(gpdrp_dir))
    excluded_names = {name.strip().lower() for name in (exclude or ())}

    records: List[Tuple[str, str, Any]] = []
    info: Dict[str, Any] = {
        'n_rows': len(drug_index),
        'excluded_by_name': [],
        'unparseable': [],
        'salts_stripped': [],
        'duplicates_dropped': [],
    }
    seen: Dict[str, str] = {}

    for name, position in drug_index.items():
        if name.strip().lower() in excluded_names:
            info['excluded_by_name'].append(name)
            continue

        mol = Chem.MolFromSmiles(smiles_by_index[position])
        if mol is None:
            info['unparseable'].append(name)
            continue

        if strip_salts:
            parent = parent_fragment(mol)
            if parent.GetNumAtoms() != mol.GetNumAtoms():
                info['salts_stripped'].append(name)
            mol = parent

        key = Chem.MolToSmiles(mol)
        if dedup and key in seen:
            info['duplicates_dropped'].append((name, seen[key]))
            continue
        seen[key] = name
        records.append((name, key, mol))

    info['n_kept'] = len(records)
    return records, info


def describe_corpus(info: Dict[str, Any]) -> List[str]:
    """Render what ``load_corpus`` dropped, as report lines."""
    lines = [f"{info['n_kept']} distinct structures, from {info['n_rows']} dataset rows"]
    if info['excluded_by_name']:
        lines.append(f"  excluded by name ({len(info['excluded_by_name'])}): "
                     f"{', '.join(info['excluded_by_name'])}"
                     f"  [metal coordination spheres are not representable here]")
    if info['unparseable']:
        lines.append(f"  unparseable ({len(info['unparseable'])}): "
                     f"{', '.join(info['unparseable'])}")
    if info['salts_stripped']:
        lines.append(f"  salts reduced to parent ({len(info['salts_stripped'])}): "
                     f"{', '.join(n.strip() for n in info['salts_stripped'])}")
    if info['duplicates_dropped']:
        lines.append(f"  duplicate structures merged ({len(info['duplicates_dropped'])}):")
        for dropped, kept in info['duplicates_dropped']:
            lines.append(f"      {dropped.strip()}  ==  {kept.strip()}")
    return lines
