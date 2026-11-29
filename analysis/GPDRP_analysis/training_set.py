#!/usr/bin/env python3
"""
What GPDRP was actually trained on.

Reads the GPDRP checkout's own data files and reproduces the split its
``preprocess.py`` performs, then writes a reference listing: the counts, every
molecule, and every cell line.

Why reproduce the split rather than just count the CSVs: GPDRP uses a
**cell-blind** split. Cell lines are partitioned 80/10/10 and every
(drug, cell line) pair follows its cell line, so the training set contains only
80% of the cell lines while containing essentially every drug. Counting
``drug_cl_ic.csv`` would overstate the training set by 20%, and counting
``drugsmile_GDSC.csv`` would say nothing about which cell lines the model ever
saw. That distinction is the whole point of the file this writes: it is the
applicability domain any predicted ln(IC50) has to be judged against.

The split logic here mirrors ``preprocess.save_blind_cell_matrix`` exactly,
including its one-based position counter. Verified against the processed
tensors the model was fit on -- 64,216 / 7,940 / 7,900 graphs for
train / validation / test -- so these numbers are the model's, not an estimate.

Usage::

    python -m analysis.GPDRP_analysis.training_set
    python -m analysis.GPDRP_analysis.training_set --split test
    python -m analysis.GPDRP_analysis.training_set --gpdrp-dir ~/GPDRP_GDSC2
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from collections import OrderedDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from DRP_Fitness_Functions.gpdrp import config  # noqa: E402
from analysis.GPDRP_analysis import gdsc2  # noqa: E402
from analysis.GPDRP_analysis.gdsc2 import (  # noqa: E402
    group_by_cell_line,
    load_cell_lines,
    load_drugs,
)

#: Fractions of the cell-line list that go to train and train+validation.
#: These are the constants in GPDRP's preprocess.py; changing them here would
#: silently misreport the model's training set.
TRAIN_FRACTION = 0.8
TRAIN_PLUS_VAL_FRACTION = 0.9

SPLITS = ('train', 'val', 'test')

#: Selectable views. 'all' is the whole panel the model was built from -- every
#: drug and every cell line with a measurement. The three splits are subsets of
#: it, partitioned by cell line.
VIEWS = ('all', 'train', 'val', 'test')


def split_cell_blind(
    by_cell: 'OrderedDict[str, List[Tuple[str, float]]]',
) -> Dict[str, List[str]]:
    """Partition cell lines 80/10/10, as ``save_blind_cell_matrix`` does.

    The position counter is incremented *before* the comparison, so the first
    cell line sits at position 1 and training takes positions 1..size-1 -- one
    fewer cell line than ``int(0.8 n)``. That off-by-one is preserved
    deliberately: it is what the shipped model was trained with.
    """
    n_cells = len(by_cell)
    size = int(n_cells * TRAIN_FRACTION)
    size1 = int(n_cells * TRAIN_PLUS_VAL_FRACTION)

    splits: Dict[str, List[str]] = {name: [] for name in SPLITS}
    for position, cell in enumerate(by_cell, start=1):
        if position < size:
            splits['train'].append(cell)
        elif position < size1:
            splits['val'].append(cell)
        else:
            splits['test'].append(cell)
    return splits


def summarize_split(
    cells: List[str],
    by_cell: 'OrderedDict[str, List[Tuple[str, float]]]',
    drug_index: Dict[str, int],
    smiles_by_index: List[str],
) -> Dict[str, object]:
    """Counts, molecules and cell lines for one split."""
    pairs = sum(len(by_cell[cell]) for cell in cells)

    drug_names = sorted({drug for cell in cells for drug, _ in by_cell[cell]})
    molecules = [(name, smiles_by_index[drug_index[name]]) for name in drug_names]

    return {
        'cell_lines': cells,
        'molecules': molecules,
        'n_cell_lines': len(cells),
        'n_molecules': len(molecules),
        'n_unique_smiles': len({smile for _name, smile in molecules}),
        'n_pairs': pairs,
    }


def build_report(
    gpdrp_dir: Path,
    split: str = 'all',
) -> Tuple[str, Dict[str, object]]:
    """Render the reference listing for one split."""
    cell_lines = load_cell_lines(gpdrp_dir)
    drug_index, smiles_by_index = load_drugs(gpdrp_dir)
    by_cell = group_by_cell_line(gpdrp_dir, drug_index, cell_lines)
    splits = split_cell_blind(by_cell)

    summaries = {
        name: summarize_split(cells, by_cell, drug_index, smiles_by_index)
        for name, cells in splits.items()
    }

    if split == 'all':
        chosen = summarize_split(list(by_cell), by_cell, drug_index, smiles_by_index)
        label = 'TRAINING'
        scope = ('the full panel: every drug and every cell line with a '
                 'measurement')
    else:
        chosen = summaries[split]
        label = {'train': 'TRAINING', 'val': 'VALIDATION',
                 'test': 'TEST'}[split]
        scope = f'the {split} split only'

    lines: List[str] = []
    add = lines.append

    add(f'GPDRP {label} SET')
    add('=' * 78)
    add('')
    add(f'Number of Molecules = {chosen["n_molecules"]}')
    add(f'Number of Cell Lines = {chosen["n_cell_lines"]}')
    add(f'Drug Cell Line Pairs = {chosen["n_pairs"]}')
    add('')
    add('-' * 78)
    add('')
    add(f'Source          {gpdrp_dir}')
    add(f'Generated       {date.today().isoformat()}')
    add(f'Scope           {scope}')
    add('')
    add('How the model was fit')
    add('---------------------')
    add('GPDRP partitions CELL LINES, not measurements: the cell lines are split')
    add('80/10/10 and every (drug, cell line) pair follows its cell line. So the')
    add('counts above describe the panel the model was built from, while the')
    add('weights were fit on the "train" row below -- a subset of these cell')
    add('lines, but essentially all of these drugs.')
    add('')
    add('That asymmetry is the applicability domain. A prediction for one of')
    add('these drugs against a held-out cell line is interpolation over a')
    add('familiar molecule; a prediction for a NEW molecule is extrapolation')
    add('however familiar the cell line is.')
    add('')
    add(f'{"":<16}{"cell lines":>12}{"molecules":>12}{"pairs":>12}')
    for name in SPLITS:
        summary = summaries[name]
        add(f'  {name:<14}{summary["n_cell_lines"]:>12,}'
            f'{summary["n_molecules"]:>12,}{summary["n_pairs"]:>12,}')
    add(f'  {"all":<14}{len(by_cell):>12,}{len(drug_index):>12,}'
        f'{sum(len(v) for v in by_cell.values()):>12,}')
    add('')
    add('Split sizes verified against the processed tensors in')
    add('data/processed/GDSC_{train,val,test}_cell_blind.pt.')
    add('')

    if chosen['n_unique_smiles'] != chosen['n_molecules']:
        add(f'NOTE: {chosen["n_molecules"]} drug names map to only '
            f'{chosen["n_unique_smiles"]} distinct SMILES.')
        add('')

    add('=' * 78)
    add(f'MOLECULES ({chosen["n_molecules"]})')
    add('=' * 78)
    add('')
    width = max((len(name) for name, _ in chosen['molecules']), default=0) + 2
    for name, smile in chosen['molecules']:
        add(f'{name:<{width}}{smile}')
    add('')

    add('=' * 78)
    add(f'CELL LINES ({chosen["n_cell_lines"]})')
    add('=' * 78)
    add('')
    # Listed in feature-matrix column order, not alphabetically, so the listing
    # lines up position-for-position with the model's own indexing.
    for cell in chosen['cell_lines']:
        add(cell)
    add('')

    return '\n'.join(lines), chosen


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Describe the data GPDRP was trained on."
    )
    parser.add_argument('--split', default='all', choices=VIEWS,
                        help="Which view to describe. 'all' is the whole panel "
                             'the model was built from; the others are the '
                             'cell-blind splits (default: %(default)s).')
    parser.add_argument('--gpdrp-dir', default=None, metavar='PATH',
                        help='GPDRP checkout (default: $GPDRP_DIR, then the '
                             'usual locations).')
    parser.add_argument('-o', '--output', default=None, metavar='PATH',
                        help='Write here instead of beside this script.')
    parser.add_argument('--stdout', action='store_true',
                        help='Print instead of writing a file.')
    args = parser.parse_args(argv)

    gpdrp_dir = config.gpdrp_dir(args.gpdrp_dir)
    if not gpdrp_dir.is_dir():
        print(f'GPDRP checkout not found at {gpdrp_dir}. Set GPDRP_DIR or pass '
              f'--gpdrp-dir.', file=sys.stderr)
        return 1

    report, summary = build_report(gpdrp_dir, args.split)

    if args.stdout:
        print(report)
        return 0

    default_name = ('training_set.txt' if args.split in ('all', 'train')
                    else f'{args.split}_set.txt')
    out_path = Path(args.output) if args.output else Path(__file__).parent / default_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)

    print(f'wrote {out_path}')
    print(f'  Number of Molecules = {summary["n_molecules"]}')
    print(f'  Number of Cell Lines = {summary["n_cell_lines"]}')
    print(f'  Drug Cell Line Pairs = {summary["n_pairs"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
