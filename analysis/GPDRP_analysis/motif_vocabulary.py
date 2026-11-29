#!/usr/bin/env python3
"""
Build the motif vocabulary of the GDSC2 drugs GPDRP was trained on.

    python -m analysis.GPDRP_analysis.motif_vocabulary

Writes ``motif_vocabulary.txt`` (readable) and ``motif_vocabulary.csv``
(machine-readable) next to this file.

Every motif is reported with both of the statistics that matter, because they
answer different questions and diverge sharply for rare motifs:

``present in N/211``
    How many distinct drugs contain the motif at all. This is the one that
    says whether the surrogate has training support for a structure. A motif
    present in one drug is supported by a single compound, which is the
    condition that let an unconstrained run drive straight at boron: GDSC2 has
    exactly one boron-bearing drug.

``mean per molecule containing it``
    How many times it appears *when* it appears. A motif in every drug at
    twenty copies each is a different thing from one in every drug once.

The corpus is the 211 distinct structures, not the 215 dataset rows -- see
:func:`analysis.GPDRP_analysis.gdsc2.load_corpus` for what is dropped and why.
Pass ``--all-rows`` to count over everything instead.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from DRP_Fitness_Functions.gpdrp import config  # noqa: E402
from analysis.GPDRP_analysis import gdsc2, motifs  # noqa: E402

VOCAB_LABELS = {
    motifs.ELEMENT_BOND: 'ELEMENT x BOND',
    motifs.FRAGMENTS: 'FUNCTIONAL GROUPS (rdkit.Chem.Fragments)',
}

CSV_COLUMNS = (
    'motif', 'vocabulary', 'n_molecules', 'n_corpus', 'fraction_molecules',
    'total_occurrences', 'mean_per_molecule_present', 'median_per_molecule_present',
    'mean_over_corpus', 'max_in_one_molecule', 'max_molecule',
)


def build_vocabulary(records: List) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Tabulate every motif over a corpus of ``(name, smiles, mol)`` records.

    Returns ``{vocabulary: {motif: statistics}}``.
    """
    n_corpus = len(records)
    # Per motif: the count in each molecule that contains it, kept so the
    # conditional mean and median are over the right denominator.
    occurrences: Dict[str, Dict[str, List[int]]] = {
        name: defaultdict(list) for name in motifs.VOCABULARIES
    }
    holders: Dict[str, Dict[str, List[str]]] = {
        name: defaultdict(list) for name in motifs.VOCABULARIES
    }

    for name, _smiles, mol in records:
        for vocabulary, counts in motifs.motif_counts(mol).items():
            for motif, count in counts.items():
                occurrences[vocabulary][motif].append(count)
                holders[vocabulary][motif].append(name)

    vocabulary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name in motifs.VOCABULARIES:
        table: Dict[str, Dict[str, Any]] = {}
        for motif, counts in occurrences[name].items():
            peak = max(counts)
            peak_molecule = holders[name][motif][counts.index(peak)]
            table[motif] = {
                'motif': motif,
                'vocabulary': name,
                'n_molecules': len(counts),
                'n_corpus': n_corpus,
                'fraction_molecules': len(counts) / n_corpus,
                'total_occurrences': sum(counts),
                'mean_per_molecule_present': statistics.mean(counts),
                'median_per_molecule_present': statistics.median(counts),
                'mean_over_corpus': sum(counts) / n_corpus,
                'max_in_one_molecule': peak,
                'max_molecule': peak_molecule.strip(),
            }
        vocabulary[name] = table
    return vocabulary


def _sorted_rows(table: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Most widespread motifs first; ties broken by name for a stable file."""
    return sorted(
        table.values(),
        key=lambda row: (-row['n_molecules'], -row['total_occurrences'], row['motif']),
    )


def render(
    vocabulary: Dict[str, Dict[str, Dict[str, Any]]],
    info: Dict[str, Any],
    gpdrp_dir: Path,
) -> str:
    lines: List[str] = []
    add = lines.append

    total_motifs = sum(len(table) for table in vocabulary.values())

    add('GDSC2 MOTIF VOCABULARY')
    add('=' * 78)
    add('')
    add(f'Number of Motifs = {total_motifs}')
    for name in motifs.VOCABULARIES:
        add(f'  {VOCAB_LABELS[name]} = {len(vocabulary[name])}')
    add('')
    add('-' * 78)
    add('')
    add(f'Source          {gpdrp_dir}')
    add(f'Generated       {date.today().isoformat()}')
    add('')
    for line in gdsc2.describe_corpus(info):
        add(line)
    add('')
    add('Each line reads:')
    add('  motif: present in N/CORPUS molecules (PCT), TOTAL occurrences,')
    add('         mean MEAN per molecule containing it, max MAX in <drug>')
    add('')
    add('"present in" is the support question -- how many distinct drugs')
    add('contain this at all. A motif present in one or two drugs is supported')
    add('by one or two compounds, which is the condition that makes a surrogate')
    add('exploitable: GDSC2 has exactly one boron-bearing drug, and an')
    add('unconstrained run found it.')
    add('')
    add('"mean per molecule containing it" is conditional on presence, so it')
    add('is never below 1. The unconditional mean over the whole corpus is in')
    add('the CSV as mean_over_corpus.')
    add('')

    for name in motifs.VOCABULARIES:
        rows = _sorted_rows(vocabulary[name])
        add('=' * 78)
        add(f'{VOCAB_LABELS[name]} ({len(rows)} motifs)')
        add('=' * 78)
        add('')
        width = max((len(row['motif']) for row in rows), default=0) + 2
        for row in rows:
            add(
                f"{row['motif']:<{width}}"
                f"present in {row['n_molecules']}/{row['n_corpus']} molecules "
                f"({row['fraction_molecules'] * 100:.1f}%), "
                f"{row['total_occurrences']:,} occurrences, "
                f"mean {row['mean_per_molecule_present']:.2f} per molecule "
                f"containing it, "
                f"max {row['max_in_one_molecule']} in {row['max_molecule']}"
            )
        add('')

    # The motifs a single compound carries: the ones worth being suspicious of,
    # and the reason the motif screen exists at all.
    add('=' * 78)
    add('SINGLE-COMPOUND SUPPORT')
    add('=' * 78)
    add('')
    add('Motifs that occur in only one or two drugs. These are where a')
    add('prediction has the least evidence behind it.')
    add('')
    for name in motifs.VOCABULARIES:
        rare = [row for row in _sorted_rows(vocabulary[name])
                if row['n_molecules'] <= 2]
        add(f'{VOCAB_LABELS[name]}: {len(rare)} motif(s)')
        for row in rare:
            add(f"  {row['motif']:<22} {row['n_molecules']} drug(s): "
                f"{row['max_molecule']}"
                + (' and 1 other' if row['n_molecules'] == 2 else ''))
        add('')

    return '\n'.join(lines)


def write_csv(path: Path, vocabulary: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    rows: List[Dict[str, Any]] = []
    for name in motifs.VOCABULARIES:
        for row in _sorted_rows(vocabulary[name]):
            rows.append({
                key: (round(row[key], 6) if isinstance(row[key], float) else row[key])
                for key in CSV_COLUMNS
            })
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Build the motif vocabulary of the GDSC2 training drugs.'
    )
    parser.add_argument('--gpdrp-dir', default=None, metavar='PATH',
                        help='GPDRP checkout (default: $GPDRP_DIR).')
    parser.add_argument('--all-rows', action='store_true',
                        help='Count over all 215 dataset rows instead of the '
                             '211 distinct structures: keep the platinum '
                             'complexes, the salts and the duplicates.')
    parser.add_argument('-o', '--output', default=None, metavar='PATH',
                        help='Write the report here (default: '
                             'motif_vocabulary.txt beside this script).')
    parser.add_argument('--stdout', action='store_true',
                        help='Print instead of writing files.')
    args = parser.parse_args(argv)

    gpdrp_dir = config.gpdrp_dir(args.gpdrp_dir)
    if not gpdrp_dir.is_dir():
        print(f'GPDRP checkout not found at {gpdrp_dir}.', file=sys.stderr)
        return 1

    records, info = gdsc2.load_corpus(
        gpdrp_dir,
        strip_salts=not args.all_rows,
        dedup=not args.all_rows,
        exclude=() if args.all_rows else gdsc2.PLATINUM_COMPLEXES,
    )
    if not records:
        print('No molecules loaded.', file=sys.stderr)
        return 1

    vocabulary = build_vocabulary(records)
    report = render(vocabulary, info, gpdrp_dir)

    if args.stdout:
        print(report)
        return 0

    out_path = Path(args.output) if args.output \
        else Path(__file__).parent / 'motif_vocabulary.txt'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)
    csv_path = out_path.with_suffix('.csv')
    write_csv(csv_path, vocabulary)

    print(f'wrote {out_path}')
    print(f'wrote {csv_path}')
    for name in motifs.VOCABULARIES:
        print(f'  {VOCAB_LABELS[name]}: {len(vocabulary[name])} motifs')
    print(f'  corpus: {len(records)} molecules')
    return 0


if __name__ == '__main__':
    sys.exit(main())
