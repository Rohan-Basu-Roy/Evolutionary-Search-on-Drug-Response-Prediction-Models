#!/usr/bin/env python3
"""
List the structural motifs in one molecule, with counts.

    python -m analysis.GPDRP_analysis.motif_profile "CC(=O)Nc1ccccc1"
    python -m analysis.GPDRP_analysis.motif_profile "<smiles>" --vs-gdsc2

Output is one ``motif: count`` line per motif, grouped by vocabulary and
ordered by count.

``--vs-gdsc2`` adds what makes the count mean something: how many of the 211
GDSC2 training drugs contain each motif. A motif in no training drug, or in
one, is where a GPDRP prediction for this molecule has the least evidence
behind it -- an unconstrained run converged on boron oligomers precisely
because B-C and B-O are each supported by a single compound.

The motif definition is shared with
:mod:`analysis.GPDRP_analysis.motif_vocabulary`, so counts here and support
figures there are always about the same thing.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from DRP_Fitness_Functions.gpdrp import config  # noqa: E402
from analysis.GPDRP_analysis import gdsc2, motifs  # noqa: E402
from analysis.GPDRP_analysis.motif_vocabulary import (  # noqa: E402
    VOCAB_LABELS,
    build_vocabulary,
)

#: Where the prebuilt vocabulary lands, so the comparison does not have to
#: re-read the whole dataset on every call.
VOCABULARY_CSV = Path(__file__).parent / 'motif_vocabulary.csv'


def load_support(
    gpdrp_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, int]], int]:
    """``({vocabulary: {motif: n_drugs}}, corpus size)`` for GDSC2.

    Reads the prebuilt CSV when it is there and rebuilds from the dataset when
    it is not, so the comparison works before anyone has run the vocabulary
    script.
    """
    if VOCABULARY_CSV.is_file():
        support: Dict[str, Dict[str, int]] = {
            name: {} for name in motifs.VOCABULARIES
        }
        corpus_size = 0
        with open(VOCABULARY_CSV) as handle:
            for row in csv.DictReader(handle):
                vocabulary = row['vocabulary']
                if vocabulary in support:
                    support[vocabulary][row['motif']] = int(row['n_molecules'])
                corpus_size = int(row['n_corpus'])
        if corpus_size:
            return support, corpus_size

    records, _info = gdsc2.load_corpus(config.gpdrp_dir(
        str(gpdrp_dir) if gpdrp_dir else None))
    vocabulary = build_vocabulary(records)
    return (
        {name: {motif: row['n_molecules'] for motif, row in table.items()}
         for name, table in vocabulary.items()},
        len(records),
    )


def profile(smiles: str, strip_salts: bool = True) -> Dict[str, Dict[str, int]]:
    """``{vocabulary: {motif: count}}`` for one molecule.

    Raises:
        ValueError: if RDKit cannot parse the SMILES.
    """
    counts = motifs.motif_counts_from_smiles(smiles, strip_salts=strip_salts)
    if counts is None:
        raise ValueError(f'RDKit could not parse SMILES: {smiles}')
    return {name: dict(counter) for name, counter in counts.items()}


def _ordered(counts: Dict[str, int]) -> List[Tuple[str, int]]:
    """Most frequent first, ties broken by name."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def render(
    smiles: str,
    counts: Dict[str, Dict[str, int]],
    support: Optional[Dict[str, Dict[str, int]]] = None,
    corpus_size: int = 0,
) -> str:
    lines: List[str] = []
    add = lines.append

    total = sum(len(group) for group in counts.values())
    add('=' * 78)
    add('MOTIFS')
    add('=' * 78)
    add('')
    add(f'  SMILES          {smiles}')
    add(f'  Distinct motifs {total}  ('
        + ', '.join(f'{len(counts[name])} {VOCAB_LABELS[name].split(" (")[0].lower()}'
                    for name in motifs.VOCABULARIES)
        + ')')
    add('')

    unsupported: List[str] = []

    for name in motifs.VOCABULARIES:
        group = counts[name]
        if not group:
            continue
        add('-' * 78)
        add(f'{VOCAB_LABELS[name]}  ({len(group)} motifs)')
        add('-' * 78)
        width = max(len(motif) for motif in group) + 2
        for motif, count in _ordered(group):
            line = f'  {motif + ":":<{width}}{count}'
            if support is not None:
                n_drugs = support.get(name, {}).get(motif, 0)
                if n_drugs == 0:
                    line = f'{line:<34}NOT IN GDSC2'
                    unsupported.append(motif)
                else:
                    note = f'in {n_drugs}/{corpus_size} GDSC2 drugs'
                    if n_drugs <= 2:
                        note += '   <- single-compound support'
                        unsupported.append(motif)
                    line = f'{line:<34}{note}'
            add(line)
        add('')

    if support is not None:
        add('=' * 78)
        if unsupported:
            add(f'{len(unsupported)} motif(s) with little or no training support:')
            add(f'  {", ".join(unsupported)}')
            add('')
            add('GPDRP has seen these in at most two of its training drugs, so a')
            add('prediction that depends on them is extrapolation. This is the')
            add('condition the motif screen exists to catch.')
        else:
            add('Every motif in this molecule appears in at least three GDSC2')
            add('training drugs.')
        add('')

    return '\n'.join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='List the structural motifs in a molecule, with counts.'
    )
    parser.add_argument('smiles', help='The molecule to analyse.')
    parser.add_argument(
        '--vs-gdsc2', action='store_true',
        help='Also report how many of the 211 GDSC2 training drugs contain '
             'each motif, and flag the ones with little or no support.',
    )
    parser.add_argument(
        '--keep-salts', action='store_true',
        help='Count the whole input including counterions. Off by default, '
             'matching how the GDSC2 vocabulary was built.',
    )
    parser.add_argument('--gpdrp-dir', default=None, metavar='PATH',
                        help='GPDRP checkout, if the vocabulary must be rebuilt.')
    parser.add_argument('--json', dest='as_json', action='store_true',
                        help='Emit JSON instead of text.')
    args = parser.parse_args(argv)

    try:
        counts = profile(args.smiles, strip_salts=not args.keep_salts)
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1

    support, corpus_size = (None, 0)
    if args.vs_gdsc2:
        support, corpus_size = load_support(
            Path(args.gpdrp_dir) if args.gpdrp_dir else None)

    if args.as_json:
        payload: Dict[str, Any] = {'smiles': args.smiles, 'motifs': counts}
        if support is not None:
            payload['gdsc2_support'] = {
                name: {motif: support.get(name, {}).get(motif, 0)
                       for motif in group}
                for name, group in counts.items()
            }
            payload['gdsc2_corpus_size'] = corpus_size
        print(json.dumps(payload, indent=2))
    else:
        print(render(args.smiles, counts, support, corpus_size))
    return 0


if __name__ == '__main__':
    sys.exit(main())
