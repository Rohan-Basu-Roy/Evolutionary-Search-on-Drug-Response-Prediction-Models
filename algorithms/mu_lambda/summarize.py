#!/usr/bin/env python3
"""
Pull the best molecules out of finished runs.

Two outputs, because two questions get asked of a sweep:

``--best`` (default)
    One row per run: that seed's single best molecule. This is the table a
    multi-seed sweep appends to as each seed finishes.

``--top N``
    The N best distinct molecules from one run, for looking at what a search
    actually converged on rather than just how far it got.

Reads ``all_molecules_database.json``, which holds every molecule a run
evaluated. Molecules the fitness function rejected are skipped: they carry a
penalty fitness, not a prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: Fitness at or above this magnitude is a penalty marker, not a prediction.
PENALTY_THRESHOLD = 1e8

#: Columns written, in order. Missing keys come out blank rather than failing,
#: so a fitness function reporting a different descriptor set still summarizes.
COLUMNS = (
    'seed', 'run', 'smiles', 'objective', 'value', 'generation', 'natoms',
    'qed', 'sa_score', 'mol_weight', 'logp', 'hbd', 'hba',
)


def load_run(results_dir: Path) -> tuple:
    """Return ``(molecules, objective, maximize)`` for one run directory."""
    database = results_dir / 'all_molecules_database.json'
    if not database.is_file():
        raise FileNotFoundError(f'No all_molecules_database.json in {results_dir}')
    with open(database) as handle:
        molecules = json.load(handle)

    objective, maximize, seed = 'fitness', False, None
    metrics = results_dir / 'performance_metrics.json'
    if metrics.is_file():
        with open(metrics) as handle:
            meta = json.load(handle)
        objective = meta.get('objective', objective)
        maximize = bool(meta.get('maximize', maximize))
        seed = meta.get('seed')
    return molecules, objective, maximize, seed


def scored_only(molecules: Sequence[Dict], objective: str) -> List[Dict]:
    """Molecules that actually got a prediction."""
    out = []
    for molecule in molecules:
        value = molecule.get(objective)
        if value is None or abs(float(value)) >= PENALTY_THRESHOLD:
            continue
        out.append(molecule)
    return out


def rank(molecules: Sequence[Dict], objective: str, maximize: bool) -> List[Dict]:
    """Best first."""
    return sorted(molecules, key=lambda m: float(m[objective]), reverse=maximize)


def _row(molecule: Dict, run: Path, objective: str, seed: Optional[int]) -> Dict:
    return {
        'seed': seed if seed is not None else '',
        'run': run.name,
        'smiles': molecule.get('smiles', ''),
        'objective': objective,
        'value': molecule.get(objective, ''),
        'generation': molecule.get('generation', ''),
        'natoms': molecule.get('natoms', ''),
        'qed': molecule.get('qed', ''),
        'sa_score': molecule.get('sa_score', ''),
        'mol_weight': molecule.get('mol_weight', ''),
        'logp': molecule.get('logp', ''),
        'hbd': molecule.get('hbd', ''),
        'hba': molecule.get('hba', ''),
    }


def write_rows(rows: List[Dict], out_path: Optional[Path], append: bool) -> None:
    """Write rows to a CSV, or to stdout when no path is given."""
    if out_path is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        return

    # Append mode exists so a long sweep records each seed as it finishes
    # rather than losing everything if the machine goes down on seed 19.
    needs_header = not (append and out_path.exists())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'a' if append else 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {len(rows)} row(s) to {out_path}', file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Summarize the best molecules from finished runs.'
    )
    parser.add_argument('results_dirs', nargs='+', metavar='DIR',
                        help='Run directories to summarize.')
    parser.add_argument('--top', type=int, default=None, metavar='N',
                        help='Report the N best molecules per run instead of '
                             'just the single best.')
    parser.add_argument('-o', '--output', default=None, metavar='CSV',
                        help='Write here instead of stdout.')
    parser.add_argument('--append', action='store_true',
                        help='Append to the output file, writing the header '
                             'only if it is new.')
    parser.add_argument('--seed', type=int, default=None,
                        help="Override the seed recorded in the rows, for a "
                             "run whose metrics file did not record one.")
    args = parser.parse_args(argv)

    rows: List[Dict] = []
    for directory in args.results_dirs:
        path = Path(directory)
        try:
            molecules, objective, maximize, seed = load_run(path)
        except FileNotFoundError as exc:
            print(f'skipping {path}: {exc}', file=sys.stderr)
            continue

        if args.seed is not None:
            seed = args.seed

        usable = rank(scored_only(molecules, objective), objective, maximize)
        if not usable:
            print(f'skipping {path}: no molecule was successfully scored',
                  file=sys.stderr)
            continue

        for molecule in usable[:args.top] if args.top else usable[:1]:
            rows.append(_row(molecule, path, objective, seed))

    if not rows:
        print('No runs produced a scored molecule.', file=sys.stderr)
        return 1

    write_rows(rows, Path(args.output) if args.output else None, args.append)
    return 0


if __name__ == '__main__':
    sys.exit(main())
