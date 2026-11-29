#!/usr/bin/env python3
"""
Everything known about one molecule.

    python -m analysis.GPDRP_analysis.molecule_profile "CC(=O)Nc1ccccc1"
    python -m analysis.GPDRP_analysis.molecule_profile "CC(=O)Nc1ccccc1" --cell-line 22RV1

**With a cell line**, reports GPDRP's predicted ln(IC50) for that pair and,
when the molecule is one GDSC2 actually contains, the measured value beside it.
That comparison is the only direct check available on a prediction, so it is
worth making whenever it exists.

**Without a cell line**, scores the molecule against the whole 460-line GDSC2
panel and reports the distribution: mean, standard deviation, and the most and
least sensitive cell lines. A mean alone hides the thing usually worth knowing
-- whether a compound is broadly active or active against a few lines.

Both modes report the descriptors and the screen verdicts the search itself
gates on, computed through the same code path, so a profile explains why a
molecule was kept or rejected rather than approximating it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from DRP_Fitness_Functions.gpdrp import config  # noqa: E402
from analysis.GPDRP_analysis import gdsc2  # noqa: E402

#: How many cell lines to list at each end of the panel distribution.
EXTREMES_SHOWN = 5

#: Default panel for the no-cell-line case: the 460 cell lines GDSC2 actually
#: measured, not the 550 the feature matrix carries. Averaging over the extra
#: 90 would mix in lines the dataset never tested anything against.
DEFAULT_PANEL = 'gdsc2_cell_lines'


# ── descriptors ──────────────────────────────────────────────────────────────

def structural_descriptors(smiles: str) -> Optional[Dict[str, Any]]:
    """Size, shape and composition. ``None`` if RDKit cannot parse the SMILES."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    return {
        'canonical_smiles': Chem.MolToSmiles(mol),
        'formula': rdMolDescriptors.CalcMolFormula(mol),
        'heavy_atoms': mol.GetNumHeavyAtoms(),
        'total_atoms': Chem.AddHs(mol).GetNumAtoms(),
        'rings': rdMolDescriptors.CalcNumRings(mol),
        'aromatic_rings': Lipinski.NumAromaticRings(mol),
        'fraction_csp3': rdMolDescriptors.CalcFractionCSP3(mol),
        'stereocentres': len(Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False)),
        'formal_charge': Chem.GetFormalCharge(mol),
        'molar_refractivity': Crippen.MolMR(mol),
        'heteroatoms': rdMolDescriptors.CalcNumHeteroatoms(mol),
    }


def lipinski_violations(properties: Dict[str, Any]) -> List[str]:
    """Which of Lipinski's four rules this molecule breaks."""
    violations = []
    if properties['mol_weight'] > 500:
        violations.append(f"MW {properties['mol_weight']:.1f} > 500")
    if properties['logp'] > 5:
        violations.append(f"logP {properties['logp']:.2f} > 5")
    if properties['hbd'] > 5:
        violations.append(f"HBD {properties['hbd']} > 5")
    if properties['hba'] > 10:
        violations.append(f"HBA {properties['hba']} > 10")
    return violations


# ── panel statistics ─────────────────────────────────────────────────────────

def _extremes(
    per_cell: Dict[str, float],
    *,
    lowest: bool,
    limit: int = EXTREMES_SHOWN,
) -> List[Tuple[str, float]]:
    """The cell lines at one end of the distribution, ties included."""
    ordered = sorted(per_cell.items(), key=lambda item: item[1], reverse=not lowest)
    if not ordered:
        return []
    # Keep every cell line tied at the extreme value, however many that is,
    # then fill up to `limit` with the next ones along.
    best = ordered[0][1]
    tied = [item for item in ordered if item[1] == best]
    return tied if len(tied) > limit else ordered[:limit]


def panel_statistics(per_cell: Dict[str, float]) -> Dict[str, Any]:
    """Summarise predictions across a cell-line panel."""
    values = list(per_cell.values())
    return {
        'n_cell_lines': len(values),
        'mean': statistics.mean(values),
        'std_dev': statistics.pstdev(values) if len(values) > 1 else 0.0,
        'median': statistics.median(values),
        'min': min(values),
        'max': max(values),
        'most_sensitive': _extremes(per_cell, lowest=True),
        'least_sensitive': _extremes(per_cell, lowest=False),
    }


# ── the profile ──────────────────────────────────────────────────────────────

def build_profile(
    smiles: str,
    cell_line: Optional[str] = None,
    gpdrp_dir: Optional[str] = None,
    panel: Optional[str] = None,
    pool_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Collect everything known about ``smiles``.

    Raises:
        ValueError: if RDKit cannot parse the SMILES.
    """
    from DRP_Fitness_Functions.gpdrp import GPDRPInterface

    structure = structural_descriptors(smiles)
    if structure is None:
        raise ValueError(f'RDKit could not parse SMILES: {smiles}')

    checkout = config.gpdrp_dir(gpdrp_dir)
    profile: Dict[str, Any] = {
        'input_smiles': smiles,
        'gpdrp_dir': str(checkout),
        'structure': structure,
    }

    # The gates are configured wide open: a profile reports what a molecule is,
    # and lets the caller judge it against whatever thresholds a run used.
    # Narrow gates here would turn "QED 0.21" into "rejected" and lose the
    # number.
    interface = GPDRPInterface(
        cell_line=cell_line or '22RV1',
        mode='single' if cell_line else 'average',
        gpdrp_dir=gpdrp_dir,
        qed_min=0.0,
        sa_max=99.0,
        structural_filter=True,
        pool_size=pool_size,
    )

    try:
        properties = interface.molecular_properties(smiles)
        if properties is None:
            raise ValueError(f'Could not compute descriptors for {smiles}')
        profile['properties'] = properties
        profile['lipinski_violations'] = lipinski_violations(properties)

        # Both screens, reported side by side: they answer different questions
        # and a run uses one or the other.
        from DRP_Fitness_Functions.gpdrp.filters import (
            describe_alerts, describe_motifs, motif_screen, structural_screen,
        )
        chemistry_alerts = structural_screen(smiles)
        motif_alerts = motif_screen(smiles)
        profile['screens'] = {
            'chemistry': {
                'alerts': chemistry_alerts,
                'detail': describe_alerts(chemistry_alerts),
            },
            'motif_rare2': {
                'alerts': motif_alerts,
                'detail': describe_motifs(motif_alerts),
            },
        }

        profile['gdsc2_names'] = gdsc2.find_drug(checkout, smiles)

        if cell_line:
            result = interface.calculate_batch([smiles])[0]
            if 'lnic50' not in result:
                raise RuntimeError(
                    f'GPDRP could not score {smiles} against {cell_line}: '
                    f'{result.get("error")}'
                )
            name, measured = gdsc2.lookup(checkout, smiles, cell_line)
            profile['prediction'] = {
                'mode': 'single',
                'cell_line': cell_line,
                'predicted_lnic50': result['lnic50'],
                'gdsc2_drug_name': name,
                'gdsc2_measured': measured,
            }
        else:
            panel_file = str(config.starting_set(panel or DEFAULT_PANEL))
            per_cell = interface.predict_per_cell_line(
                smiles, cell_lines_file=panel_file
            )
            profile['prediction'] = {
                'mode': 'panel',
                'panel_file': panel_file,
                'statistics': panel_statistics(per_cell),
                'per_cell_line': per_cell,
            }
    finally:
        interface.close()

    return profile


# ── rendering ────────────────────────────────────────────────────────────────

def _row(label: str, value: str, width: int = 24) -> str:
    return f'  {label:<{width}}{value}'


def render(profile: Dict[str, Any]) -> str:
    structure = profile['structure']
    properties = profile['properties']
    prediction = profile['prediction']

    lines: List[str] = []
    add = lines.append

    add('=' * 78)
    add('MOLECULE PROFILE')
    add('=' * 78)
    add('')
    add(_row('SMILES', profile['input_smiles']))
    if structure['canonical_smiles'] != profile['input_smiles']:
        add(_row('Canonical', structure['canonical_smiles']))
    names = profile.get('gdsc2_names') or []
    add(_row('In GDSC2 as', ', '.join(names) if names
             else 'not in GDSC2 (a new molecule)'))
    add(_row('Model', profile['gpdrp_dir']))
    add('')

    add('STRUCTURE')
    add('-' * 78)
    add(_row('Formula', structure['formula']))
    add(_row('Molecular weight', f"{properties['mol_weight']:.2f}"))
    add(_row('Heavy atoms', f"{structure['heavy_atoms']}"
                            f"  (with H: {structure['total_atoms']})"))
    add(_row('Rings', f"{structure['rings']} "
                      f"({structure['aromatic_rings']} aromatic)"))
    add(_row('Heteroatoms', str(structure['heteroatoms'])))
    add(_row('Stereocentres', str(structure['stereocentres'])))
    add(_row('Formal charge', str(structure['formal_charge'])))
    add(_row('Fraction sp3 C', f"{structure['fraction_csp3']:.3f}"))
    add('')

    add('DRUG-LIKENESS')
    add('-' * 78)
    add(_row('QED', f"{properties['qed']:.4f}"))
    add(_row('SA score', f"{properties['sa_score']:.3f}   (1 = easy, 10 = hard)"))
    add(_row('logP', f"{properties['logp']:.3f}"))
    add(_row('TPSA', f"{properties['psa']:.2f}"))
    add(_row('H-bond donors', str(properties['hbd'])))
    add(_row('H-bond acceptors', str(properties['hba'])))
    add(_row('Rotatable bonds', str(properties['rotatable_bonds'])))
    add(_row('Molar refractivity', f"{structure['molar_refractivity']:.2f}"))
    add(_row('logS (GSE estimate)', f"{properties['logs_gse']:.3f}"))
    violations = profile['lipinski_violations']
    add(_row('Lipinski', 'passes all four' if not violations
             else f'{len(violations)} violation(s): ' + '; '.join(violations)))
    add(_row('IV profile', 'inside' if properties['in_iv_profile'] else 'outside'))
    add('')

    add('PRE-INFERENCE SCREENS')
    add('-' * 78)
    for key, label in (('chemistry', 'Chemistry'), ('motif_rare2', 'Motif (rare2)')):
        screen = profile['screens'][key]
        if not screen['alerts']:
            add(_row(label, 'PASS'))
        else:
            add(_row(label, f"REJECT - {', '.join(screen['alerts'])}"))
    add('')

    if prediction['mode'] == 'single':
        cell_line = prediction['cell_line']
        add(f'GPDRP PREDICTION - cell line {cell_line}')
        add('-' * 78)
        add(_row('Predicted LN_IC50', f"{prediction['predicted_lnic50']:.4f}"))

        measured = prediction['gdsc2_measured']
        if not prediction['gdsc2_drug_name']:
            add(_row('GDSC2 measured', 'no match - molecule is not in GDSC2'))
        elif not measured:
            add(_row('GDSC2 measured',
                     f"no match - {prediction['gdsc2_drug_name']} was never "
                     f'measured against {cell_line}'))
        else:
            shown = ', '.join(f'{v:.4f}' for v in measured)
            suffix = f'   ({len(measured)} replicates)' if len(measured) > 1 else ''
            add(_row('GDSC2 measured', f'{shown}{suffix}'))
            reference = statistics.mean(measured)
            error = prediction['predicted_lnic50'] - reference
            if len(measured) > 1:
                add(_row('  replicate mean', f'{reference:.4f}'))
                add(_row('  replicate spread',
                         f'{max(measured) - min(measured):.4f} log units'))
            add(_row('Prediction error', f'{error:+.4f} log units'))
    else:
        stats = prediction['statistics']
        add(f"GPDRP PREDICTION - {stats['n_cell_lines']} cell lines")
        add('-' * 78)
        add(_row('Panel', prediction['panel_file']))
        add('')
        add(_row('Mean LN_IC50', f"{stats['mean']:.4f}"))
        add(_row('Standard deviation', f"{stats['std_dev']:.4f}"))
        add(_row('Median', f"{stats['median']:.4f}"))
        add(_row('Range', f"{stats['min']:.4f} to {stats['max']:.4f}"))
        add('')
        add(f'  Most sensitive (lowest LN_IC50)')
        for name, value in stats['most_sensitive']:
            add(f'    {value:>10.4f}   {name}')
        add('')
        add(f'  Least sensitive (highest LN_IC50)')
        for name, value in stats['least_sensitive']:
            add(f'    {value:>10.4f}   {name}')
    add('')

    return '\n'.join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Report everything known about one molecule.'
    )
    parser.add_argument('smiles', help='The molecule to profile.')
    parser.add_argument(
        '--cell-line', default=None, metavar='NAME',
        help='Predict against this cell line and compare with GDSC2 where a '
             'measurement exists. Omit to score across the whole panel.',
    )
    parser.add_argument(
        '--panel', default=None, metavar='NAME',
        help=f'Cell-line list for the panel mode (default: {DEFAULT_PANEL}). '
             f'Available: {", ".join(config.available_starting_sets())}.',
    )
    parser.add_argument('--gpdrp-dir', default=None, metavar='PATH',
                        help='GPDRP checkout (default: $GPDRP_DIR).')
    parser.add_argument('--pool-size', type=int, default=None, metavar='N',
                        help='Inference workers.')
    parser.add_argument('-o', '--output', default=None, metavar='PATH',
                        help='Write the report here as well as printing it.')
    parser.add_argument('--json', dest='as_json', action='store_true',
                        help='Emit JSON, including every per-cell-line value.')
    args = parser.parse_args(argv)

    try:
        profile = build_profile(
            args.smiles,
            cell_line=args.cell_line,
            gpdrp_dir=args.gpdrp_dir,
            panel=args.panel,
            pool_size=args.pool_size,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1

    if args.as_json:
        text = json.dumps(profile, indent=2, default=str)
    else:
        text = render(profile)

    print(text)
    if args.output:
        Path(args.output).write_text(text + '\n')
        print(f'\nwrote {args.output}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
