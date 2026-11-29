"""
Command-line surface for the GPDRP fitness function.

Keeping GPDRP's flags here, rather than in an optimizer's ``main.py``, is what
lets the algorithm layer stay model-agnostic: an optimizer asks the registry
for whichever fitness function was named, that function contributes its own
arguments, and no optimizer has to know what a cell line is.

Two functions make up the contract every fitness function's ``cli`` module
implements:

``add_arguments(parser)``
    Register this function's flags, in their own argument group so ``--help``
    stays readable.

``build(args)``
    Construct the configured interface from the parsed arguments.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from .filters import MOTIF_SETS
from .interface import DEFAULT_CELL_LINE, DEFAULT_QED_MIN, DEFAULT_SA_MAX

if TYPE_CHECKING:
    from .interface import GPDRPInterface

#: Shown by an optimizer listing the available fitness functions.
DESCRIPTION = 'GPDRP GNN: predicted ln(IC50) for a (molecule, cell line) pair'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add GPDRP's flags to ``parser``."""
    group = parser.add_argument_group(
        'GPDRP fitness function',
        'Surrogate configuration, drug-likeness gates, and the pre-inference '
        'structural screen.',
    )

    # ── what to predict against ──────────────────────────────────────────
    group.add_argument(
        '--cell-line', type=str, default=DEFAULT_CELL_LINE,
        help='Cell line to predict against in single mode (default: %(default)s).',
    )
    group.add_argument(
        '--inference-mode', type=str, default='single',
        choices=['single', 'average'],
        help='single: score against one cell line. average: score against a '
             'panel and average (default: %(default)s).',
    )
    group.add_argument(
        '--cell-lines-file', type=str, default=None, metavar='PATH',
        help='In average mode, restrict the panel to the cell lines named in '
             'this file, one per line, instead of using all of them. Bundled '
             'lists live in DRP_Fitness_Functions/gpdrp/starting_sets/ '
             '(gdsc2_cell_lines.txt = 460 lines, ovarian_cell_lines.txt = 18).',
    )

    # ── where the model lives ────────────────────────────────────────────
    group.add_argument(
        '--gpdrp-dir', type=str, default=None, metavar='PATH',
        help='GPDRP checkout holding model.pth and data/ (default: $GPDRP_DIR, '
             'then ~/Documents/GitHub/GPDRP).',
    )
    group.add_argument(
        '--gpdrp-python', type=str, default=None, metavar='PATH',
        help='Interpreter for the GPDRP conda environment, which needs torch '
             'and torch-geometric (default: $GPDRP_PYTHON, then the GPDRP env '
             'under the usual conda roots).',
    )
    group.add_argument(
        '--pool-size', type=int, default=None, metavar='N',
        help='Persistent inference workers (default: $GPDRP_POOL_SIZE, then '
             'min(6, cores-1)). Lower this when running several seeds at once, '
             'or they oversubscribe the machine.',
    )

    # ── drug-likeness gates ──────────────────────────────────────────────
    group.add_argument(
        '--qed-min', type=float, default=DEFAULT_QED_MIN,
        help='Reject molecules below this QED (default: %(default)s).',
    )
    group.add_argument(
        '--sa-max', type=float, default=DEFAULT_SA_MAX,
        help='Reject molecules above this synthetic-accessibility score, '
             '1 = easy to 10 = hard (default: %(default)s).',
    )

    # ── pre-inference structural screen ──────────────────────────────────
    group.add_argument(
        '--filter-mode', type=str, default='chemistry',
        choices=['chemistry', 'motif'],
        help="Which screen runs before inference. 'chemistry': hand-authored "
             "feasibility rules. 'motif': motifs derived mechanically as "
             'absent from GDSC2. Calibrated separately and not combined '
             '(default: %(default)s).',
    )
    group.add_argument(
        '--motif-set', type=str, default='rare2',
        choices=sorted(MOTIF_SETS),
        help='Which derived motif set --filter-mode motif enforces. rare2 '
             'uses a rarity threshold and so rejects 2 of the 10 IV seeds '
             '(default: %(default)s).',
    )
    group.add_argument(
        '--disable-filter', type=str, nargs='+', default=None, metavar='RULE',
        help='Rule or motif names to skip, e.g. --disable-filter azo_group '
             'nitrogen_catenation to allow triazene prodrugs like dacarbazine.',
    )
    group.add_argument(
        '--no-structural-filter', action='store_true',
        help='Turn the pre-inference screen off entirely. For ablations only: '
             'this is the configuration that converged on boron oligomers with '
             'predicted ln(IC50) 8-12 log units below any training label.',
    )


def build(args: argparse.Namespace) -> 'GPDRPInterface':
    """Construct a :class:`GPDRPInterface` from parsed arguments."""
    from .interface import GPDRPInterface

    return GPDRPInterface(
        cell_line=args.cell_line,
        verbose=getattr(args, 'verbose', False),
        qed_min=args.qed_min,
        sa_max=args.sa_max,
        mode=args.inference_mode,
        gpdrp_dir=args.gpdrp_dir,
        cell_lines_file=args.cell_lines_file,
        pool_size=args.pool_size,
        structural_filter=not args.no_structural_filter,
        disabled_filters=args.disable_filter,
        filter_mode=args.filter_mode,
        motif_set=args.motif_set,
        python_executable=args.gpdrp_python,
    )


def describe(args: argparse.Namespace) -> str:
    """One-line summary of this configuration, for the run log."""
    if args.inference_mode == 'average':
        target = 'average over '
        target += (f'the panel in {args.cell_lines_file}'
                   if args.cell_lines_file else 'the full cell-line panel')
    else:
        target = f'cell line {args.cell_line}'

    if args.no_structural_filter:
        screen = 'screen OFF (ablation)'
    elif args.filter_mode == 'motif':
        screen = f'motif screen ({args.motif_set})'
    else:
        screen = 'chemistry screen'
    if args.disable_filter:
        screen += f", minus {','.join(args.disable_filter)}"

    return f'GPDRP, {target} | {screen} | qed>={args.qed_min} sa<={args.sa_max}'
