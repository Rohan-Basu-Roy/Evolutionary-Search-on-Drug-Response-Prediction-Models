#!/usr/bin/env python3
"""
Command-line entry point for the (mu + lambda) evolution strategy.

Three things are chosen here and nothing else is hardwired:

* **a fitness function** -- ``--fitness-function``, from whatever
  :mod:`DRP_Fitness_Functions` has registered. The named function contributes
  its own flags, so this file never mentions a cell line or a QED threshold.
* **a molecular representation** -- ``--encoding``, from whatever
  :mod:`Variation.encodings` has registered.
* **a chemistry box** -- ``--atom-set``, from :mod:`Variation.atom_sets`.

Because the fitness function supplies its own arguments, ``--help`` depends on
which one is selected::

    python main.py --help                            # generic flags + the default function's
    python main.py --fitness-function gpdrp --help    # GPDRP's flags

The objective and its direction come from the fitness function too, so
``--objective`` and ``--minimize`` are overrides rather than things to retype.
GPDRP reports ``lnic50``, minimized.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import List, Optional

# Run as a script from inside this directory, the repository root is not on the
# path, so `import Variation` would fail. Three levels up from this file.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import DRP_Fitness_Functions as fitness_functions  # noqa: E402
from Variation import available_atom_sets, available_encodings  # noqa: E402

logger = logging.getLogger('mu_lambda')

DEFAULT_FITNESS_FUNCTION = 'gpdrp'


def load_smiles_from_file(path: str) -> List[str]:
    """Read seed molecules from a ``.txt`` or ``.csv`` file.

    A text file holds one SMILES per line, ``#`` starting a comment; anything
    after the first whitespace on a line is ignored, so annotated seed files
    work. A CSV needs a ``smiles`` column, matched case-insensitively.
    """
    smiles: List[str] = []
    if path.endswith('.csv'):
        import csv
        with open(path) as handle:
            reader = csv.DictReader(handle)
            column = next(
                (c for c in (reader.fieldnames or []) if c.lower() == 'smiles'),
                None,
            )
            if column is None:
                raise ValueError(
                    f"CSV file '{path}' has no 'smiles' column "
                    f'(found: {reader.fieldnames})'
                )
            smiles = [row[column].strip() for row in reader if row[column].strip()]
    else:
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if line and not line.startswith('#'):
                    smiles.append(line.split()[0])
    if not smiles:
        raise ValueError(f"No SMILES found in '{path}'")
    return smiles


def setup_logging(verbose: bool, log_file: Optional[str]) -> None:
    """Log to stderr and, when given, to a file.

    The log file belongs inside the run's own output directory. Several seeds
    running at once would otherwise interleave into one file and make every
    per-seed log useless.
    """
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        directory = os.path.dirname(log_file)
        if directory:
            os.makedirs(directory, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True,
    )


def build_parser(fitness_name: str) -> argparse.ArgumentParser:
    """Build the parser, including the named fitness function's own flags."""
    available = list(fitness_functions.available())

    parser = argparse.ArgumentParser(
        prog='mu_lambda',
        description='(mu + lambda) evolution strategy for molecular optimization.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            'Fitness functions: '
            + '; '.join(f'{n} ({fitness_functions.description_of(n)})'
                        for n in available)
            + '. Each contributes its own flags, so --help output depends on '
              '--fitness-function.'
        ),
    )

    # ── what to optimize ─────────────────────────────────────────────────
    choice = parser.add_argument_group('fitness function')
    choice.add_argument(
        '--fitness-function', type=str, default=DEFAULT_FITNESS_FUNCTION,
        choices=available,
        help='Which surrogate scores molecules.',
    )
    choice.add_argument(
        '--objective', type=str, default=None,
        help="Result key to optimize. Defaults to the fitness function's own "
             'objective.',
    )
    direction = choice.add_mutually_exclusive_group()
    direction.add_argument(
        '--maximize', dest='direction', action='store_const', const='maximize',
        help="Maximize the objective, overriding the fitness function's default.",
    )
    direction.add_argument(
        '--minimize', dest='direction', action='store_const', const='minimize',
        help="Minimize the objective, overriding the fitness function's default.",
    )
    choice.set_defaults(direction=None)

    # ── strategy parameters ──────────────────────────────────────────────
    strategy = parser.add_argument_group('(mu + lambda) parameters')
    strategy.add_argument('--mu', type=int, default=10,
                          help='Parents carried between generations.')
    strategy.add_argument('--lambda', type=int, dest='lambda_', default=20,
                          help='Offspring per generation.')
    strategy.add_argument('--n-gen', type=int, default=2000,
                          help='Generations. lambda * n-gen is the evaluation budget.')
    strategy.add_argument('--tournament-size', type=int, default=3,
                          help='Parents sampled per selection tournament.')
    strategy.add_argument('--crossover-rate', type=float, default=0.0,
                          help='Probability of crossover instead of mutation '
                               'per offspring. 0 disables crossover.')

    # ── variation ────────────────────────────────────────────────────────
    search_space = parser.add_argument_group('variation and search space')
    search_space.add_argument(
        '--atom-set', type=str, default='gpdrp', choices=list(available_atom_sets()),
        help='Chemistry box: allowed elements and the size/weight window.',
    )
    search_space.add_argument(
        '--encoding', type=str, default='smiles', choices=list(available_encodings()),
        help='Molecular representation that mutation operates on.',
    )
    search_space.add_argument(
        '--initial-population-file', type=str, default=None, metavar='PATH',
        help='Seed molecules, as a .txt (one SMILES per line, # comments) or a '
             '.csv with a smiles column. Short of mu, the remainder is '
             'synthesised from scaffolds.',
    )
    search_space.add_argument(
        '--initial-molecules', type=str, nargs='+', default=None, metavar='SMILES',
        help='Seed molecules given directly. Combined with '
             '--initial-population-file, which takes precedence on duplicates.',
    )

    # ── output ───────────────────────────────────────────────────────────
    output = parser.add_argument_group('output')
    output.add_argument('--output-dir', type=str, default='mu_lambda_results',
                        help='Directory for results and the run log.')
    output.add_argument('--save-frequency', type=int, default=10,
                        help='Population snapshot every N generations. The '
                             'molecule database records everything regardless, '
                             'so this only sets snapshot granularity.')
    output.add_argument('--log-frequency', type=int, default=1,
                        help='Log progress every N generations.')
    output.add_argument('--seed', type=int, default=42, help='Random seed.')
    output.add_argument('--verbose', action='store_true',
                        help='Debug-level logging, including per-molecule '
                             'rejection reasons.')

    # ── post-hoc ─────────────────────────────────────────────────────────
    parser.add_argument(
        '--recalculate', type=str, default=None, metavar='RESULTS_DIR',
        help='Skip the search: rebuild metrics from a finished run\'s '
             'all_molecules_database.json and exit.',
    )

    # The selected fitness function contributes its own group.
    fitness_functions.get_cli(fitness_name).add_arguments(parser)

    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse arguments in two passes.

    The first pass reads only ``--fitness-function``, because which flags are
    valid depends on it. The second builds the real parser with that function's
    arguments included, so ``--help`` and error messages are complete and
    unknown flags are still rejected.
    """
    argv = list(sys.argv[1:] if argv is None else argv)

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--fitness-function', type=str, default=DEFAULT_FITNESS_FUNCTION)
    known, _ = pre.parse_known_args(argv)

    if known.fitness_function not in fitness_functions.available():
        build_parser(DEFAULT_FITNESS_FUNCTION).error(
            f'argument --fitness-function: invalid choice: '
            f'{known.fitness_function!r} (choose from '
            f'{", ".join(fitness_functions.available())})'
        )

    return build_parser(known.fitness_function).parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    objective, maximize = fitness_functions.objective_of(args.fitness_function)
    if args.objective:
        objective = args.objective
    if args.direction is not None:
        maximize = args.direction == 'maximize'

    # The log lives with the results it describes, so concurrent seeds stay
    # separate -- and so --recalculate writes beside the run it is re-reading
    # instead of creating a stray results directory in the working directory.
    log_dir = args.recalculate or args.output_dir
    setup_logging(
        args.verbose,
        os.path.join(log_dir, 'run.log') if log_dir else None,
    )

    from algorithms.mu_lambda.optimizer import MuLambdaOptimizer

    if args.recalculate:
        logger.info(f'Recalculating metrics from {args.recalculate}')
        MuLambdaOptimizer.recalculate_from_database(
            args.recalculate, objective_property=objective, maximize=maximize
        )
        return 0

    # Seed every generator the search draws from, before anything draws.
    random.seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)

    initial_molecules: List[str] = []
    if args.initial_population_file:
        initial_molecules = load_smiles_from_file(args.initial_population_file)
        logger.info(f'Loaded {len(initial_molecules)} seed molecules from '
                    f'{args.initial_population_file}')
    if args.initial_molecules:
        initial_molecules += [s for s in args.initial_molecules
                              if s not in initial_molecules]

    from Variation import MoleculeGenerator
    generator = MoleculeGenerator(
        seed=args.seed, atom_set=args.atom_set, encoding=args.encoding
    )

    cli = fitness_functions.get_cli(args.fitness_function)
    eval_interface = cli.build(args)

    logger.info('=' * 70)
    logger.info(f'(mu + lambda)  mu={args.mu} lambda={args.lambda_} '
                f'generations={args.n_gen}  budget={args.lambda_ * args.n_gen}')
    logger.info(f'fitness   {cli.describe(args)}')
    logger.info(f'objective {objective} ({"maximize" if maximize else "minimize"})')
    logger.info(f'variation atom-set={args.atom_set} encoding={args.encoding} '
                f'crossover-rate={args.crossover_rate}')
    logger.info(f'seed      {args.seed}')
    logger.info(f'output    {args.output_dir}')
    logger.info('=' * 70)

    optimizer = MuLambdaOptimizer(
        mu=args.mu,
        lambda_=args.lambda_,
        n_gen=args.n_gen,
        objective_property=objective,
        maximize=maximize,
        generator=generator,
        eval_interface=eval_interface,
        output_dir=args.output_dir,
        initial_molecules=initial_molecules,
        save_frequency=args.save_frequency,
        log_frequency=args.log_frequency,
        seed=args.seed,
        crossover_rate=args.crossover_rate,
        tournament_size=args.tournament_size,
    )

    try:
        final_population = optimizer.run()
    except KeyboardInterrupt:
        # An interrupted long run should still leave usable output.
        logger.warning('Interrupted; saving what has been evaluated so far.')
        optimizer.save_population(optimizer.generation)
        optimizer.save_molecule_database()
        optimizer.save_metrics()
        return 130
    finally:
        # Inference subprocesses outlive the parent unless something reaps them.
        close = getattr(eval_interface, 'close', None)
        if callable(close):
            close()

    best = (max(final_population, key=lambda i: i.fitness) if maximize
            else min(final_population, key=lambda i: i.fitness))
    logger.info('')
    logger.info('=' * 70)
    logger.info(f'best {objective}: {best.fitness:.6e}')
    logger.info(f'best molecule:   {best.smiles}')
    logger.info(f'  generation {best.generation}, {best.natoms} atoms')
    logger.info(f'results in {args.output_dir}')
    logger.info('=' * 70)
    return 0


if __name__ == '__main__':
    sys.exit(main())
