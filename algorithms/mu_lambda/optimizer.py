"""
(mu + lambda) evolution strategy for molecular optimization.

Single-objective. Each generation builds lambda offspring from the current mu
parents, then parents and offspring compete together for the next mu slots --
that is what the ``+`` means, and it makes the strategy elitist: the best
molecule found can never be lost.

The optimizer knows nothing about the fitness function beyond two methods:

    calculate(smiles)            -> dict
    calculate_batch(smiles_list) -> list[dict]

and nothing about the molecular representation beyond what
:class:`~Variation.MoleculeGenerator` exposes. Swapping either is a
command-line change, not a code change.

Evaluation is batched per generation
------------------------------------
All lambda offspring are generated first, then scored in one
``calculate_batch`` call. That matters because a surrogate behind a subprocess
boundary -- as GPDRP is -- can fan a batch across a worker pool and evaluate
concurrently, while one-at-a-time evaluation pays per-molecule latency
serially. Mutation itself is pure RDKit and sub-millisecond, so generating the
whole batch up front costs nothing.

Batching changes only *when* evaluation happens, never the sequence of random
draws, so a given ``--seed`` produces the same candidate molecules either way.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .individual import Individual, safe_float

logger = logging.getLogger(__name__)

#: Fitness magnitude assigned to a molecule the fitness function rejected or
#: failed on. Signed by direction at use so it is always strictly worst. Large
#: but finite: an inf or nan here would poison the per-generation mean and
#: standard deviation.
PENALTY_FITNESS = 1e9

#: Default tournament size for parent selection. Small, so selection pressure
#: stays mild and the population does not collapse onto one lineage.
TOURNAMENT_SIZE = 3


class MuLambdaOptimizer:
    """Runs a (mu + lambda) evolution strategy.

    Args:
        mu: Parents carried between generations.
        lambda_: Offspring generated per generation. ``lambda_ * n_gen`` is the
            evaluation budget.
        n_gen: Generations to run.
        objective_property: Key in the fitness function's result dict to
            optimize, e.g. ``'lnic50'``.
        maximize: Direction. GPDRP's ``lnic50`` is minimized.
        generator: Supplies mutation, crossover and validation.
        eval_interface: The fitness function.
        output_dir: Where results are written.
        initial_molecules: Seed molecules. Short of ``mu``, the generator
            synthesises the remainder.
        save_frequency: Write a population snapshot every N generations.
            Snapshots are the bulky output; the molecule database records every
            molecule regardless, so this only controls snapshot granularity.
        log_frequency: Log progress every N generations.
        seed: Random seed, recorded in output for provenance.
        crossover_rate: Probability of attempting crossover instead of mutation
            for each offspring. 0 disables it.
        tournament_size: Parents sampled per tournament.
    """

    def __init__(
        self,
        mu: int,
        lambda_: int,
        n_gen: int,
        objective_property: str,
        maximize: bool,
        generator,
        eval_interface,
        output_dir: str = 'mu_lambda_results',
        initial_molecules: Optional[List[str]] = None,
        save_frequency: int = 10,
        log_frequency: int = 1,
        seed: Optional[int] = None,
        crossover_rate: float = 0.0,
        tournament_size: int = TOURNAMENT_SIZE,
    ):
        if mu < 1 or lambda_ < 1:
            raise ValueError(f'mu and lambda must be >= 1, got {mu} and {lambda_}')
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError(f'crossover_rate must be in [0, 1], got {crossover_rate}')

        self.mu = mu
        self.lambda_ = lambda_
        self.n_gen = n_gen
        self.objective_property = objective_property
        self.maximize = maximize
        self.generator = generator
        self.eval_interface = eval_interface
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.initial_molecules = list(initial_molecules or [])
        self.save_frequency = save_frequency
        self.log_frequency = log_frequency
        self.seed = seed
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size

        self.population: List[Individual] = []
        self.generation = 0

        # Every molecule ever evaluated, keyed by SMILES. A dict, not a list:
        # this is written to once per offspring and a linear scan would make
        # bookkeeping quadratic in the number of molecules, which dominates
        # the run long before a 100k-evaluation budget is spent.
        self._molecules: Dict[str, Dict[str, Any]] = {}

        self.best_fitness_history: List[float] = []
        self.mean_fitness_history: List[float] = []
        self.std_fitness_history: List[float] = []

        logger.info(f'Initialized (mu + lambda): mu={mu}, lambda={lambda_}, '
                    f'generations={n_gen}')
        logger.info(f"Objective: {objective_property} "
                    f"({'maximize' if maximize else 'minimize'})")

    # ── fitness bookkeeping ──────────────────────────────────────────────────

    @property
    def penalty(self) -> float:
        """Signed worst-possible fitness under the current direction."""
        return -PENALTY_FITNESS if self.maximize else PENALTY_FITNESS

    def _is_better(self, a: float, b: float) -> bool:
        return a > b if self.maximize else a < b

    def _best_of(self, individuals: List[Individual]) -> Individual:
        key = lambda ind: ind.fitness
        return max(individuals, key=key) if self.maximize else min(individuals, key=key)

    # ── evaluation ───────────────────────────────────────────────────────────

    def _individual_from_result(
        self,
        smiles: str,
        result: Dict[str, Any],
        generation: int,
    ) -> Individual:
        """Turn one fitness-function result into an :class:`Individual`.

        A rejected or failed molecule still becomes an Individual, carrying the
        max penalty. It stays in the population for exactly one selection step
        and loses, which is cheaper than special-casing it and keeps the
        offspring count honest in the logs.
        """
        from rdkit import Chem

        if result.get('error'):
            logger.debug(f"Rejected {smiles}: {result['error']}")
            return Individual(
                smiles=smiles,
                fitness=self.penalty,
                generation=generation,
                properties={'error': result['error']},
            )

        if self.objective_property not in result:
            logger.warning(
                f"Fitness function returned no '{self.objective_property}' for "
                f'{smiles}; available keys: {sorted(result)}'
            )
            return Individual(
                smiles=smiles,
                fitness=self.penalty,
                generation=generation,
                properties={'error': f'missing objective {self.objective_property}'},
            )

        mol = Chem.MolFromSmiles(smiles)
        return Individual(
            smiles=smiles,
            fitness=safe_float(result[self.objective_property]),
            generation=generation,
            natoms=mol.GetNumAtoms() if mol else 0,
            # Pass every reported field through, so a fitness function can add
            # a descriptor without this file changing.
            properties={k: v for k, v in result.items()
                        if k not in ('smiles',) and v is not None},
        )

    def create_individual(self, smiles: str, generation: int) -> Individual:
        """Evaluate one molecule. Prefer :meth:`create_individuals_batch`."""
        return self._individual_from_result(
            smiles, self.eval_interface.calculate(smiles), generation
        )

    def create_individuals_batch(
        self,
        smiles_list: List[str],
        generation: int,
    ) -> List[Individual]:
        """Evaluate many molecules in one call.

        Uses ``calculate_batch`` when the fitness function has it, so the whole
        generation goes out at once; falls back to a loop for one that only
        implements ``calculate``.
        """
        if not smiles_list:
            return []
        if hasattr(self.eval_interface, 'calculate_batch'):
            results = self.eval_interface.calculate_batch(smiles_list)
            return [
                self._individual_from_result(smiles, result, generation)
                for smiles, result in zip(smiles_list, results)
            ]
        return [self.create_individual(smiles, generation) for smiles in smiles_list]

    # ── selection and variation ──────────────────────────────────────────────

    def tournament_selection(self, population: List[Individual]) -> Individual:
        """Pick a parent by tournament: sample a few, return the best.

        Draws from NumPy's generator rather than ``random.sample``. That is
        deliberate: the original implementation did, and the two consume
        different random streams, so switching would change which parents get
        picked and stop a given ``--seed`` from reproducing earlier runs.
        """
        k = min(self.tournament_size, len(population))
        tournament = np.random.choice(population, k, replace=False).tolist()
        return self._best_of(tournament)

    def create_offspring(self, parents: List[Individual]) -> List[Individual]:
        """Build and evaluate one generation of offspring.

        Generates all lambda candidates first and evaluates them in one batch.
        A candidate that fails to mutate, or fails validation, costs its slot
        rather than looping forever, so a generation can come back short --
        which the log reports.
        """
        if not parents:
            return []

        candidates: List[str] = []
        for _ in range(self.lambda_):
            try:
                child = None

                if (self.crossover_rate > 0.0 and len(parents) >= 2
                        and random.random() < self.crossover_rate):
                    child = self.generator.crossover_as_smiles(
                        self.tournament_selection(parents).smiles,
                        self.tournament_selection(parents).smiles,
                    )

                # Crossover is allowed to fail -- a fused-ring parent has no
                # acyclic single bond to cut -- so mutation is the fallback,
                # not an alternative branch.
                if not child:
                    child = self.generator.mutate_as_smiles(
                        self.tournament_selection(parents).smiles
                    )

                if child and self.generator.validate_as_smiles(child):
                    candidates.append(child)
                else:
                    logger.debug('Offspring generation failed; slot skipped.')
            except Exception as exc:
                logger.debug(f'Offspring generation raised: {exc}')

        return self.create_individuals_batch(candidates, self.generation + 1)

    def environmental_selection(self, combined: List[Individual]) -> List[Individual]:
        """Keep the best mu of parents and offspring together.

        Parents compete, so this is elitist and the best molecule found is
        never lost.
        """
        ordered = sorted(combined, key=lambda ind: ind.fitness,
                         reverse=self.maximize)
        return ordered[:self.mu]

    # ── persistence ──────────────────────────────────────────────────────────

    def update_molecule_database(self, individuals: List[Individual]) -> None:
        """Record molecules, keeping the earliest generation each was seen in."""
        for individual in individuals:
            existing = self._molecules.get(individual.smiles)
            if existing is None or individual.generation < existing['generation']:
                self._molecules[individual.smiles] = individual.to_dict()

    @property
    def all_molecules(self) -> List[Dict[str, Any]]:
        """Every molecule evaluated, oldest generation first."""
        return sorted(self._molecules.values(), key=lambda m: m.get('generation', 0))

    def save_molecule_database(self) -> None:
        """Write every evaluated molecule to ``all_molecules_database.json``."""
        path = self.output_dir / 'all_molecules_database.json'
        with open(path, 'w') as handle:
            json.dump(self.all_molecules, handle, indent=2)
        logger.info(f'Saved {len(self._molecules)} molecules to {path}')

    def save_population(self, generation: int) -> None:
        """Snapshot the current population."""
        path = self.output_dir / f'population_gen_{generation:04d}.json'
        with open(path, 'w') as handle:
            json.dump({
                'generation': generation,
                'mu': self.mu,
                'lambda': self.lambda_,
                'objective': self.objective_property,
                'maximize': self.maximize,
                'seed': self.seed,
                'individuals': [ind.to_dict() for ind in self.population],
            }, handle, indent=2)
        logger.info(f'Saved population to {path}')

    def save_metrics(self) -> None:
        """Write the per-generation fitness history."""
        path = self.output_dir / 'performance_metrics.json'
        with open(path, 'w') as handle:
            json.dump({
                'generations': list(range(len(self.best_fitness_history))),
                'best_fitness': self.best_fitness_history,
                'mean_fitness': self.mean_fitness_history,
                'std_fitness': self.std_fitness_history,
                'objective': self.objective_property,
                'maximize': self.maximize,
                'mu': self.mu,
                'lambda': self.lambda_,
                'seed': self.seed,
            }, handle, indent=2)
        logger.info(f'Saved metrics to {path}')

    def _record_generation(self) -> float:
        """Append this generation's statistics. Returns the best fitness.

        Statistics are computed over usable molecules only. Including penalty
        values would make the mean a measure of how many offspring the screen
        rejected rather than of how the population is doing.
        """
        fitnesses = [ind.fitness for ind in self.population]
        usable = [f for f in fitnesses if abs(f) < PENALTY_FITNESS]

        best = (max(fitnesses) if self.maximize else min(fitnesses))
        self.best_fitness_history.append(float(best))
        self.mean_fitness_history.append(float(np.mean(usable)) if usable else float('nan'))
        self.std_fitness_history.append(float(np.std(usable)) if usable else float('nan'))
        return best

    # ── the run ──────────────────────────────────────────────────────────────

    def _build_initial_population(self) -> List[str]:
        """Seed molecules, topped up by the generator if there are too few."""
        seeds = self.initial_molecules[:self.mu]

        if len(seeds) < self.mu:
            shortfall = self.mu - len(seeds)
            logger.info(f'Only {len(seeds)} seed molecules for mu={self.mu}; '
                        f'synthesising {shortfall} more.')
            seeds = seeds + self.generator.generate_initial_population(
                shortfall,
                save_to_file=True,
                seed_number=self.seed,
                algorithm_name='mu_lambda',
            )

        decoded = []
        for solution in seeds:
            smiles = self.generator.decode_to_smiles(solution)
            if smiles is None:
                logger.warning(f"Could not decode seed '{solution}'; skipping.")
                continue
            decoded.append(smiles)
        return decoded

    def run(self) -> List[Individual]:
        """Run the strategy. Returns the final population."""
        logger.info('Generating initial population...')
        initial_smiles = self._build_initial_population()

        logger.info(f'Evaluating {len(initial_smiles)} initial molecules...')
        self.population = self.create_individuals_batch(initial_smiles, 0)
        if not self.population:
            raise RuntimeError(
                'No initial molecules could be evaluated. Check the fitness '
                'function configuration and the seed molecules.'
            )

        for individual in self.population:
            logger.info(f'  {individual.smiles}  '
                        f'{self.objective_property}={individual.fitness:.6e}')
        self.update_molecule_database(self.population)

        best = self._record_generation()
        usable = sum(1 for ind in self.population if abs(ind.fitness) < PENALTY_FITNESS)
        logger.info(f'Generation 0 - best: {best:.6e}, '
                    f'mean: {self.mean_fitness_history[0]:.6e}, '
                    f'usable: {usable}/{len(self.population)}')
        if usable == 0:
            logger.warning(
                'Every seed molecule was rejected by the fitness function. The '
                'search will start from penalty fitness; check the screen '
                'settings and the seed file.'
            )

        for gen in range(self.n_gen):
            self.generation = gen

            offspring = self.create_offspring(self.population)
            self.update_molecule_database(offspring)
            self.population = self.environmental_selection(
                self.population + offspring
            )

            best = self._record_generation()

            if gen % self.log_frequency == 0:
                survived = sum(1 for ind in offspring
                               if abs(ind.fitness) < PENALTY_FITNESS)
                logger.info(
                    f'Generation {gen + 1}/{self.n_gen}  '
                    f'best={best:.6e}  '
                    f'mean={self.mean_fitness_history[-1]:.6e}  '
                    f'offspring={survived}/{self.lambda_} usable  '
                    f'evaluated={len(self._molecules)}'
                )
                logger.info(f'  best molecule: {self._best_of(self.population).smiles}')

            if (gen + 1) % self.save_frequency == 0:
                self.save_population(gen + 1)
                self.save_molecule_database()
                self.save_metrics()

        self.save_population(self.n_gen)
        self.save_molecule_database()
        self.save_metrics()

        best_individual = self._best_of(self.population)
        logger.info('')
        logger.info('Optimization complete.')
        logger.info(f'  best {self.objective_property}: {best_individual.fitness:.6e}')
        logger.info(f'  best molecule: {best_individual.smiles}')
        logger.info(f'  molecules evaluated: {len(self._molecules)}')

        return self.population

    # ── post-hoc ─────────────────────────────────────────────────────────────

    @staticmethod
    def recalculate_from_database(
        results_dir: str,
        objective_property: str = 'fitness',
        maximize: bool = True,
    ) -> None:
        """Rebuild per-generation metrics from a finished run's database.

        For re-deriving curves under a different objective, or recovering
        metrics from a run whose ``performance_metrics.json`` was lost.
        """
        results_path = Path(results_dir)
        database = results_path / 'all_molecules_database.json'
        if not database.exists():
            raise FileNotFoundError(f'No molecule database at {database}')

        with open(database) as handle:
            molecules = json.load(handle)
        logger.info(f'Loaded {len(molecules)} molecules from {database}')

        max_generation = max((m.get('generation', 0) for m in molecules), default=0)

        metrics: Dict[str, List[Any]] = {
            'generations': [], 'best_fitness': [], 'mean_fitness': [],
            'std_fitness': [], 'population_size': [],
        }

        for generation in range(max_generation + 1):
            seen = [m for m in molecules if m.get('generation', 0) <= generation]
            if not seen:
                continue
            values = [
                safe_float(m.get(objective_property, m.get('fitness', 0.0)))
                for m in seen
            ]
            usable = [v for v in values if abs(v) < PENALTY_FITNESS]
            metrics['generations'].append(generation)
            metrics['best_fitness'].append(
                float(max(values) if maximize else min(values))
            )
            metrics['mean_fitness'].append(float(np.mean(usable)) if usable else float('nan'))
            metrics['std_fitness'].append(float(np.std(usable)) if usable else float('nan'))
            metrics['population_size'].append(len(seen))

        out_dir = results_path / 'recalculated'
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / 'performance_metrics_recalculated.json'
        with open(out_path, 'w') as handle:
            json.dump(metrics, handle, indent=2)

        logger.info(f'Saved recalculated metrics to {out_path}')
        if metrics['best_fitness']:
            logger.info(f"Final best {objective_property}: "
                        f"{metrics['best_fitness'][-1]:.6e}")
