"""
MoleculeGenerator: the single object a search algorithm talks to.

This is the whole variation interface. An optimizer needs five methods:

* :meth:`MoleculeGenerator.generate_initial_population`
* :meth:`MoleculeGenerator.mutate_as_smiles`
* :meth:`MoleculeGenerator.crossover_as_smiles`
* :meth:`MoleculeGenerator.validate_as_smiles`
* :meth:`MoleculeGenerator.decode_to_smiles`

Everything named ``*_as_smiles`` or ``*_to_smiles`` takes and returns SMILES
whatever the internal encoding, so an optimizer can store SMILES throughout
and stay unaware of the representation being searched. The ``*_in_encoding``
variants return the internal form instead, for archive-based algorithms
(MAP-Elites, MOME) that keep solutions in that form.

The class holds no encoding-specific branches. Representation-dependent work
is delegated to a :class:`Variation.encodings.Encoding`, so adding a
representation does not touch this file.

Randomness: this seeds and draws from the global :mod:`random` module rather
than a private ``random.Random`` instance. That is deliberate and worth not
"fixing" -- it keeps the draw sequence identical to the original mol-evo
implementation, so a given ``--seed`` reproduces previously published runs
molecule for molecule.
"""

from __future__ import annotations

import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Union

from .atom_sets import DEFAULT_ATOM_SET, AtomSet, resolve_atom_set
from .crossover import MoleculeCrossover
from .encodings import DEFAULT_ENCODING, get_encoding
from .seeds import base_molecules

# How many stacked mutations one mutate_as_smiles() call applies, and with what
# probability. Weighted toward small steps so offspring usually stay near a
# parent, with a thin tail of larger jumps to escape local optima.
MUTATION_CHAIN_LENGTHS = [1, 2, 3, 4, 5]
MUTATION_CHAIN_WEIGHTS = [0.3, 0.3, 0.2, 0.1, 0.1]

# Mutations applied to a scaffold when synthesising an initial population.
# Much larger than a normal step: the point is diversity, not locality.
SEED_MUTATION_RANGE = (5, 15)

# Guard on the synthesis loop, as a multiple of the requested size.
SEED_ATTEMPT_MULTIPLIER = 100


class MoleculeGenerator:
    """Produces and validates molecules for an evolutionary search.

    Args:
        seed: Random seed. Seeds the global ``random`` module, NumPy, and
            RDKit's generator, so a run is reproducible end to end.
        mutation_weights: Operator name to relative weight, passed through to
            the encoding. ``None`` means uniform.
        atom_set: Chemistry box, or the name of a registered one. Defaults to
            ``'gpdrp'``.
        encoding: Internal representation to search in. Only ``'smiles'`` ships
            today; see :mod:`Variation.encodings` for adding more.
    """

    def __init__(
        self,
        seed: int = 92,
        mutation_weights: Optional[Dict[str, float]] = None,
        atom_set: Union[str, AtomSet] = DEFAULT_ATOM_SET,
        encoding: str = DEFAULT_ENCODING,
    ):
        random.seed(seed)
        try:
            import numpy as np
            np.random.seed(seed)
        except ImportError:
            pass
        try:
            from rdkit import rdBase
            rdBase.SeedRandomNumberGenerator(seed)
        except Exception:
            # Older RDKit builds lack this entry point. Mutation draws come
            # from the global `random` module, which is already seeded, so
            # reproducibility does not depend on it.
            pass

        self.seed = seed
        self.atom_set = resolve_atom_set(atom_set)
        self.encoding = encoding
        self.codec = get_encoding(
            encoding, atom_set=self.atom_set, mutation_weights=mutation_weights
        )
        # Built on first use: a run with --crossover-rate 0 never pays for it.
        self._crossover: Optional[MoleculeCrossover] = None

    # ── introspection ────────────────────────────────────────────────────

    @property
    def mutation_weights(self) -> Dict[str, float]:
        return self.codec.mutation_weights

    @property
    def mutation_stats(self) -> Dict[Any, Dict[str, int]]:
        return self.codec.mutation_stats

    def get_mutation_success_rates(self) -> Dict[Any, float]:
        """Per-operator success rate, for adaptive weighting and diagnostics."""
        return self.codec.success_rates()

    def adapt_mutation_weights(
        self,
        success_rates: Dict[Any, float],
        adaptation_rate: float = 0.1,
    ) -> None:
        """Shift operator weights toward what is working.

        Inert for encodings without weighted operators.
        """
        self.codec.adapt_weights(success_rates, adaptation_rate)

    # ── mutation ─────────────────────────────────────────────────────────

    def mutate(self, solution: str) -> Optional[str]:
        """Apply one mutation to a solution in the internal encoding."""
        return self.codec.mutate(solution)

    def mutate_multiple(
        self,
        solution: str,
        n_mutations: Optional[int] = None,
    ) -> Optional[str]:
        """Apply a chain of mutations to a solution in the internal encoding.

        Args:
            n_mutations: Chain length. ``None`` draws from
                :data:`MUTATION_CHAIN_LENGTHS`.

        Returns:
            The mutated solution, or ``None`` if nothing changed -- every link
            in the chain failed, so the caller is handed no offspring rather
            than a copy of the parent.
        """
        if n_mutations is None:
            n_mutations = random.choices(
                MUTATION_CHAIN_LENGTHS, weights=MUTATION_CHAIN_WEIGHTS
            )[0]

        current = solution
        for _ in range(n_mutations):
            mutated = self.mutate(current)
            # A failed link is skipped, not fatal: the chain continues from
            # the last good molecule.
            if mutated:
                current = mutated
        return current if current != solution else None

    def mutate_as_smiles(self, smiles: str) -> Optional[str]:
        """Mutate a SMILES string and return SMILES.

        Encodes in, mutates in the internal representation, decodes out. With
        the SMILES encoding both conversions are identity, so this is exactly
        a mutation chain.
        """
        solution = self.codec.from_smiles(smiles)
        if solution is None:
            return None
        mutated = self.mutate_multiple(solution)
        if mutated is None:
            return None
        return self.codec.to_smiles(mutated)

    # ── crossover ────────────────────────────────────────────────────────

    def crossover_as_smiles(self, smiles1: str, smiles2: str) -> Optional[str]:
        """Recombine two parents and return the child as SMILES.

        Parents may be given in the internal encoding; they are decoded to
        SMILES first, since crossover operates on RDKit molecules.
        """
        parent1 = self.codec.to_smiles(smiles1)
        parent2 = self.codec.to_smiles(smiles2)
        if parent1 is None or parent2 is None:
            return None
        if self._crossover is None:
            self._crossover = MoleculeCrossover(atom_set=self.atom_set)
        return self._crossover.crossover(parent1, parent2)

    def crossover_in_encoding(self, solution1: str, solution2: str) -> Optional[str]:
        """Recombine two parents and return the child in the internal encoding.

        For archive-based algorithms that store solutions in that encoding and
        would otherwise have to convert on every insertion.
        """
        child = self.crossover_as_smiles(solution1, solution2)
        if child is None:
            return None
        return self.codec.from_smiles(child)

    # ── validation and decoding ──────────────────────────────────────────

    def validate_as_smiles(self, smiles: str, max_atoms: int = 30) -> bool:
        """Validate a string interpreted as SMILES, whatever the encoding.

        For callers that hold SMILES throughout -- which is every optimizer in
        this repository.
        """
        return self.codec.validate_smiles(smiles, max_atoms)

    def validate_molecule(self, solution: str, max_atoms: int = 30) -> bool:
        """Validate a solution in the internal encoding."""
        return self.codec.validate(solution, max_atoms)

    def decode_to_smiles(self, solution: str) -> Optional[str]:
        """Convert a solution to SMILES. Identity under the SMILES encoding."""
        return self.codec.to_smiles(solution)

    # ── initial population ───────────────────────────────────────────────

    def generate_initial_population(
        self,
        size: int,
        save_to_file: bool = False,
        seed_number: Optional[int] = None,
        algorithm_name: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> List[str]:
        """Synthesise a starting population by mutating scaffolds.

        Only needed when a run was given fewer real starting molecules than it
        wants. Each member is a scaffold from this chemistry box's library
        (see :mod:`Variation.seeds`) with 5-15 random mutations applied, so the
        population is diverse but still reproducible from ``seed``.

        Args:
            size: How many molecules to return.
            save_to_file: Write the population out with provenance metadata.
            seed_number: Random seed, recorded in the filename and header.
            algorithm_name: Recorded in the filename and header.
            output_dir: Where to write. Defaults to ``generated_seeds/`` beside
                this package.

        Returns:
            Up to ``size`` unique valid solutions in the internal encoding.
            Can be short if the chemistry box is tight enough that the loop
            exhausts its attempt budget.
        """
        scaffolds = [
            encoded for encoded in
            (self.codec.from_smiles(s) for s in base_molecules(self.atom_set.name))
            if encoded
        ]
        if not scaffolds:
            raise RuntimeError(
                f"No base molecule for atom set '{self.atom_set.name}' could be "
                f"encoded as '{self.encoding}'. Register a library with "
                f"Variation.seeds.register_base_library()."
            )

        population: List[str] = []
        attempts = 0
        max_attempts = size * SEED_ATTEMPT_MULTIPLIER

        while len(population) < size and attempts < max_attempts:
            attempts += 1
            candidate = random.choice(scaffolds)
            # One mutation at a time, so a failed step costs one step rather
            # than restarting the whole scaffold.
            for _ in range(random.randint(*SEED_MUTATION_RANGE)):
                stepped = self.mutate_multiple(candidate, n_mutations=1)
                if stepped:
                    candidate = stepped
            if candidate and candidate not in population \
                    and self.validate_molecule(candidate):
                population.append(candidate)

        # Backfill with unmutated scaffolds rather than returning short.
        if len(population) < size:
            for scaffold in scaffolds:
                if len(population) >= size:
                    break
                if scaffold not in population and self.validate_molecule(scaffold):
                    population.append(scaffold)

        population = population[:size]

        if save_to_file:
            self._save_population(population, seed_number, algorithm_name, output_dir)

        return population

    def _save_population(
        self,
        population: Sequence[str],
        seed_number: Optional[int],
        algorithm_name: Optional[str],
        output_dir: Optional[str],
    ) -> str:
        """Write a synthesised population out with enough metadata to trace it."""
        from datetime import datetime

        target_dir = output_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'generated_seeds'
        )
        os.makedirs(target_dir, exist_ok=True)

        algo_part = f"{algorithm_name}_" if algorithm_name else ""
        seed_part = f"seed_{seed_number}_" if seed_number is not None else ""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            target_dir, f"initial_seeds_{algo_part}{seed_part}{timestamp}.txt"
        )

        with open(path, 'w') as handle:
            handle.write("# Synthesised initial population\n")
            handle.write(f"# Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            if algorithm_name:
                handle.write(f"# Algorithm: {algorithm_name}\n")
            if seed_number is not None:
                handle.write(f"# Random seed: {seed_number}\n")
            handle.write(f"# Atom set: {self.atom_set.name}\n")
            handle.write(f"# Encoding: {self.encoding}\n")
            handle.write(f"# Population size: {len(population)}\n")
            handle.write("#\n")
            handle.write("#" + "=" * 60 + "\n\n")
            for molecule in population:
                handle.write(f"{molecule}\n")

        print(f"Initial seeds saved to: {path}")
        return path
