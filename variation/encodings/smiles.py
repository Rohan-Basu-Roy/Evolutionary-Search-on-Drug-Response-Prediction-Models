"""
The SMILES encoding: mutate molecules as SMILES strings directly.

Encoding and decoding are identity operations, since SMILES is already the
interchange format this project uses. What this class adds over the raw
operators in :mod:`variation.mutation` is the selection policy: which of the
seven operators to try, how often, and how many times to retry before
reporting failure -- plus the per-operator success bookkeeping that makes
adaptive weighting possible.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Optional, Union

from ..atom_sets import AtomSet
from ..mutation import OPERATOR_IDS, OPERATOR_NAMES
from . import Encoding

# Attempts per mutate() call. Random edits fail often -- a deletion that
# disconnects the molecule, a retype that breaks a valence -- and a different
# operator usually succeeds, so retrying beats reporting failure upward.
MAX_MUTATION_ATTEMPTS = 10

# Weight floor and ceiling under adaptive weighting. The floor keeps an
# operator that is failing from being driven to zero and never reconsidered;
# the ceiling stops one lucky operator from crowding out the rest and
# collapsing the search to a single kind of edit.
MIN_OPERATOR_WEIGHT = 0.05
MAX_OPERATOR_WEIGHT = 0.5


class SmilesEncoding(Encoding):
    """Mutates SMILES strings using the seven structural operators.

    Args:
        atom_set: Chemistry box, or the name of a registered one.
        mutation_weights: Operator name to relative weight, using the names in
            :data:`variation.mutation.OPERATOR_NAMES`. Need not sum to 1; it is
            normalised. Defaults to uniform across all seven.
    """

    name = 'smiles'

    def __init__(
        self,
        atom_set: Union[str, AtomSet] = 'gpdrp',
        mutation_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__(atom_set=atom_set, mutation_weights=mutation_weights)
        # Under this encoding the solution *is* SMILES, so the operators and
        # the inherited SMILES validator are one and the same object.
        self.mutator = self.smiles_validator

        if mutation_weights is None:
            uniform = 1.0 / len(OPERATOR_IDS)
            weights = {OPERATOR_NAMES[i]: uniform for i in OPERATOR_IDS}
        else:
            unknown = set(mutation_weights) - set(OPERATOR_NAMES.values())
            if unknown:
                raise ValueError(
                    f"Unknown mutation operator(s) {sorted(unknown)}. "
                    f"Expected keys from {sorted(OPERATOR_NAMES.values())}."
                )
            missing = set(OPERATOR_NAMES.values()) - set(mutation_weights)
            if missing:
                raise ValueError(
                    f"Missing weight(s) for operator(s) {sorted(missing)}. "
                    f"Supply all {len(OPERATOR_IDS)} or pass None for uniform."
                )
            weights = dict(mutation_weights)

        self._weights = self._normalize(weights)
        self._stats: Dict[int, Dict[str, int]] = defaultdict(
            lambda: {'attempts': 0, 'successes': 0}
        )

    # ── encoding/decoding: identity for SMILES ───────────────────────────

    def from_smiles(self, smiles: str) -> Optional[str]:
        return smiles

    def to_smiles(self, solution: str) -> Optional[str]:
        return solution

    # ── mutation ─────────────────────────────────────────────────────────

    def mutate(self, solution: str) -> Optional[str]:
        """Draw an operator by weight and apply it, retrying on failure.

        Returns a validated SMILES string, or ``None`` after
        :data:`MAX_MUTATION_ATTEMPTS` unsuccessful draws. Each draw is counted
        against the operator it used, so :meth:`success_rates` reflects real
        per-operator yield on the molecules this run actually encountered.
        """
        probabilities = [self._weights[OPERATOR_NAMES[i]] for i in OPERATOR_IDS]

        for _ in range(MAX_MUTATION_ATTEMPTS):
            operator = random.choices(OPERATOR_IDS, probabilities)[0]
            self._stats[operator]['attempts'] += 1
            mutant = self.mutator.mutate(solution, operator)
            if mutant and self.mutator.validate(mutant):
                self._stats[operator]['successes'] += 1
                return mutant
        return None

    def validate(self, solution: str, max_atoms: int = 30) -> bool:
        return self.mutator.validate(solution, max_atoms)

    # ── adaptive mutation ────────────────────────────────────────────────

    @property
    def mutation_weights(self) -> Dict[str, float]:
        return dict(self._weights)

    @property
    def mutation_stats(self) -> Dict[int, Dict[str, int]]:
        return {i: dict(self._stats[i]) for i in OPERATOR_IDS}

    def success_rates(self) -> Dict[int, float]:
        """Successes over attempts per operator; 0.0 for operators never tried."""
        rates = {}
        for operator in OPERATOR_IDS:
            stats = self._stats[operator]
            rates[operator] = (
                stats['successes'] / stats['attempts'] if stats['attempts'] else 0.0
            )
        return rates

    def adapt_weights(
        self,
        success_rates: Dict[int, float],
        adaptation_rate: float = 0.1,
    ) -> None:
        """Nudge weights toward operators that are producing valid molecules.

        An operator succeeding more than half the time gains weight and one
        below half loses it, scaled by ``adaptation_rate``, then everything is
        clamped and renormalised. The 0.5 pivot is a convention, not a tuned
        value: it only sets which direction an operator drifts.
        """
        for operator in OPERATOR_IDS:
            key = OPERATOR_NAMES[operator]
            rate = success_rates.get(operator, 0.0)
            scale = 1.0 + adaptation_rate * (rate - 0.5)
            self._weights[key] = max(
                MIN_OPERATOR_WEIGHT,
                min(MAX_OPERATOR_WEIGHT, self._weights[key] * scale),
            )
        self._weights = self._normalize(self._weights)

    @staticmethod
    def _normalize(weights: Dict[str, float]) -> Dict[str, float]:
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("mutation weights must sum to a positive number.")
        return {k: v / total for k, v in weights.items()}
