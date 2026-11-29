"""
(mu + lambda) evolution strategy.

Each generation builds ``lambda`` offspring from ``mu`` parents by mutation
(optionally crossover), then selects the best ``mu`` from parents and offspring
together. The ``+`` is what makes it elitist.

Run it from the command line::

    python algorithms/mu_lambda/main.py --fitness-function gpdrp --help

or drive it directly::

    from algorithms.mu_lambda import MuLambdaOptimizer, Individual
"""

from __future__ import annotations

from .individual import Individual, safe_float
from .optimizer import PENALTY_FITNESS, TOURNAMENT_SIZE, MuLambdaOptimizer

__all__ = [
    'MuLambdaOptimizer',
    'Individual',
    'safe_float',
    'PENALTY_FITNESS',
    'TOURNAMENT_SIZE',
]
