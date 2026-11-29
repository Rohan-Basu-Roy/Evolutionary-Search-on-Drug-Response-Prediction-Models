"""
The penalty fitness handed to a molecule that fails a pre-inference screen.

Shared by both screens so a rejected molecule is scored identically however it
was rejected.
"""

from __future__ import annotations

#: Magnitude of the max-penalty fitness.
#:
#: Matches what the optimizers already use for an evaluation error, so a
#: screened molecule sorts strictly worse than any real prediction -- GDSC2
#: labels live in [-8.6, +10.2] -- without being ``inf`` or ``NaN``, which
#: would poison the mean and standard deviation each generation logs.
PENALTY_FITNESS = 1e9


def penalty_fitness(maximize: bool) -> float:
    """Signed max penalty: strictly the worst value under either direction."""
    return -PENALTY_FITNESS if maximize else PENALTY_FITNESS
