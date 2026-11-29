"""
Pre-inference screens.

Two independent screens decide whether a molecule is worth spending a GPDRP
inference call on. Both are cheap substructure matches, both run before the
model, and both answer with a list of alert names where empty means "proceed".
They are **not** meant to be combined: they make different claims, were
calibrated separately, and a run uses exactly one.

:mod:`~.structural` -- hand-authored chemistry
    Thirteen rules a chemist wrote after looking at what an unconstrained run
    produced, each narrowed until it stopped matching real drugs. Answers
    *could this compound exist and survive an assay?* Defensible as chemistry,
    but its derivation involves human judgement.

:mod:`~.motif` -- vocabulary-derived
    Motifs found mechanically by counting every element-and-bond-order
    combination over the GDSC2 training drugs and over an unconstrained run's
    output, then keeping those the training set barely contains. Answers *does
    the surrogate have training support for this?* -- a narrower, checkable
    claim about the model rather than about chemistry.

Why either is needed: an unconstrained 40,000-evaluation run drove all 20 seeds
to boron-saturated acyclic oligomers with predicted ln(IC50) of -17 to -21,
8-12 log units below any GDSC2 label. Every one of those molecules is
RDKit-valid. The surrogate applies no feasibility pressure of its own, and
exactly one training drug contains boron, so "add more boron" is a degenerate
ascent direction the search finds within ~25 generations.

The two ``screen`` functions are deliberately given distinct names here, since
:mod:`~.interface` selects between them at runtime::

    from DRP_Fitness_Functions.gpdrp.filters import (
        structural_screen, motif_screen, PENALTY_FITNESS,
    )
"""

from __future__ import annotations

from .motif import ALL_MOTIF_NAMES, DEFAULT_MOTIF_SET, MOTIF_DESCRIPTIONS, MOTIF_SETS
from .motif import describe as describe_motifs
from .motif import passes as passes_motifs
from .motif import screen as motif_screen
from .penalty import PENALTY_FITNESS, penalty_fitness
from .structural import ALL_RULE_NAMES, RULE_DESCRIPTIONS
from .structural import describe as describe_alerts
from .structural import passes as passes_structural
from .structural import screen as structural_screen

#: Accepted values for ``filter_mode``.
FILTER_MODES = ('chemistry', 'motif')

__all__ = [
    'FILTER_MODES',
    'PENALTY_FITNESS',
    'penalty_fitness',
    # hand-authored chemistry screen
    'structural_screen',
    'passes_structural',
    'describe_alerts',
    'ALL_RULE_NAMES',
    'RULE_DESCRIPTIONS',
    # vocabulary-derived motif screen
    'motif_screen',
    'passes_motifs',
    'describe_motifs',
    'MOTIF_SETS',
    'DEFAULT_MOTIF_SET',
    'ALL_MOTIF_NAMES',
    'MOTIF_DESCRIPTIONS',
]
