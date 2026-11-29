"""One evaluated molecule."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


def safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce to float, falling back to ``default`` for ``None`` or junk.

    A fitness function can return ``None`` for a property it could not compute.
    Letting that reach the population would make every comparison raise, so it
    becomes a number here.
    """
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


@dataclass
class Individual:
    """A molecule, its fitness, and everything the fitness function reported.

    Attributes:
        smiles: The molecule.
        fitness: Value of the objective being optimized. For a molecule the
            fitness function rejected, this is the signed max penalty, so it
            sorts strictly worse than any real prediction under either
            direction.
        generation: Generation this molecule first appeared in.
        natoms: Atom count, tracked because runs drift toward the size cap.
        properties: Every other field the fitness function returned --
            descriptors, the objective itself, whatever a model chooses to
            report. Passed through rather than filtered so a new fitness
            function needs no change here.
    """

    smiles: str
    fitness: float
    generation: int
    natoms: int = 0
    properties: Dict[str, Any] = field(default_factory=dict)

    def __lt__(self, other: 'Individual') -> bool:
        """Order by raw fitness. Direction is the optimizer's business."""
        return self.fitness < other.fitness

    def to_dict(self) -> Dict[str, Any]:
        """Flatten for JSON, with properties merged in at the top level."""
        record = {
            'smiles': self.smiles,
            'fitness': self.fitness,
            'generation': self.generation,
            'natoms': self.natoms,
        }
        record.update(self.properties)
        return record
