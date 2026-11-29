"""
Search algorithms.

Each subpackage is one optimizer. They share two contracts and nothing else:

* **variation** -- :class:`Variation.MoleculeGenerator`, for mutation,
  crossover, validation and initial populations.
* **fitness** -- any object with ``calculate(smiles)`` and
  ``calculate_batch(smiles_list)``, which is what everything in
  :mod:`DRP_Fitness_Functions` provides.

So an optimizer never knows which surrogate is scoring its molecules or which
representation it is mutating. Both are chosen on the command line.

Available now:

``mu_lambda``
    (mu + lambda) evolution strategy. Single-objective and elitist: parents and
    offspring compete together, so the best molecule found is never lost.
"""
