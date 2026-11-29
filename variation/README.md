# `variation` — molecular variation operators

Everything needed to **propose** molecules for an evolutionary search: mutation,
crossover, validation, and initial-population synthesis. Nothing here knows how
a molecule is *scored*, which is what keeps the fitness side (GPDRP inference
and its structural screens) independently swappable.

```python
from variation import MoleculeGenerator

generator = MoleculeGenerator(seed=42, atom_set='gpdrp', encoding='smiles')
child = generator.mutate_as_smiles('CC(=O)Nc1ccccc1')
```

## What a search algorithm uses

An optimizer only needs five methods, and all five speak SMILES:

| Method | Purpose |
| --- | --- |
| `generate_initial_population(size)` | Synthesise a starting population |
| `mutate_as_smiles(smiles)` | One offspring from one parent |
| `crossover_as_smiles(s1, s2)` | One offspring from two parents |
| `validate_as_smiles(smiles)` | Is this inside the chemistry box? |
| `decode_to_smiles(solution)` | Internal encoding → SMILES |

Because the contract is this narrow, the search layer never learns which
representation is being mutated. Archive-based algorithms that store solutions
in the internal encoding can use the `*_in_encoding` variants instead.

## Layout

| File | Contents |
| --- | --- |
| `generator.py` | `MoleculeGenerator` — the facade above; no encoding-specific branches |
| `mutation.py` | The seven SMILES operators, and the validator |
| `crossover.py` | Fragment-swap crossover (encoding-agnostic, works on RDKit mols) |
| `atom_sets.py` | Chemistry boxes: allowed elements, size and weight windows |
| `seeds.py` | Base-molecule libraries for synthesising a population |
| `encodings/` | The representation abstraction; `smiles.py` is the only one shipped |

## The seven mutation operators

Each makes one local edit and lets RDKit's sanitizer decide whether the result
is a molecule. Operators are drawn by weight and retried up to ten times, since
random edits fail often and a different operator usually succeeds.

| Id | Name | Effect |
| --- | --- | --- |
| 1 | `change_bond` | Flip a bond between single and double |
| 2 | `add_atom_inline` | Splice an atom into a bond (lengthens the skeleton) |
| 3 | `add_branch` | Hang a new atom off an existing one |
| 4 | `delete_atom` | Remove a heavy atom |
| 5 | `change_atom` | Retype an atom in place, keeping its bonds |
| 6 | `add_ring` | Bond two unbonded atoms to close a ring |
| 7 | `delete_ring` | Remove a ring bond to open it |

Operators 2 and 3 differ in which elements they may use: an inserted atom needs
two bonds, so operator 2 draws only from the multivalent subset, while operator
3 can place a halogen at a terminal position.

Crossover cuts each parent at one **acyclic single** bond, so ring systems are
inherited whole. A parent with no acyclic single bond — a fused aromatic like
quinoline — cannot be crossed, and `crossover_as_smiles` returns `None`.

## Validation is a cheap gate, not a feasibility screen

`validate` enforces only the chemistry box: connectivity, no triple bonds,
allowed elements, no formal charges, and the size and weight window. It will
happily pass strained or synthetically implausible structures. The real
filtering — drug-likeness, structural feasibility, motif constraints — runs on
the fitness side, immediately before surrogate inference.

## Three extension points

Each is a registry. None requires editing the code that consumes it.

**A chemistry box** — a different element set or size window:

```python
from variation import AtomSet, register_atom_set

register_atom_set(AtomSet(
    name='no_halogen',
    atoms=('C', 'N', 'O', 'S'),
    multivalent=('C', 'N', 'O', 'S'),
    atomic_numbers=frozenset({1, 6, 7, 8, 16}),
    mw_max=600.0,
    max_atoms=40,
))
```

Then `--atom-set no_halogen`. A box that sets `max_atoms` overrides whatever a
caller passes to `validate()`: an applicability domain is not a caller's
preference. `gpdrp` sets 65.

**An encoding** — a different representation to search in. Implement four
methods and register the class:

```python
# variation/encodings/selfies.py
from . import Encoding, register_encoding

class SelfiesEncoding(Encoding):
    name = 'selfies'
    def from_smiles(self, smiles): ...      # SMILES → this representation
    def to_smiles(self, solution): ...      # and back
    def mutate(self, solution): ...         # perturb in-representation; retry internally
    def validate(self, solution, max_atoms=30): ...

register_encoding(SelfiesEncoding)
```

Add it to `_load_builtins()` in `encodings/__init__.py` and `--encoding selfies`
works everywhere. Notes for implementers:

- SMILES is the interchange format, so you only need to be convertible to and
  from it. Crossover, the screens, and GPDRP inference all stay untouched.
- `self.smiles_validator` is inherited — use it rather than building another.
- `mutate()` should retry internally. A naive single-attempt implementation
  fails roughly 40% of the time; the SMILES encoding retries ten times.
- Adaptive-weighting hooks (`mutation_weights`, `success_rates`,
  `adapt_weights`) are optional. Skip them and the generator's adaptive
  machinery goes inert rather than breaking.

**A base-molecule library** — the scaffolds a synthesised population starts
from:

```python
from variation.seeds import register_base_library
register_base_library('gpdrp', ('c1ccccc1', 'C1CCNCC1'), overwrite=True)
```

## Reproducibility

`MoleculeGenerator` seeds and draws from the global `random` module rather than
a private `random.Random`. That is deliberate: it keeps the draw sequence
identical to the original `molev_utils` implementation, so a given `--seed`
reproduces previously published runs molecule for molecule. Verified by direct
comparison — mutation, crossover, validation, weights, and success rates all
match the original bit for bit on seed 42.
