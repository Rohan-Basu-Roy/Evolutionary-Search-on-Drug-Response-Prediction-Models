# `DRP_Fitness_Functions` — drug-response models as fitness functions

Each subpackage wraps one drug-response surrogate behind the same two-method
contract. GPDRP is the only one implemented today.

```python
from DRP_Fitness_Functions.gpdrp import GPDRPInterface

with GPDRPInterface(cell_line='22RV1', mode='single') as fitness:
    results = fitness.calculate_batch(['CC(=O)Nc1ccccc1'])
```

**Check your setup first** — this prints every path it resolved on this machine:

```bash
python -m DRP_Fitness_Functions.gpdrp
```

## The contract

| Method | Returns |
| --- | --- |
| `calculate(smiles)` | one result dict |
| `calculate_batch(smiles_list)` | one result dict per input, **in input order** |

A scored molecule carries `lnic50` plus descriptors (`qed`, `sa_score`,
`mol_weight`, `logp`, `hbd`, `hba`, `psa`, `rotatable_bonds`, `logs_gse`,
`in_iv_profile`). A rejected one carries `error`, `penalty: True` and
`penalty_fitness` — which is what the optimizers already key off to assign a
max-penalty fitness. Every input gets a result, so callers never align two
lists.

**Prefer `calculate_batch`.** It fans a whole generation across the worker pool;
`calculate` is a one-element wrapper and runs serially.

GPDRP's objective is `lnic50`, **minimized** — lower predicted IC50 is a more
potent compound.

## The environment boundary

This is the one structural thing to know. GPDRP needs torch 1.11 and
torch-geometric 2.0, which will not coexist with the newer RDKit the search side
uses. Inference therefore runs in a **separate conda environment**, as
persistent subprocesses.

```
      search environment (rdkit, numpy)        GPDRP environment (torch, PyG)
      ─────────────────────────────────        ──────────────────────────────
      interface.py   ← the fitness fn
      filters/       ← screens
      config.py      ← path resolution
      worker.py      ─── spawns ──────────────▶ server.py  (persistent worker)
                         JSON over              inference.py (model + graph)
                         stdin/stdout                 │
                                                      ▼
                                              GPDRP checkout: model.pth,
                                              model/gin.py, data/
```

`inference.py` and `server.py` are **plain scripts, not package modules**: no
relative imports, nothing imported from the rest of this package. Configuration
crosses as the `GPDRP_DIR` environment variable; data crosses as the
line-delimited JSON protocol documented at the top of `server.py`. Adding a
package import to either file breaks the worker, and it surfaces only as an
unhelpful startup timeout — so don't.

## Configuration

Nothing is hardcoded. `config.py` resolves everything, with an override and a
real error message for each.

| What | Env var | Default |
| --- | --- | --- |
| GPDRP checkout | `GPDRP_DIR` | `~/Documents/GitHub/GPDRP`, then `~/GPDRP` |
| GPDRP interpreter | `GPDRP_PYTHON` | `<conda root>/envs/GPDRP/bin/python`, then `conda info --base` |
| Inference workers | `GPDRP_POOL_SIZE` | `min(6, cores - 1)` |
| GDSC2 corpus (screen validation only) | `GDSC2_SMILES` | `~/Documents/GitHub/GPDRP_GDSC2/data/drugsmile_GDSC.csv` |

`sascorer` needs no configuration: it is an RDKit *contrib* script, so it is
found through the running RDKit's own `RDConfig.RDContribDir` and follows
whichever environment is active.

Set `GPDRP_POOL_SIZE` when running several seeds at once — each process would
otherwise claim a full pool and oversubscribe the machine.

## How a molecule is scored

Four stages, cheapest first, each short-circuiting:

| Stage | Gate | Cost |
| --- | --- | --- |
| 0 | structural screen (`filters/`) | SMARTS matches |
| 1 | QED floor (`qed_min`, default 0.3) | RDKit descriptors |
| 2 | SA ceiling (`sa_max`, default 6.0) | RDKit descriptors |
| 3 | GPDRP inference | a forward pass in a worker |

Stage 0 exists because **the surrogate supplies no feasibility pressure of its
own.** An unconstrained 40,000-evaluation run drove all 20 seeds to
boron-saturated acyclic oligomers with predicted ln(IC50) of −17 to −21, 8–12
log units below any GDSC2 label. Every one of those molecules is RDKit-valid:
chemical validity is not chemical feasibility. Exactly one of the 215 training
drugs contains boron (bortezomib), so "add more boron" is a degenerate ascent
direction the search finds within ~25 generations.

Two screens are available, and they are **not combinable** — a run picks one:

- `filter_mode='chemistry'` (default) — 13 hand-authored feasibility rules.
  Asks *could this compound exist?* Rejects 0/10 seeds and 1/215 GDSC2 drugs
  (dacarbazine, whose triazene is its mechanism).
- `filter_mode='motif'` — motifs derived mechanically as absent or near-absent
  from GDSC2. Asks *does the surrogate have training support for this?*, a
  narrower and more checkable claim. Four named sets; `rare2` (default) costs
  2 of the 10 IV seeds, which is inherent in a rarity threshold rather than a
  calibration error.

Re-validate either screen against the seeds and the GDSC2 corpus:

```bash
python -m DRP_Fitness_Functions.gpdrp.filters.structural
python -m DRP_Fitness_Functions.gpdrp.filters.motif
```

Set `UNCONSTRAINED_WINNERS` to a run's `best_molecules.csv` to also assert that
every rule still rejects all of them.

## Single vs. average

`mode='single'` scores against one cell line. `mode='average'` scores against
the whole panel and averages, optionally restricted by `cell_lines_file`:

```python
from DRP_Fitness_Functions.gpdrp import config
GPDRPInterface(mode='average',
               cell_lines_file=str(config.starting_set('gdsc2_cell_lines')))
```

Average mode parses each molecule's graph once and reuses it across all cell
lines, so it costs one RDKit parse rather than ~550.

## Bundled data

`starting_sets/` holds the seed molecules and cell-line lists, reachable by name
via `config.starting_set(...)`:

| File | Contents |
| --- | --- |
| `initial_molecules_iv.txt` | 10 IV chemotherapy seeds — the screens' calibration set |
| `initial_molecules.txt` | 10 seeds for GPDRP evolution |
| `initial_molecules_gdsc2.txt` | 10 seeds ranked under the GDSC2 model |
| `gdsc2_cell_lines.txt` | 460 GDSC2 cell lines |
| `ovarian_cell_lines.txt` | 18 ovarian lines |

Not bundled: the GPDRP checkout itself (weights, model definition, expression
matrix). Point `GPDRP_DIR` at your clone.

## Standalone inference

For debugging, straight from the GPDRP environment, no search involved:

```bash
GPDRP_DIR=~/Documents/GitHub/GPDRP \
  ~/miniconda3/envs/GPDRP/bin/python DRP_Fitness_Functions/gpdrp/inference.py \
  --smiles 'CC(=O)Nc1ccccc1' --cell-line 22RV1
```

## Adding another model

Make a sibling subpackage exposing `calculate` and `calculate_batch` with the
same result shape, then add an entry to `FITNESS_FUNCTIONS` in
`__init__.py`. Because the contract is just those two methods, no optimizer
changes.
