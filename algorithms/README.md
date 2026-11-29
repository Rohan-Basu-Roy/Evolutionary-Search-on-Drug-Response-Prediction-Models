# `algorithms` — search algorithms

One subpackage per optimizer. `mu_lambda` is the only one implemented today.

```bash
cd algorithms/mu_lambda
./run_mu_lambda.sh                # defaults, seed 42
./run_mu_lambda.sh 7              # seed 7
SEED=7 N_GEN=5000 ./run_mu_lambda.sh
./run_seeds.sh 1 20               # a 20-seed sweep + summary CSV
```

## What an optimizer depends on

Two contracts, and nothing else:

| | Supplied by | Methods used |
| --- | --- | --- |
| **variation** | `Variation.MoleculeGenerator` | `generate_initial_population`, `mutate_as_smiles`, `crossover_as_smiles`, `validate_as_smiles`, `decode_to_smiles` |
| **fitness** | anything in `DRP_Fitness_Functions` | `calculate`, `calculate_batch` |

So an optimizer never learns which surrogate is scoring its molecules or which
representation it is mutating. Both are command-line choices.

## `mu_lambda`

Each generation builds λ offspring from μ parents by mutation (optionally
crossover), then selects the best μ from parents **and** offspring together.
The `+` is what makes it elitist: the best molecule found is never lost.

| File | What it is |
| --- | --- |
| `main.py` | CLI. Picks the fitness function, encoding and chemistry box |
| `optimizer.py` | The strategy itself |
| `individual.py` | One evaluated molecule |
| `performance.py` | Convergence figures (PNG + PDF) |
| `summarize.py` | Best molecules out of finished runs, as CSV |
| `run_mu_lambda.sh` | One run, every knob at the top of the file |
| `run_seeds.sh` | A seed sweep, appending to one summary CSV |

`λ × n_gen` is the evaluation budget: `20 × 2000` = 40,000, `20 × 5000` =
100,000.

### Evaluation is batched per generation

All λ offspring are generated first, then scored in one `calculate_batch` call.
That matters because a surrogate behind a subprocess boundary — as GPDRP is —
can fan a batch across its worker pool, while one-at-a-time evaluation pays
per-molecule latency serially. Mutation is pure RDKit and sub-millisecond, so
generating the batch up front costs nothing.

Batching changes only *when* evaluation happens, never the sequence of random
draws, so a given `--seed` produces the same candidate molecules either way.

## Configuring a run

Every variable in `run_mu_lambda.sh` has a default and can be overridden from
the environment, so you can edit the file or override per run:

```bash
INFERENCE_MODE=average \
CELL_LINES_FILE=../../DRP_Fitness_Functions/gpdrp/starting_sets/gdsc2_cell_lines.txt \
FILTER_MODE=motif MOTIF_SET=rare2 N_GEN=5000 \
./run_mu_lambda.sh 3
```

| Group | Variables |
| --- | --- |
| Fitness function | `FITNESS` |
| Strategy | `MU`, `LAMBDA`, `N_GEN`, `TOURNAMENT_SIZE`, `CROSSOVER_RATE` |
| Search space | `ATOM_SET`, `ENCODING`, `INITIAL_POPULATION_FILE` |
| GPDRP target | `INFERENCE_MODE`, `CELL_LINE`, `CELL_LINES_FILE` |
| GPDRP model | `GPDRP_DIR`, `GPDRP_PYTHON`, `POOL_SIZE` |
| GPDRP gates | `QED_MIN`, `SA_MAX` |
| GPDRP screen | `FILTER_MODE`, `MOTIF_SET`, `DISABLE_FILTER`, `NO_STRUCTURAL_FILTER` |
| Output | `OUTPUT_DIR`, `SAVE_FREQUENCY`, `LOG_FREQUENCY`, `VERBOSE`, `FORCE_OVERWRITE` |
| Sweep only | `PARALLEL`, `RESULTS_ROOT`, `RUN_PREFIX`, `SUMMARY_FILE` |

Anything the script does not know about is passed straight through to
`main.py`, so `./run_mu_lambda.sh 7 --crossover-rate 0.3 --verbose` works.

`--help` depends on which fitness function is selected, because the selected
function contributes its own flags:

```bash
python main.py --fitness-function gpdrp --help
```

### Single vs. average

`INFERENCE_MODE=single` scores against one cell line (`CELL_LINE`).
`INFERENCE_MODE=average` scores against a panel and averages; set
`CELL_LINES_FILE` to restrict that panel, or leave it empty for all ~550 lines.
Bundled lists are in `DRP_Fitness_Functions/gpdrp/starting_sets/`.

### Two guards worth knowing about

- **`run_mu_lambda.sh` refuses to overwrite a non-empty output directory.** A
  full run is hours of compute. Set `OUTPUT_DIR` elsewhere, or
  `FORCE_OVERWRITE=1` to mean it.
- **`run_seeds.sh` keeps going when a seed fails**, and appends each seed's
  result as it finishes — so an interrupted sweep keeps everything completed so
  far rather than losing the lot.

With `PARALLEL > 1`, keep `PARALLEL × POOL_SIZE` at or below your core count:
each seed starts its own pool of inference workers.

## Output

| File | Contents |
| --- | --- |
| `run.log` | The run's log, inside its own directory so concurrent seeds stay separate |
| `all_molecules_database.json` | Every molecule evaluated, with its descriptors |
| `population_gen_NNNN.json` | Population snapshots, every `SAVE_FREQUENCY` generations |
| `performance_metrics.json` | Per-generation best, mean and SD |

```bash
python -m algorithms.mu_lambda.performance results/gpdrp_seed_7
python -m algorithms.mu_lambda.performance --seeds results/gpdrp_seed_* -o results/figures
python -m algorithms.mu_lambda.summarize results/gpdrp_seed_7 --top 25
```

Per-generation statistics are computed over usable molecules only. Including
penalty values would make the mean a measure of how many offspring the screen
rejected rather than of how the population is doing.

## Adding an optimizer

Make a sibling subpackage that drives a `MoleculeGenerator` and a fitness
function through the two contracts above. Nothing in `Variation` or
`DRP_Fitness_Functions` needs to change.
