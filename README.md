# Evolutionary Search on Drug Response Prediction Models

Evolutionary search for anticancer agents, using a drug-response prediction
model as the surrogate fitness function.

**Work in progress.** Interfaces and defaults still move between commits.

## Setup

```bash
conda env create -f environment.yml && conda activate chemo-evo
```

You also need a **GPDRP checkout** — the trained weights, model definition and
cell-line expression data are not bundled here. Clone it separately, put it
where `GPDRP_DIR` points, and give it its own environment with torch and
torch-geometric: inference runs there as a subprocess, because those versions
will not coexist with the RDKit this project uses.

Check what resolved on your machine:

```bash
python -m DRP_Fitness_Functions.gpdrp
```

Two GPDRP checkouts exist in the wild and they are **different models**
(215 drugs / 460 cell lines vs. 173 / 550, disagreeing by ~2 log units on the
same molecule). This project uses the GDSC2 one; see `analysis/README.md`.

## Layout

| Package | What it does |
| --- | --- |
| `Variation/` | Mutation, crossover, validation — how molecules change |
| `DRP_Fitness_Functions/` | Surrogate models — how molecules are scored |
| `algorithms/` | Search strategies |
| `analysis/` | Post-hoc tools; nothing here runs during a search |

The two contracts between them are narrow on purpose: an optimizer talks to
variation through five methods and to a fitness function through two
(`calculate`, `calculate_batch`), so neither side knows what the other is.

## Run a search

```bash
cd algorithms/mu_lambda
./run_mu_lambda.sh 7                       # seed 7
INFERENCE_MODE=average N_GEN=5000 ./run_mu_lambda.sh 7
./run_seeds.sh 1 20                        # sweep + summary CSV
```

Every knob is an environment variable at the top of the script — strategy
(`MU`, `LAMBDA`, `N_GEN`, `CROSSOVER_RATE`), target (`CELL_LINE`,
`INFERENCE_MODE`, `CELL_LINES_FILE`), gates (`QED_MIN`, `SA_MAX`), screen
(`FILTER_MODE`), output. Unknown flags pass through to `main.py`.

## Supported modes

| | Options | Notes |
| --- | --- | --- |
| Algorithm | `mu_lambda` | Elitist (μ+λ) evolution strategy |
| Fitness function | `gpdrp` | Objective `lnic50`, minimized |
| Encoding | `smiles` | Registry-based; SELFIES etc. plug in |
| Atom set | `gpdrp`, `drug` | Allowed elements + size/weight window |
| Inference | `single`, `average` | One cell line, or a panel averaged |
| Pre-inference screen | `chemistry`, `motif` | Not combinable — a run picks one |

The screens exist because the surrogate applies no feasibility pressure of its
own: an unconstrained 40,000-evaluation run drove all 20 seeds to boron
oligomers predicted 8–12 log units below any training label.

## Analysis tools

```bash
# what the model was trained on — counts, molecules, cell lines
python -m analysis.GPDRP_analysis.training_set

# everything about one molecule: descriptors, screens, prediction
python -m analysis.GPDRP_analysis.molecule_profile "<smiles>" --cell-line 22RV1
python -m analysis.GPDRP_analysis.molecule_profile "<smiles>"   # all 460 lines

# motif vocabulary of the training drugs, and motifs in one molecule
python -m analysis.GPDRP_analysis.motif_vocabulary
python -m analysis.GPDRP_analysis.motif_profile "<smiles>" --vs-gdsc2
```

With a cell line, `molecule_profile` compares the prediction against the GDSC2
measurement where one exists. Without one, it reports the distribution across
the panel — mean, SD, and the most and least sensitive lines.

## More

Each package has its own README with the detail: `Variation/`,
`DRP_Fitness_Functions/`, `algorithms/`, `analysis/`.

## Attribution and License

This project is adapted from [Molecular-Evolution](https://github.com/DominicMashak/Molecular-Evolution) by
Dominic Mashak, licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Copyright (c) 2025 Dominic Mashak

**Modifications:** NLO and SmartCADD support removed. Quantum chemistry calculations removed. GPDRP support added

## References

1. D. Mashak, *Molecular-Evolution*. GitHub repository.
   https://github.com/DominicMashak/Molecular-Evolution

2. Y. Yang and P. Li, "GPDRP: a multimodal framework for drug response
   prediction with graph transformer," *BMC Bioinformatics*, vol. 24,
   no. 1, 2023. https://doi.org/10.1186/s12859-023-05618-0

3. H.-G. Beyer and H.-P. Schwefel, "Evolution strategies – A comprehensive
   introduction," *Natural Computing*, vol. 1, pp. 3–52, 2002.
   https://doi.org/10.1023/A:1015059928466

4. A. E. Eiben and J. E. Smith, *Introduction to Evolutionary Computing*,
   2nd ed. Berlin: Springer, Natural Computing Series, 2015.
   https://doi.org/10.1007/978-3-662-44874-8

5. W. Yang, J. Soares, P. Greninger, et al., "Genomics of Drug Sensitivity
   in Cancer (GDSC): a resource for therapeutic biomarker discovery in
   cancer cells," *Nucleic Acids Research*, vol. 41, no. D1, pp. D955–D961,
   2013. https://doi.org/10.1093/nar/gks1111
   Data available at https://www.cancerrxgene.org/downloads/bulk_download