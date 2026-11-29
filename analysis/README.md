# `analysis` — what the model saw, and what the search did

Post-hoc analysis. Nothing here runs during a search.

One subpackage per model. `GPDRP_analysis` is the only one today.

## `GPDRP_analysis/training_set.py`

Writes a reference listing of the data GPDRP was built from: the counts, every
molecule, every cell line.

```bash
python -m analysis.GPDRP_analysis.training_set              # -> training_set.txt
python -m analysis.GPDRP_analysis.training_set --split train
python -m analysis.GPDRP_analysis.training_set --gpdrp-dir ~/GPDRP --stdout
```

Current output — `training_set.txt`, from `GPDRP_GDSC2`:

```
Number of Molecules = 215
Number of Cell Lines = 460
Drug Cell Line Pairs = 92017
```

### Two things the numbers hide

**There are two checkouts, and they are different models.**

| Checkout | Molecules | Cell lines | Pairs |
| --- | ---: | ---: | ---: |
| `GPDRP_GDSC2` | 215 | 460 | 92,017 |
| `GPDRP` | 173 | 550 | 80,056 |

They disagree: bortezomib against 22RV1 scores −3.75 under GDSC2 and −5.76
under the other. `GPDRP_GDSC2` is this project's model — it is what the batch
seed sweeps used, what the structural and motif screens were calibrated
against, and what the bundled `gdsc2_cell_lines.txt` matches exactly. It is the
default `config.gpdrp_dir` resolves to. `training_set_GPDRP_original.txt` is
the same listing for the other checkout, kept so the difference is visible
rather than surprising.

**The split is cell-blind.** Cell lines are partitioned 80/10/10 and every
(drug, cell line) pair follows its cell line, so the weights were fit on 367 of
those 460 cell lines while seeing essentially all 215 drugs:

| Split | Cell lines | Molecules | Pairs |
| --- | ---: | ---: | ---: |
| train | 367 | 215 | 73,847 |
| val | 46 | 215 | 9,099 |
| test | 47 | 215 | 9,071 |
| **all** | **460** | **215** | **92,017** |

That asymmetry is the applicability domain, and it is why an evolved molecule's
predicted ln(IC50) deserves more suspicion than a held-out cell line's: the
model has seen every one of these drugs, and none of the search's.

The header counts describe the whole panel (`--split all`, the default), since
that is the dataset the model was built from; pass `--split train` for the
73,847 pairs the weights were actually fit on.

### Why the split is recomputed rather than read off

GPDRP ships no manifest of what went into training. `training_set.py` reads the
checkout's own `cell_ge.txt`, `drugsmile_GDSC.csv` and `drug_cl_ic.csv` and
reproduces `preprocess.save_blind_cell_matrix` exactly — including its
one-based position counter, which puts one fewer cell line in training than
`int(0.8 n)` would suggest.

Counting the CSVs instead would be wrong in both directions: `drug_cl_ic.csv`
overstates training by 20%, and `drugsmile_GDSC.csv` says nothing about which
cell lines the model ever saw.

The reproduction is verified against the processed tensors the model was fit
on — `data/processed/GDSC_{train,val,test}_cell_blind.pt` hold exactly
73,847 / 9,099 / 9,071 graphs, matching this script's counts for `GPDRP_GDSC2`,
and 64,216 / 7,940 / 7,900 for `GPDRP`.

## `GPDRP_analysis/molecule_profile.py`

Everything known about one molecule: descriptors, screen verdicts, and what
GPDRP predicts for it.

```bash
# one cell line, compared against GDSC2 where a measurement exists
python -m analysis.GPDRP_analysis.molecule_profile "CC(=O)Nc1ccccc1" --cell-line 22RV1

# no cell line -> the whole 460-line GDSC2 panel
python -m analysis.GPDRP_analysis.molecule_profile "CC(=O)Nc1ccccc1"

python -m analysis.GPDRP_analysis.molecule_profile "<smiles>" --json   # all 460 values
```

**With `--cell-line`** it reports the predicted ln(IC50) and, when the molecule
is one GDSC2 contains, the measured value and the signed error beside it:

```
GPDRP PREDICTION - cell line 22RV1
  Predicted LN_IC50       -3.7544
  GDSC2 measured          -4.6205
  Prediction error        +0.8660 log units
```

**Without one** it scores the molecule against all 460 cell lines and reports
the distribution — mean, standard deviation, median, range, and the five most
and least sensitive lines. A mean alone hides whether a compound is broadly
active or active against a handful of lines.

### Three different "no match" answers

They are not the same thing, so the report says which:

| Case | Reported as |
| --- | --- |
| Molecule is not in GDSC2 (anything a search invented) | `no match - molecule is not in GDSC2` |
| In GDSC2, but never measured against that cell line | `no match - <drug> was never measured against <line>` |
| Measured | the value(s), plus the prediction error |

Matching goes through **RDKit canonical SMILES**, not string equality, so
bortezomib written a different way still matches rather than looking like a
novel compound.

### Replicate measurements are shown, not averaged

3,202 GDSC2 pairs were measured twice and the replicates differ by a median of
1.19 log units — up to 8.03. Both values are printed, with their spread, so a
comparison against a noisy reference is visibly a comparison against a noisy
reference:

```
  GDSC2 measured          0.4946, 4.4647   (2 replicates)
    replicate mean        2.4797
    replicate spread      3.9701 log units
  Prediction error        -2.9575 log units
```

### The gates are open here

A profile is built with `qed_min=0.0` and `sa_max=99.0` on purpose. The job is
to report what a molecule *is* and let you judge it against whatever thresholds
a run used; narrow gates would turn `QED 0.21` into `rejected` and lose the
number. Both screens are reported side by side, since a run uses one or the
other.

## `GPDRP_analysis/motif_vocabulary.py`

Builds the motif vocabulary of the GDSC2 drugs GPDRP was trained on.

```bash
python -m analysis.GPDRP_analysis.motif_vocabulary   # -> motif_vocabulary.{txt,csv}
```

104 motifs over 211 distinct structures — 39 element-by-bond, 65 RDKit
functional groups. Each line reports both statistics, because they answer
different questions:

```
C-C   present in 210/211 molecules (99.5%), 1,669 occurrences, mean 7.95 per molecule containing it, max 47 in Temsirolimus
B-C   present in 1/211 molecules (0.5%), 1 occurrences, mean 1.00 per molecule containing it, max 1 in Bortezomib
```

**"present in"** is the support question — how many distinct drugs contain the
motif at all. **"mean per molecule containing it"** is conditional on presence,
so never below 1; the unconditional mean is in the CSV as `mean_over_corpus`.

The report ends with a **single-compound support** section: the 13 element-bond
and 9 functional-group motifs carried by one or two drugs. That list is where a
prediction has the least evidence behind it, and it independently reproduces
the counts `motif_filters.py` was calibrated on — B-C and B-O in bortezomib
alone, N=N in dacarbazine, C=S in elesclomol, H-S in two.

### Two vocabularies, both mechanical

Neither involves a judgement about which substructures matter — that is the
point. A motif derived this way supports a checkable claim about the model's
training support rather than a chemical opinion.

- **element × bond** — for every bond, the `(element, element, bond order)`
  triple with elements sorted: `B-B`, `B=C`, `C:C`, `C-N`. Implicit hydrogens
  count as pseudo-bonds, because RDKit stores H as an atom property and `B-H`
  is the single most prevalent motif in what an unconstrained run converges on.
- **rdkit.Chem.Fragments** — all 85 `fr_*` counters, called directly rather
  than reimplemented.

### The corpus is 211, not 215

215 rows → 213 without the two platinum complexes → 211 after salts are reduced
to parent and two duplicate structures merged. A bond-motif vocabulary cannot
represent a metal coordination sphere, and a counterion's bonds describe the
formulation rather than the drug. `--all-rows` counts over everything instead.

## `GPDRP_analysis/motif_profile.py`

The motifs in one molecule, with counts.

```bash
python -m analysis.GPDRP_analysis.motif_profile "CC(=O)Nc1ccccc1"
python -m analysis.GPDRP_analysis.motif_profile "<smiles>" --vs-gdsc2
```

```
ELEMENT x BOND  (6 motifs)
  C-H: 8
  C:C: 6
  C-N: 2
  C-C: 1
  C=O: 1
  H-N: 1
```

`--vs-gdsc2` adds what makes a count mean something — how many training drugs
contain each motif, with the unsupported ones flagged:

```
  B-H: 8        NOT IN GDSC2
  C-H: 4        in 211/211 GDSC2 drugs
  B-B: 3        NOT IN GDSC2
  B-C: 3        in 1/211 GDSC2 drugs   <- single-compound support
  N=N: 1        in 1/211 GDSC2 drugs   <- single-compound support

5 motif(s) with little or no training support: B-H, B-B, B-C, B-N, N=N
```

That is the boron pathology, visible per molecule.

Support figures are read from `motif_vocabulary.csv` when it exists and
rebuilt from the dataset when it does not. Counterions are stripped by default,
matching how the vocabulary was built; `--keep-salts` turns that off.

## `GPDRP_analysis/motifs.py`

The motif definition itself, shared by both scripts. Kept in one place because
if the two disagreed, the profiler could report a motif the vocabulary has
never heard of and the comparison that makes either useful would be
meaningless.


## `GPDRP_analysis/gdsc2.py`

Shared reader for a checkout's `cell_ge.txt`, `drugsmile_GDSC.csv` and
`drug_cl_ic.csv`, plus canonical-SMILES lookup and the 211-structure corpus.
One place that knows the file layout, so nothing here can drift into a
different idea of what the data says.


## Output files

| File | Contents |
| --- | --- |
| `training_set.txt` | The default listing, from `GPDRP_GDSC2` |
| `training_set_GPDRP_original.txt` | The same, from the `GPDRP` checkout |
| `motif_vocabulary.txt` | 104 motifs over the 211 training structures |
| `motif_vocabulary.csv` | The same, machine-readable |

Molecule profiles are printed rather than written by default; pass `-o` to keep
one.
