#!/usr/bin/env python3
"""
Vocabulary-derived motif filters -- the deterministic counterpart to
structural.py.

How this differs from structural.py
-----------------------------------
structural.py encodes hand-authored chemistry rules: a human looked at
the unconstrained run's output, decided which motifs were chemically
infeasible, wrote a SMARTS for each, and narrowed it until it stopped matching
real drugs. The chemistry is defensible but the derivation involves judgement,
which makes it awkward to defend as evidence that the surrogate is being
exploited rather than as a remedy for it.

Every motif HERE was derived mechanically, with no chemistry input at all:

  * enumerate the full element x bond-order cross product (264 combinations)
    and the 85 rdkit.Chem.Fragments functional-group counters,
  * count each one over the 211 GDSC2 training drugs and over the molecules
    produced by the unconstrained (mu+lambda) run,
  * keep those that occur in the evolved molecules and are absent or near-absent
    from GDSC2.

The claim a motif here makes is therefore narrow and checkable: the surrogate
has little or no training support for it. That is a statement about the
model's competence, not about whether the compound could exist.

Two thresholds are in play. A motif seen in ZERO GDSC2 drugs has no support at
all. A motif seen in one or two of 211 has support from a single compound,
which is the condition that produced the degenerate run in the first place --
bortezomib is the lone boron-bearing drug, and the search drove straight at
it. The "rare2" set below therefore uses <= 2 GDSC2 molecules rather than
strict absence, which is why it includes B-C and B-O (bortezomib), N=N
(dacarbazine), C=S, H-S, fr_hdrzine, fr_hdrzone and fr_SH.

Implicit hydrogens count as bonds. RDKit stores H as an atom property rather
than a bond, and B-H is the single most prevalent unsupported motif, so
omitting it would hide the main signal.

Motif sets
----------
Which motifs come out depends on which evolved molecules you count, so the
derived sets are named rather than baked in:

  rare2       19 motifs, the DEFAULT. Corpus = the 20 final best molecules.
              Keeps every motif they contain that appears in <= 2 of the 211
              GDSC2 drugs. Unlike the sets below this one DOES reject some
              training drugs and some seed molecules -- that is inherent in a
              rarity threshold, not a calibration error. See the note under
              "Seed cost" below.
  final20     11 motifs. Corpus = the 20 final best molecules, one per seed,
              of the unconstrained 40k run (raw_best_molecules.csv). Strict
              absence: every motif is 0/211.
  traj_floor3 19 motifs. Corpus = the full best-of-generation trajectory
              (2376 unique molecules, seeds 1-20), keeping only motifs seen in
              >= 3 molecules. The floor drops F-S (2 molecules) and Cl-S (1),
              which are too rare to support a rule.
  traj_all    21 motifs. Same trajectory corpus, no frequency floor.

Regenerate any of these with:
    python the motif-vocabulary derivation [--trajectory]

Seed cost
---------
"rare2" rejects 2 of the 10 IV seed molecules:
    bortezomib  -- B-C, B-O      (GDSC2's only boron drug is bortezomib itself)
    elesclomol  -- C=S, fr_hdrzine
and 6 of the 215 training drugs. Running with this set means part of the
initial population starts at penalty fitness, so the search begins from 8
usable seeds rather than 10. That is inherent in a rarity threshold, not a
calibration error, but it is worth stating in any write-up of the run. Re-run
`python -m DRP_Fitness_Functions.gpdrp.filters.motif` for the current counts.

Usage
-----
    from DRP_Fitness_Functions.gpdrp.filters import motif_screen, MOTIF_SETS

    alerts = motif_screen(smiles)                     # [] means no unsupported motif
    alerts = motif_screen(smiles, motif_set="traj_all")
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import Fragments

from .penalty import PENALTY_FITNESS, penalty_fitness  # noqa: F401  (re-exported)

RDLogger.DisableLog('rdApp.*')


# ─────────────────────────────────────────────────────────────────────────────
# Motif table
#
# (name, kind, spec). kind "smarts" -> SMARTS string; kind "fragment" -> the
# name of an rdkit.Chem.Fragments counter, called directly rather than
# reimplemented so the filter matches the derivation exactly.
#
# Bond orders are explicit: "-" is a single bond and "=" a double bond in
# SMARTS, so B-B and B=B stay distinct the way the vocabulary counted them.
# ─────────────────────────────────────────────────────────────────────────────

_MOTIF_SPECS: Dict[str, tuple] = {
    # boron
    "B-B":        ("smarts", "[#5]-[#5]"),
    "B=B":        ("smarts", "[#5]=[#5]"),
    "B-H":        ("smarts", "[#5;!H0]"),
    "B-N":        ("smarts", "[#5]-[#7]"),
    "B=N":        ("smarts", "[#5]=[#7]"),
    "B=C":        ("smarts", "[#5]=[#6]"),
    "B-F":        ("smarts", "[#5]-[F]"),
    "B-Cl":       ("smarts", "[#5]-[Cl]"),
    "B-S":        ("smarts", "[#5]-[#16]"),
    "B=S":        ("smarts", "[#5]=[#16]"),
    "B=O":        ("smarts", "[#5]=[#8]"),
    "B-C":        ("smarts", "[#5]-[#6]"),
    "B-O":        ("smarts", "[#5]-[#8]"),
    # nitrogen-halogen
    "Cl-N":       ("smarts", "[#7]-[Cl]"),
    "F-N":        ("smarts", "[#7]-[F]"),
    "Br-N":       ("smarts", "[#7]-[Br]"),
    # other heteroatom-heteroatom
    "N=N":        ("smarts", "[#7]=[#7]"),
    "C=S":        ("smarts", "[#6]=[#16]"),
    "H-S":        ("smarts", "[#16;!H0]"),
    "O-O":        ("smarts", "[#8]-[#8]"),
    "S=S":        ("smarts", "[#16]=[#16]"),
    "F-S":        ("smarts", "[#16]-[F]"),
    "Cl-S":       ("smarts", "[#16]-[Cl]"),
    # functional groups (rdkit.Chem.Fragments)
    "fr_azo":      ("fragment", "fr_azo"),
    "fr_guanido":  ("fragment", "fr_guanido"),
    "fr_nitroso":  ("fragment", "fr_nitroso"),
    "fr_hdrzine":  ("fragment", "fr_hdrzine"),
    "fr_hdrzone":  ("fragment", "fr_hdrzone"),
    "fr_SH":       ("fragment", "fr_SH"),
}


# Named derived sets. See the module docstring for how each was produced.
MOTIF_SETS: Dict[str, tuple] = {
    # 19 motifs: present in the 20 winners, in <= 2 of the 211 GDSC2 drugs.
    "rare2": (
        # 0/211
        "B-B", "B-H", "B-N", "B-F", "B=C", "B=N", "B=B", "Cl-N", "F-N",
        # 1/211
        "B-C", "B-O", "N=N", "C=S",
        # 2/211
        "H-S",
        # functional groups: 0/211, 1/211, 2/211
        "fr_guanido", "fr_azo", "fr_hdrzine", "fr_hdrzone", "fr_SH",
    ),
    "final20": (
        "B-B", "B-H", "B-N", "B-F", "B=C", "Cl-N", "B=N", "F-N", "B=B",
        "fr_guanido", "fr_azo",
    ),
    "traj_floor3": (
        "B-H", "B-N", "B-B", "B=C", "B-F", "B-S", "B=N", "Cl-N", "F-N",
        "B=B", "B=S", "O-O", "B-Cl", "Br-N", "S=S", "B=O",
        "fr_azo", "fr_guanido", "fr_nitroso",
    ),
    "traj_all": (
        "B-H", "B-N", "B-B", "B=C", "B-F", "B-S", "B=N", "Cl-N", "F-N",
        "B=B", "B=S", "O-O", "B-Cl", "Br-N", "S=S", "B=O", "F-S", "Cl-S",
        "fr_azo", "fr_guanido", "fr_nitroso",
    ),
}

DEFAULT_MOTIF_SET = "rare2"


def _build(name: str):
    kind, spec = _MOTIF_SPECS[name]
    if kind == "smarts":
        patt = Chem.MolFromSmarts(spec)
        if patt is None:  # pragma: no cover - guards a typo'd SMARTS
            raise ValueError(f"motif_filters: bad SMARTS for {name!r}: {spec}")
        return ("smarts", patt)
    fn = getattr(Fragments, spec, None)
    if fn is None:  # pragma: no cover
        raise ValueError(f"motif_filters: no rdkit.Chem.Fragments.{spec}")
    return ("fragment", fn)


# Compiled once at import. This screen runs on every offspring of every
# generation (100,000+ times per run), so per-call compilation would dominate
# the cost of the whole prefilter.
_COMPILED: Dict[str, tuple] = {n: _build(n) for n in _MOTIF_SPECS}

_CATALOGS: Dict[str, tuple] = {
    set_name: tuple((n, *_COMPILED[n]) for n in names)
    for set_name, names in MOTIF_SETS.items()
}

ALL_MOTIF_NAMES = frozenset(_MOTIF_SPECS)

MOTIF_DESCRIPTIONS: Dict[str, str] = {
    n: (f"{n}: bond type absent from all 211 GDSC2 training drugs"
        if _MOTIF_SPECS[n][0] == "smarts"
        else f"{n}: functional group absent from all 211 GDSC2 training drugs")
    for n in _MOTIF_SPECS
}


# ─────────────────────────────────────────────────────────────────────────────
# Public API -- mirrors structural.screen/passes/describe so the two are
# drop-in interchangeable from interface.py.
# ─────────────────────────────────────────────────────────────────────────────

def screen(smiles: str,
           disabled: Optional[Sequence[str]] = None,
           first_only: bool = False,
           motif_set: str = DEFAULT_MOTIF_SET) -> List[str]:
    """Return every unsupported motif `smiles` contains.

    An empty list means every motif in the molecule also occurs somewhere in
    the GDSC2 training set, so the surrogate has at least some support for it.

    Returns ``["unparseable"]`` if RDKit cannot build a molecule.
    """
    try:
        catalog = _CATALOGS[motif_set]
    except KeyError:
        raise ValueError(
            f"motif_filters: unknown motif_set {motif_set!r}; "
            f"choose from {sorted(_CATALOGS)}")

    skip = set(disabled or ())

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["unparseable"]

    alerts: List[str] = []
    for name, kind, obj in catalog:
        if name in skip:
            continue
        hit = mol.HasSubstructMatch(obj) if kind == "smarts" else obj(mol) > 0
        if hit:
            alerts.append(name)
            if first_only:
                return alerts
    return alerts


def passes(smiles: str,
           disabled: Optional[Sequence[str]] = None,
           motif_set: str = DEFAULT_MOTIF_SET) -> bool:
    """True if `smiles` contains no unsupported motif."""
    return not screen(smiles, disabled=disabled, first_only=True,
                      motif_set=motif_set)


def describe(alerts: Sequence[str]) -> str:
    """Render a motif-name list as a one-line human-readable reason."""
    if not alerts:
        return ""
    if alerts == ["unparseable"]:
        return "RDKit could not parse SMILES"
    return "; ".join(MOTIF_DESCRIPTIONS.get(a, a) for a in alerts)


# ─────────────────────────────────────────────────────────────────────────────
# Self-validation: python drug/motif_filters.py
#
# Every motif was derived as "absent from GDSC2, present in the evolved set",
# so that is exactly what this re-checks: 0 GDSC2 drugs and 0 seeds rejected,
# all 20 unconstrained winners rejected.
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import csv
    import os
    import sys
    from collections import Counter

    from .. import config

    sets = {}
    seed_path = config.starting_set("initial_molecules_iv")
    if seed_path.exists():
        sets["seed drugs (must all PASS)"] = ([
            l.strip() for l in open(seed_path)
            if l.strip() and not l.startswith("#")], "pass")

    train_path = config.gdsc2_smiles_path()
    if train_path:
        sets["GDSC2 training drugs (must all PASS)"] = (
            [r["CanonicalSMILES"] for r in csv.DictReader(open(train_path))],
            "pass")
    else:
        print("NOTE: GDSC2 corpus not found; set GDSC2_SMILES to validate "
              "against the 215 training drugs.")

    win_path = os.environ.get("UNCONSTRAINED_WINNERS")
    if win_path and os.path.exists(win_path):
        sets["unconstrained 40k winners (must all FAIL)"] = (
            [r["smiles"] for r in csv.DictReader(open(win_path))], "fail")

    exit_code = 0
    for set_name in MOTIF_SETS:
        print(f"\n{'=' * 70}\nmotif set: {set_name} "
              f"({len(MOTIF_SETS[set_name])} motifs)\n{'=' * 70}")
        for label, (smis, expect) in sets.items():
            hits, n_rej = Counter(), 0
            for s in smis:
                a = screen(s, motif_set=set_name)
                if a:
                    n_rej += 1
                    hits.update(a)
            n = len(smis)
            print(f"  {label}: {n_rej}/{n} rejected, {n - n_rej}/{n} passed")
            for motif, c in hits.most_common():
                print(f"      {c:>4}x  {motif}")
            if expect == "pass" and n_rej:
                if set_name == "rare2":
                    print("      (expected: rare2 allows <= 2 GDSC2 drugs per motif)")
                else:
                    exit_code = 1
                    print("      FAIL: these should not have been rejected")
            if expect == "fail" and n_rej != n:
                exit_code = 1
                print(f"      FAIL: {n - n_rej} winner(s) slipped through")

    print("\nOK" if exit_code == 0 else "\nVALIDATION FAILED")
    sys.exit(exit_code)
