#!/usr/bin/env python3
"""
Hand-authored structural feasibility filters, applied BEFORE GPDRP inference.

Motivation
----------
An unconstrained (μ+λ) run (μ=10, λ=20, 2000 generations = 40,000 evaluations,
no QED/SA gate) drove every one of its 20 seeds to the same degenerate optimum:
boron-saturated, non-aromatic, acyclic oligomers pinned at the 65-heavy-atom
cap, with predicted lnIC50 of -17 to -21.

Those predictions are pure extrapolation. The GDSC2 training set
(the GDSC2 corpus) holds 215 drugs, of which
exactly ONE contains boron -- bortezomib, with a single B as a B(OH)2
boronic acid -- and ZERO contain a B-B bond. Training lnIC50 labels span
-8.64 to +10.17; the winners sit 8-12 log units below anything ever observed.
The GNN has one unconfounded example tying the boron node feature to high
potency and no counter-evidence, so "add more boron" is the degenerate ascent
direction, and the GA finds it within ~25 generations.

Every one of those SMILES is RDKit-*valid* -- RDKit's valence model accepts
tricoordinate boron without asking whether the compound can exist. Chemical
validity is not chemical feasibility. This module supplies the missing
feasibility pressure, as a cheap substructure screen that runs before the
model so rejected molecules never cost an inference call.

Calibration
-----------
Every rule below was tuned against three sets:
  * the 10 seed drugs in starting_sets/initial_molecules_iv.txt
  * all 215 GDSC2 training drugs
  * the 20 winners of the unconstrained 40k-eval run
and kept only if it rejects 0/10 seeds. All rules are 0/215 on the training
set except `nitrogen_catenation` and `azo_group`, which both match exactly one
drug -- dacarbazine, whose triazene IS its mechanism. Those two are the only
rules with a known true-drug false positive; disable them via `disabled=` if
you ever want triazene prodrugs in scope.

Re-run that validation with:
    python -m DRP_Fitness_Functions.gpdrp.filters.structural

Usage
-----
    from DRP_Fitness_Functions.gpdrp.filters import structural_screen, PENALTY_FITNESS

    alerts = structural_screen(smiles)   # [] means feasible
    if alerts:
        fitness = PENALTY_FITNESS        # (or -PENALTY_FITNESS when maximizing)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rdkit import Chem, RDLogger

from .penalty import PENALTY_FITNESS, penalty_fitness  # noqa: F401  (re-exported)

RDLogger.DisableLog('rdApp.*')


# ─────────────────────────────────────────────────────────────────────────────
# Rule table
#
# (name, tier, SMARTS, rationale). A molecule matching ANY rule is rejected.
# Tier 1 = not an isolable compound. Tier 2 = isolable but not assay-viable.
# ─────────────────────────────────────────────────────────────────────────────

_SMARTS_RULES: Sequence[tuple] = (
    # ── Tier 1: boron ────────────────────────────────────────────────────────
    # 219 B-B bonds across the 20 winners; every molecule had 6-16, with
    # contiguous B-chains up to 6 atoms. Boron does not catenate like carbon:
    # localized 2c-2e B-B bonds exist only in diboranes(4) (B2pin2, B2cat2)
    # where BOTH borons carry pi-donor O/N plus steric protection, or in
    # closo/nido boranes and carboranes held together by delocalized 3c-2e
    # bonding. Open alkyl B-B-B chains have no precedent as isolable species.
    ("boron_catenation", 1, "[#5]~[#5]",
     "B-B bond: boron does not catenate outside diboranes(4)/carborane cages"),

    # 482 B-H bonds across the winners; BH2/BH3 termini in 18/20. RDKit fills
    # tricoordinate boron's open valence with implicit H, so "BBC" is really
    # H2B-BH-CH3. Free-B-H alkylboranes are pyrophoric, dimerize through
    # B-H-B bridges (cf. B2H6), and hydrolyze on contact with water.
    ("boron_hydride", 1, "[#5;!H0]",
     "B-H: alkylboranes with free B-H are pyrophoric and hydrolyze in water"),

    # Borenes/methyleneboranes (19 across 11/20 winners) need extreme kinetic
    # stabilization (Mes*-type) and are often only matrix-observable.
    ("boron_multiple_bond", 1, "[#5]=,#*",
     "B=X / B#X: multiply-bonded boron needs extreme steric protection"),

    # The rule that separates these molecules from bortezomib. 436 of the 534
    # boron atoms in the winners (82%) had no O/N neighbour. A trialkylborane
    # is a bare empty-2p Lewis acid: classically pyrophoric, hydrolyzed by
    # water. Bortezomib's single B is a B(OH)2 boronic acid -- two oxygen lone
    # pairs fill the vacant p orbital, giving a bench-stable, water-compatible
    # reversible covalent warhead. Exempting B with any O/N neighbour keeps
    # boronic acids, boronate esters and aminoboranes in scope.
    ("boron_no_pi_donor", 1, "[#5;X3;!$([#5]~[#7,#8])]",
     "tricoordinate B with no O/N pi-donor: pyrophoric trialkylborane"),

    # R2B-F is a fluoride-transfer agent; hydrolyzes to boronic acid + HF.
    ("boron_halide", 1, "[#5]-[F,Cl,Br,I]",
     "B-halogen: haloborane, a fluoride-transfer agent that hydrolyzes to HF"),

    # ── Tier 1: cumulenes and hypervalent sulfur ─────────────────────────────
    # A two-coordinate carbon bearing two double bonds: allene/ketene/
    # cumulene centre. Substituted cumulene chains polymerize, and the
    # =C=N / =C=S variants the mutator produces have no synthetic route.
    # Scoped to a 2-coordinate CARBON so it does not match sulfones,
    # sulfoximines, nitro groups or phosphates (a naive *=*=* matches 26/215
    # training drugs for exactly that reason).
    ("cumulene_center", 1, "[#6X2](=[*])=[*]",
     "cumulated double bonds at carbon (allene/ketene/cumulene)"),

    # Sulfur carrying an explicit H at a valence other than 2 -- the "[SH]="
    # SMILES artifact, not a real oxidation state. Scoped by the H so it
    # spares every legitimate sulfoxide, sulfone and sulfonamide.
    ("hypervalent_sulfur", 1, "[#16;!H0;!v2]",
     "S-H at valence != 2: not a real oxidation state, a SMILES artifact"),

    # ── Tier 2: nitrogen catenation and N-heteroatom bonds ───────────────────
    # The nitrogen analogue of the boron problem: 34 N~N~N across the winners.
    # Triazanes/triazenes are unstable to energetic. Scoped to non-aromatic N
    # so triazoles and tetrazoles pass.
    # NOTE: matches dacarbazine (1/215 training drugs), whose triazene is its
    # mechanism of action. Disable this rule if triazene prodrugs are in scope.
    ("nitrogen_catenation", 2, "[NX3,NX2;!a]~[NX3,NX2;!a]~[NX3,NX2;!a]",
     "3+ catenated non-aromatic N (triazane/triazene): unstable to energetic"),

    # 12 azo groups across 9/20 winners; a canonical genotoxicity alert and a
    # PAINS hit. Also matches dacarbazine -- same caveat as above.
    ("azo_group", 2, "[NX2;!a]=[NX2;!a]",
     "non-aromatic azo N=N: genotoxicity alert (PAINS azo_A)"),

    # Chloramines/fluoroamines are powerful oxidants and halogenating agents
    # (bleach chemistry). 9/20 winners; 0/215 training drugs.
    ("n_halogen", 2, "[#7]-[F,Cl,Br,I]",
     "N-halogen: chloramine/fluoroamine, a strong oxidant and halogenating agent"),

    # O-N single bonds homolyze and are a standard genotoxicity alert. Carved
    # out so hydroxamic acids survive -- a naive [NX3]-[OX2] rejects 4/215
    # training drugs, all of them HDAC/MEK inhibitors built on C(=O)NHOH.
    ("n_o_single_bond", 2,
     "[NX3;!$(N[CX3]=[OX1,SX1])]-[OX2;!$(O[CX3]=O)]",
     "N-O single bond outside a hydroxamic acid: homolysis/genotoxicity alert"),
)


def _build_catalog() -> List[tuple]:
    """Compile every SMARTS once at import.

    This screen runs on every offspring of every generation -- 40,000+ times
    per run -- so recompiling patterns per call would be the dominant cost of
    the whole prefilter.
    """
    catalog = []
    for name, tier, smarts, why in _SMARTS_RULES:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:  # pragma: no cover - guards against a typo'd SMARTS
            raise ValueError(f"structural_filters: bad SMARTS for rule {name!r}: {smarts}")
        catalog.append((name, tier, patt, why))
    return catalog


_CATALOG = _build_catalog()


# ─────────────────────────────────────────────────────────────────────────────
# Non-SMARTS rules (whole-molecule properties)
# ─────────────────────────────────────────────────────────────────────────────

# Max boron atoms per molecule. The GDSC2 training set tops out at 1 (bortezomib),
# so >1 is already outside anything the model has supervision for; the winners
# carried 19-35.
MAX_BORON_ATOMS = 1


def _rule_boron_count(mol: Chem.Mol) -> bool:
    n_b = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 5)
    return n_b > MAX_BORON_ATOMS


# Fragments at or below this many heavy atoms are treated as counterions
# (Cl-, Br-, mesylate, NH3 ligands) rather than as a second molecular entity.
# Without this carve-out the rule rejects 9/215 training drugs purely for
# being recorded as salt forms -- BMS-345541 (HCl), cisplatin, oxaliplatin,
# obatoclax mesylate and friends.
_COUNTERION_MAX_HEAVY_ATOMS = 6


def _rule_multiple_fragments(mol: Chem.Mol) -> bool:
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return False
    parents = [f for f in frags
               if f.GetNumHeavyAtoms() > _COUNTERION_MAX_HEAVY_ATOMS]
    return len(parents) > 1


_PREDICATE_RULES: Sequence[tuple] = (
    ("boron_count", 1, _rule_boron_count,
     f"more than {MAX_BORON_ATOMS} boron atom(s); max in GDSC2 training set is 1"),
    ("multiple_fragments", 1, _rule_multiple_fragments,
     "two or more disconnected non-counterion fragments: not one molecular entity"),
)


ALL_RULE_NAMES = frozenset(
    [r[0] for r in _SMARTS_RULES] + [r[0] for r in _PREDICATE_RULES]
)

RULE_DESCRIPTIONS: Dict[str, str] = {
    **{name: why for name, _, _, why in _SMARTS_RULES},
    **{name: why for name, _, _, why in _PREDICATE_RULES},
}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def screen(smiles: str,
           disabled: Optional[Sequence[str]] = None,
           first_only: bool = False) -> List[str]:
    """Return the names of every structural alert `smiles` triggers.

    An empty list means the molecule is structurally feasible and worth
    spending a GPDRP inference call on.

    Args:
        smiles: SMILES string to screen.
        disabled: rule names to skip (e.g. ("azo_group", "nitrogen_catenation")
            to allow triazene prodrugs like dacarbazine).
        first_only: stop at the first alert. Cheaper when the caller only needs
            a pass/fail verdict; the full list is more useful for logging which
            pathologies the search is actually hitting.

    Returns:
        List of violated rule names, in catalog order. ``["unparseable"]`` if
        RDKit cannot build a molecule from the SMILES.
    """
    skip = set(disabled or ())

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["unparseable"]

    alerts: List[str] = []

    for name, _tier, patt, _why in _CATALOG:
        if name in skip:
            continue
        if mol.HasSubstructMatch(patt):
            alerts.append(name)
            if first_only:
                return alerts

    for name, _tier, predicate, _why in _PREDICATE_RULES:
        if name in skip:
            continue
        if predicate(mol):
            alerts.append(name)
            if first_only:
                return alerts

    return alerts


def passes(smiles: str, disabled: Optional[Sequence[str]] = None) -> bool:
    """True if `smiles` triggers no structural alert."""
    return not screen(smiles, disabled=disabled, first_only=True)


def describe(alerts: Sequence[str]) -> str:
    """Render a rule-name list as a one-line human-readable reason."""
    if not alerts:
        return ""
    if alerts == ["unparseable"]:
        return "RDKit could not parse SMILES"
    return "; ".join(f"{a} ({RULE_DESCRIPTIONS.get(a, '?')})" for a in alerts)


# ─────────────────────────────────────────────────────────────────────────────
# Self-validation: python drug/structural_filters.py
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import csv
    import os
    import sys
    from collections import Counter

    from .. import config

    def _read_seed_file(path):
        return [l.strip() for l in open(path)
                if l.strip() and not l.startswith("#")]

    sets = {}
    seed_path = config.starting_set("initial_molecules_iv")
    if seed_path.exists():
        sets["seed drugs (must all PASS)"] = (_read_seed_file(seed_path), "pass")

    train_path = config.gdsc2_smiles_path()
    if train_path:
        sets["GDSC2 training drugs (expect ~1 hit: dacarbazine)"] = (
            [r["CanonicalSMILES"] for r in csv.DictReader(open(train_path))], "pass")
    else:
        print("NOTE: GDSC2 corpus not found; set GDSC2_SMILES to validate "
              "against the 215 training drugs.")

    # The 20 winners of the unconstrained 40k run, which every rule must
    # reject. Produced by a search, so it only exists once one has been run.
    win_path = os.environ.get("UNCONSTRAINED_WINNERS")
    if win_path and os.path.exists(win_path):
        sets["unconstrained 40k-eval winners (must all FAIL)"] = (
            [r["smiles"] for r in csv.DictReader(open(win_path))], "fail")

    exit_code = 0
    for label, (smis, expect) in sets.items():
        hits = Counter()
        n_rejected = 0
        rejected_examples = []
        for s in smis:
            a = screen(s)
            if a:
                n_rejected += 1
                hits.update(a)
                rejected_examples.append((s, a))
        n = len(smis)
        print(f"\n=== {label} ===")
        print(f"  {n_rejected}/{n} rejected, {n - n_rejected}/{n} passed")
        for rule, c in hits.most_common():
            print(f"      {c:>4}x  {rule}")
        if expect == "pass" and "must all PASS" in label and n_rejected:
            exit_code = 1
            print("  FAIL: these should not have been rejected:")
            for s, a in rejected_examples:
                print(f"      {s[:70]}  ->  {a}")
        if expect == "fail" and n_rejected != n:
            exit_code = 1
            print(f"  FAIL: {n - n_rejected} winner(s) slipped through the screen")

    print(f"\n{len(ALL_RULE_NAMES)} rules active: {sorted(ALL_RULE_NAMES)}")
    print("OK" if exit_code == 0 else "VALIDATION FAILED")
    sys.exit(exit_code)
