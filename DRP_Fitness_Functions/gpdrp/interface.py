"""
The GPDRP fitness function.

:class:`GPDRPInterface` is what an optimizer holds. It exposes two methods --
``calculate(smiles)`` and ``calculate_batch(smiles_list)`` -- and that pair is
the whole contract between the search and the surrogate.

Prefer ``calculate_batch``. An optimizer that produces a whole generation at
once (mu+lambda, random sampling) should hand over the entire batch so it can
be fanned across the worker pool; ``calculate`` is a one-element convenience
wrapper and evaluates serially.

Four stages, cheapest first, each short-circuiting
--------------------------------------------------
0. **Structural screen.** Either the hand-authored chemistry rules or the
   vocabulary-derived motifs (see :mod:`.filters`). A molecule that cannot
   exist teaches nothing, so it never costs an inference call.
1. **QED.** Drug-likeness floor.
2. **SA score.** Synthetic-accessibility ceiling.
3. **GPDRP inference.** Only for survivors, batched across the worker pool.

Stage 0 exists because the surrogate supplies no feasibility pressure of its
own. An unconstrained 40,000-evaluation run converged on boron oligomers with
predicted ln(IC50) of -17 to -21, 8-12 log units below any GDSC2 label, in
every one of 20 seeds. See :mod:`.filters` for the diagnosis.

Rejections are not errors
-------------------------
A screened or filtered molecule comes back with ``error``, ``penalty: True``
and ``penalty_fitness``, which is how the optimizers already assign a
max-penalty fitness. Returning a result for every input, in order, means the
caller never has to align two lists.
"""

from __future__ import annotations

import atexit
from typing import Any, Dict, List, Optional

from . import config
from .filters import (
    DEFAULT_MOTIF_SET,
    FILTER_MODES,
    PENALTY_FITNESS,
    describe_alerts,
    describe_motifs,
    motif_screen,
    structural_screen,
)
from .worker import GPDRPWorkerPool

#: Defaults for the drug-likeness gates. Both are deliberately loose: they are
#: there to keep the search in a plausible region, not to pick a drug.
DEFAULT_QED_MIN = 0.3
DEFAULT_SA_MAX = 6.0

#: Default cell line, used when ``mode='single'``.
DEFAULT_CELL_LINE = '22RV1'

#: Physicochemical window for the intravenous-chemotherapy descriptor profile.
#: Computed and reported on every accepted molecule, but NOT enforced -- the
#: QED and SA gates do the filtering. Kept because the descriptors are useful
#: in post-run analysis.
IV_PROFILE = {
    'mol_weight': (100.0, 1200.0),
    'logp': (-4.0, 5.0),
    'hbd_max': 10,
    'hba_max': 20,
    'psa': (15.0, 350.0),
    'rotatable_bonds_max': 20,
    'logs_gse_min': -5.0,
}


class GPDRPInterface:
    """Scores molecules by GPDRP-predicted ln(IC50).

    Args:
        cell_line: Cell line for ``mode='single'``.
        verbose: Print a line per molecule saying why it was accepted or
            rejected.
        qed_min: Reject molecules below this QED.
        sa_max: Reject molecules above this synthetic-accessibility score
            (1 = easy, 10 = hard).
        mode: ``'single'`` scores against one cell line; ``'average'`` scores
            against the whole panel and averages.
        gpdrp_dir: GPDRP checkout. Defaults to :func:`config.gpdrp_dir`.
        cell_lines_file: In ``'average'`` mode, restrict the panel to the names
            in this file instead of using all of them.
        pool_size: Inference workers. Defaults to :func:`config.pool_size`.
        structural_filter: Run stage 0 at all. ``False`` is for ablations: it
            is what produced the boron oligomers.
        disabled_filters: Rule or motif names to skip, e.g.
            ``('azo_group', 'nitrogen_catenation')`` to allow triazene
            prodrugs like dacarbazine.
        filter_mode: ``'chemistry'`` for the hand-authored rules,
            ``'motif'`` for the vocabulary-derived set. Not combinable.
        motif_set: Which derived set ``filter_mode='motif'`` enforces.
        python_executable: Interpreter for the GPDRP environment.
    """

    def __init__(
        self,
        cell_line: str = DEFAULT_CELL_LINE,
        verbose: bool = False,
        qed_min: float = DEFAULT_QED_MIN,
        sa_max: float = DEFAULT_SA_MAX,
        mode: str = 'single',
        gpdrp_dir: Optional[str] = None,
        cell_lines_file: Optional[str] = None,
        pool_size: Optional[int] = None,
        structural_filter: bool = True,
        disabled_filters: Optional[List[str]] = None,
        filter_mode: str = 'chemistry',
        motif_set: str = DEFAULT_MOTIF_SET,
        python_executable: Optional[str] = None,
    ):
        if mode not in ('single', 'average'):
            raise ValueError(f"mode must be 'single' or 'average', got {mode!r}")
        if filter_mode not in FILTER_MODES:
            raise ValueError(
                f'filter_mode must be one of {list(FILTER_MODES)}, got {filter_mode!r}'
            )

        self.cell_line = cell_line
        self.verbose = verbose
        self.qed_min = qed_min
        self.sa_max = sa_max
        self.mode = mode
        self.gpdrp_dir = str(config.gpdrp_dir(gpdrp_dir))
        self.cell_lines_file = cell_lines_file

        self.structural_filter = structural_filter
        self.disabled_filters = list(disabled_filters or [])
        self.filter_mode = filter_mode
        self.motif_set = motif_set

        #: How many times each rule fired, for post-run analysis of what the
        #: search is actually trying to exploit.
        self.filter_stats: Dict[str, int] = {}

        self.pool_size = pool_size
        self.python_executable = python_executable
        self._pool: Optional[GPDRPWorkerPool] = None

        # sascorer is an RDKit contrib script; resolving it here means a
        # missing contrib tree fails at construction, not 40,000 molecules in.
        self._sascorer = config.load_sascorer()

        # Subprocesses outlive an exception in the search loop unless something
        # reaps them.
        atexit.register(self.close)

    # ── lifecycle ────────────────────────────────────────────────────────────

    def _get_pool(self) -> GPDRPWorkerPool:
        if self._pool is None:
            self._pool = GPDRPWorkerPool(
                self.gpdrp_dir,
                pool_size=self.pool_size,
                python_executable=self.python_executable,
            )
        return self._pool

    def close(self) -> None:
        """Terminate the inference workers. Safe to call repeatedly."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> 'GPDRPInterface':
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ── stage 0: structural screen ───────────────────────────────────────────

    def _screen(self, smiles: str) -> List[str]:
        """Run the configured screen. Empty list means proceed."""
        if not self.structural_filter:
            return []
        if self.filter_mode == 'motif':
            return motif_screen(
                smiles, disabled=self.disabled_filters, motif_set=self.motif_set
            )
        return structural_screen(smiles, disabled=self.disabled_filters)

    def _describe_alerts(self, alerts: List[str]) -> str:
        describe = describe_motifs if self.filter_mode == 'motif' else describe_alerts
        return describe(alerts)

    # ── stages 1-2: descriptors ──────────────────────────────────────────────

    def _compute_properties(self, smiles: str) -> Optional[Dict[str, Any]]:
        """RDKit descriptors, QED and SA score. ``None`` if unparseable.

        Nothing here rejects on the IV profile; the window is computed and
        reported, and the QED and SA gates in :meth:`calculate_batch` decide.
        """
        try:
            import numpy as np
            from rdkit import Chem
            from rdkit.Chem import Descriptors, Lipinski, QED

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            mol_weight = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            psa = Descriptors.TPSA(mol)
            rotatable_bonds = Descriptors.NumRotatableBonds(mol)

            # General Solubility Equation. Melting point is not available, so
            # it is estimated from weight, aromatic ring count and flexibility
            # and clamped to a physically sensible range.
            n_aromatic_rings = Lipinski.NumAromaticRings(mol)
            melting_point_est = float(np.clip(
                45.0 + 0.4 * mol_weight + 25.0 * n_aromatic_rings - 5.0 * rotatable_bonds,
                25.0, 350.0,
            ))
            logs_gse = 0.5 - logp - 0.01 * (melting_point_est - 25.0)

            return {
                'qed': QED.qed(mol),
                'sa_score': self._sascorer.calculateScore(mol),
                'mol_weight': mol_weight,
                'logp': logp,
                'hbd': hbd,
                'hba': hba,
                'psa': psa,
                'rotatable_bonds': rotatable_bonds,
                'logs_gse': round(logs_gse, 3),
                'in_iv_profile': self._in_iv_profile(
                    mol_weight, logp, hbd, hba, psa, rotatable_bonds, logs_gse
                ),
            }
        except Exception:
            return None

    @staticmethod
    def _in_iv_profile(mol_weight, logp, hbd, hba, psa, rotatable_bonds, logs_gse) -> bool:
        """Does this molecule sit inside :data:`IV_PROFILE`? Reported, not enforced."""
        return (
            IV_PROFILE['mol_weight'][0] <= mol_weight <= IV_PROFILE['mol_weight'][1]
            and IV_PROFILE['logp'][0] <= logp <= IV_PROFILE['logp'][1]
            and hbd <= IV_PROFILE['hbd_max']
            and hba <= IV_PROFILE['hba_max']
            and IV_PROFILE['psa'][0] <= psa <= IV_PROFILE['psa'][1]
            and rotatable_bonds <= IV_PROFILE['rotatable_bonds_max']
            and logs_gse >= IV_PROFILE['logs_gse_min']
        )

    # ── public API ───────────────────────────────────────────────────────────

    def molecular_properties(self, smiles: str) -> Optional[Dict[str, Any]]:
        """RDKit descriptors, QED and SA score for one molecule.

        The same values the QED and SA gates are applied to, exposed so a
        profiling tool reports exactly what the search filtered on rather than
        recomputing it and risking a different answer. ``None`` if RDKit cannot
        parse the SMILES.
        """
        return self._compute_properties(smiles)

    def screen(self, smiles: str) -> List[str]:
        """Structural alerts for one molecule under the configured screen.

        Empty means the molecule would reach the surrogate.
        """
        return self._screen(smiles)

    def describe_alerts(self, alerts: List[str]) -> str:
        """Render alert names as one human-readable line."""
        return self._describe_alerts(alerts)

    def predict_per_cell_line(
        self,
        smiles: str,
        cell_lines_file: Optional[str] = None,
    ) -> Dict[str, float]:
        """Predicted ln(IC50) against every cell line in a panel.

        The whole distribution, not just its mean -- which is what makes
        "most sensitive cell line" and "spread across the panel" answerable.

        Args:
            cell_lines_file: Restrict the panel to the cell lines named in this
                file. Defaults to this interface's own ``cell_lines_file``.

        Returns:
            ``{cell_line: ln_ic50}``.

        Raises:
            RuntimeError: if the molecule could not be scored at all. This is
                a direct query rather than a step in a search, so a failure is
                raised instead of being folded into a penalty fitness.
        """
        panel = cell_lines_file if cell_lines_file is not None else self.cell_lines_file
        results = self._get_pool().calculate_batch(
            [smiles], 'per_cell', self.cell_line, panel
        )
        if not results:
            raise RuntimeError(f'No result returned for {smiles}')

        result = results[0]
        if result.get('error'):
            raise RuntimeError(f'GPDRP could not score {smiles}: {result["error"]}')
        return result['per_cell']

    def calculate(self, smiles: str) -> Dict[str, Any]:
        """Score one molecule.

        Convenience wrapper around ``calculate_batch([smiles])[0]``. Prefer
        :meth:`calculate_batch` for a whole generation.
        """
        return self.calculate_batch([smiles])[0]

    def calculate_batch(self, smiles_list: List[str]) -> List[Dict[str, Any]]:
        """Score many molecules at once.

        Returns one dict per input, in input order. On success it carries
        ``lnic50`` plus the descriptors; on rejection, ``error`` with
        ``penalty: True`` and ``penalty_fitness``.
        """
        screened = self._prefilter(smiles_list)
        survivors = [smiles for smiles, props, error in screened if error is None]
        predictions = self._infer(survivors)
        return self._assemble(screened, predictions)

    # ── internals ────────────────────────────────────────────────────────────

    def _prefilter(self, smiles_list: List[str]) -> List[tuple]:
        """Run stages 0-2. Returns ``[(smiles, properties, error), ...]``."""
        screened = []

        for smiles in smiles_list:
            alerts = self._screen(smiles)
            if alerts:
                for alert in alerts:
                    self.filter_stats[alert] = self.filter_stats.get(alert, 0) + 1
                if self.verbose:
                    print(f"REJECTED (structure: {','.join(alerts)}): {smiles}")
                screened.append(
                    (smiles, None, f'Structural alert: {self._describe_alerts(alerts)}')
                )
                continue

            properties = self._compute_properties(smiles)
            if properties is None:
                screened.append(
                    (smiles, None, f'Could not compute descriptors: {smiles}')
                )
            elif properties['qed'] < self.qed_min:
                if self.verbose:
                    print(f"REJECTED (QED={properties['qed']:.3f} "
                          f'< {self.qed_min}): {smiles}')
                screened.append(
                    (smiles, None, f"QED too low: {properties['qed']:.3f}")
                )
            elif properties['sa_score'] > self.sa_max:
                if self.verbose:
                    print(f"REJECTED (SA={properties['sa_score']:.3f} "
                          f'> {self.sa_max}): {smiles}')
                screened.append(
                    (smiles, None, f"SA score too high: {properties['sa_score']:.3f}")
                )
            else:
                screened.append((smiles, properties, None))

        return screened

    def _infer(self, survivors: List[str]) -> Dict[str, Dict[str, Any]]:
        """Stage 3: run the surrogate on the survivors.

        A pool-level failure is reported once per molecule rather than raised,
        so one bad generation does not end a multi-hour run.
        """
        if not survivors:
            return {}

        try:
            results = self._get_pool().calculate_batch(
                survivors, self.mode, self.cell_line, self.cell_lines_file
            )
            return dict(zip(survivors, results))
        except Exception as exc:
            if self.verbose:
                print(f'GPDRP inference failed for this batch: {exc}')
            self.close()
            return {smiles: {'error': f'GPDRP inference failed: {exc}'}
                    for smiles in survivors}

    def _assemble(
        self,
        screened: List[tuple],
        predictions: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merge screen outcomes and predictions back into input order."""
        out: List[Dict[str, Any]] = []

        for smiles, properties, error in screened:
            if error is not None:
                out.append({
                    'error': error,
                    'penalty': True,
                    'penalty_fitness': PENALTY_FITNESS,
                })
                continue

            result = predictions.get(
                smiles, {'error': 'No prediction returned for this molecule'}
            )
            if result.get('error'):
                out.append({
                    'error': result['error'],
                    'penalty': True,
                    'penalty_fitness': PENALTY_FITNESS,
                })
                continue

            lnic50 = result['lnic50']
            if self.verbose:
                print(f"ACCEPTED  QED={properties['qed']:.3f}  "
                      f'LNIC50={lnic50:.4f}  {smiles}')
            out.append({
                'lnic50': lnic50,
                'qed': properties['qed'],
                'sa_score': properties['sa_score'],
                'mol_weight': properties['mol_weight'],
                'logp': properties['logp'],
                'hbd': properties['hbd'],
                'hba': properties['hba'],
                'psa': properties['psa'],
                'rotatable_bonds': properties['rotatable_bonds'],
                'logs_gse': properties['logs_gse'],
                'in_iv_profile': properties['in_iv_profile'],
            })

        return out
