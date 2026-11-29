"""
Where everything lives on this machine, and how to find it.

Every absolute path the GPDRP fitness function needs is resolved here, in one
place, with an environment-variable override and a usable error message when a
path is wrong. Nothing else in this package hardcodes a filesystem location.

Four things have to be located:

``GPDRP_DIR``
    The GPDRP checkout: the trained weights (``model.pth``), the model
    definition (``model/gin.py``), and the cell-line expression matrix under
    ``data/``. Override with the ``GPDRP_DIR`` environment variable.

``GPDRP_PYTHON``
    The interpreter for the ``GPDRP`` conda environment. GPDRP needs
    torch 1.11 / torch-geometric 2.0, which do not coexist with the newer RDKit
    this project's search side uses, so inference runs in its own environment
    as a subprocess. Override with ``GPDRP_PYTHON``.

``sascorer``
    An RDKit *contrib* script, not an installed package, so it is found through
    the running RDKit's own ``RDConfig.RDContribDir`` rather than a path. This
    needs no configuration and follows the active environment automatically.

``GDSC2_SMILES``
    The 215 GDSC2 training drugs, used only to re-validate the structural and
    motif screens -- not needed to run a search. Override with
    ``GDSC2_SMILES``.

Run ``python -m DRP_Fitness_Functions.gpdrp.config`` to print what resolved and
what did not.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# ── this package ─────────────────────────────────────────────────────────────

PACKAGE_DIR = Path(__file__).resolve().parent

#: Scripts that execute inside the GPDRP environment, on the far side of the
#: environment boundary. They are plain scripts, not package modules, and must
#: stay importable with nothing but their own directory on ``sys.path``.
INFERENCE_SCRIPT = PACKAGE_DIR / 'inference.py'
SERVER_SCRIPT = PACKAGE_DIR / 'server.py'

STARTING_SETS_DIR = PACKAGE_DIR / 'starting_sets'

# ── GPDRP checkout ───────────────────────────────────────────────────────────

# GPDRP_GDSC2 comes first deliberately. Two checkouts exist and they are
# different models, not two copies of one:
#
#   GPDRP_GDSC2   215 drugs, 460 cell lines,  92,017 measurements
#   GPDRP         173 drugs, 550 cell lines,  80,056 measurements
#
# GDSC2 is the one this project's results are built on: it is what the batch
# seed sweeps used, what the structural and motif screens were calibrated
# against (their rule counts are quoted per 215 drugs), and what the bundled
# gdsc2_cell_lines.txt list matches exactly. Defaulting to the other one would
# score every molecule against a model trained on a different panel, and
# nothing would look wrong -- the numbers would just quietly be about something
# else. Set GPDRP_DIR to override.
_GPDRP_DIR_CANDIDATES: Tuple[Path, ...] = (
    Path.home() / 'Documents' / 'GitHub' / 'GPDRP_GDSC2',
    Path.home() / 'Documents' / 'GitHub' / 'GPDRP',
    Path.home() / 'GPDRP_GDSC2',
    Path.home() / 'GPDRP',
)

#: Filename of the trained weights inside the GPDRP checkout.
MODEL_FILENAME = 'model.pth'


def gpdrp_dir(override: Optional[str] = None) -> Path:
    """Locate the GPDRP checkout.

    Resolution order: explicit argument, ``GPDRP_DIR`` environment variable,
    then the first existing candidate. The result is returned whether or not it
    exists, so callers can report a bad path rather than silently falling back
    to one that happens to be present -- use :func:`check` to validate.
    """
    if override:
        return Path(override).expanduser().resolve()
    from_env = os.environ.get('GPDRP_DIR')
    if from_env:
        return Path(from_env).expanduser().resolve()
    for candidate in _GPDRP_DIR_CANDIDATES:
        if candidate.is_dir():
            return candidate.resolve()
    return _GPDRP_DIR_CANDIDATES[0]


def model_path(override: Optional[str] = None) -> Path:
    """Path to the trained GPDRP weights."""
    return gpdrp_dir(override) / MODEL_FILENAME


# ── GPDRP environment interpreter ────────────────────────────────────────────

_CONDA_ROOTS: Tuple[Path, ...] = (
    Path.home() / 'miniconda3',
    Path.home() / 'anaconda3',
    Path.home() / 'miniforge3',
    Path.home() / 'mambaforge',
    Path('/opt/homebrew/Caskroom/miniconda/base'),
    Path('/opt/conda'),
)

#: Conda environment name holding torch + torch-geometric for GPDRP.
GPDRP_ENV_NAME = 'GPDRP'


def gpdrp_python(override: Optional[str] = None) -> Path:
    """Locate the interpreter for the GPDRP conda environment.

    Resolution order: explicit argument, ``GPDRP_PYTHON``, then
    ``<conda root>/envs/GPDRP/bin/python`` across the usual conda roots, then
    ``conda info --base``. Falls back to the current interpreter, which will
    fail loudly on the missing torch-geometric import rather than silently
    mispredicting.
    """
    if override:
        return Path(override).expanduser().resolve()
    from_env = os.environ.get('GPDRP_PYTHON')
    if from_env:
        return Path(from_env).expanduser().resolve()

    for root in _CONDA_ROOTS:
        candidate = root / 'envs' / GPDRP_ENV_NAME / 'bin' / 'python'
        if candidate.is_file():
            return candidate.resolve()

    # Last resort: ask conda itself where it lives.
    conda = shutil.which('conda')
    if conda:
        try:
            import subprocess
            base = subprocess.run(
                [conda, 'info', '--base'],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip()
            if base:
                candidate = Path(base) / 'envs' / GPDRP_ENV_NAME / 'bin' / 'python'
                if candidate.is_file():
                    return candidate.resolve()
        except Exception:
            pass

    return Path(sys.executable)


# ── sascorer (RDKit contrib, not a package) ──────────────────────────────────

def sascorer_dir() -> Optional[Path]:
    """Directory holding RDKit's ``sascorer.py``, or ``None`` if unavailable.

    Asks the *running* RDKit where its contrib tree is, so this follows
    whichever environment is active instead of naming one.
    """
    try:
        from rdkit.Chem import RDConfig
    except Exception:
        return None
    candidate = Path(RDConfig.RDContribDir) / 'SA_Score'
    return candidate if (candidate / 'sascorer.py').is_file() else None


def load_sascorer():
    """Import and return the ``sascorer`` module.

    Raises:
        ImportError: with a message naming the active environment, since the
            usual cause is an RDKit install without the contrib tree.
    """
    directory = sascorer_dir()
    if directory is None:
        raise ImportError(
            "Could not find RDKit's sascorer.py (contrib tree). Expected it "
            "under <rdkit>/share/RDKit/Contrib/SA_Score. The active "
            f"interpreter is {sys.executable}; install rdkit from conda-forge, "
            "which ships Contrib."
        )
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    import sascorer  # noqa: E402
    return sascorer


# ── seed molecules and cell-line lists ───────────────────────────────────────

def starting_set(name: str) -> Path:
    """Path to a bundled seed-molecule or cell-line list.

    Accepts a bare name with or without the ``.txt`` suffix.
    """
    filename = name if name.endswith('.txt') else f'{name}.txt'
    path = STARTING_SETS_DIR / filename
    if not path.is_file():
        available = sorted(p.name for p in STARTING_SETS_DIR.glob('*.txt'))
        raise FileNotFoundError(
            f"No starting set named {filename!r}. Available: {available}"
        )
    return path


def available_starting_sets() -> List[str]:
    """Names of the bundled seed-molecule and cell-line lists."""
    return sorted(p.name for p in STARTING_SETS_DIR.glob('*.txt'))


# ── calibration corpus (screen validation only) ──────────────────────────────

_GDSC2_SMILES_CANDIDATES: Tuple[Path, ...] = (
    Path.home() / 'Documents' / 'GitHub' / 'GPDRP_GDSC2' / 'data' / 'drugsmile_GDSC.csv',
)


def gdsc2_smiles_path() -> Optional[Path]:
    """The 215 GDSC2 training drugs, or ``None`` if not on this machine.

    Used only to re-validate the structural and motif screens. This is
    deliberately *not* ``GPDRP_DIR/data/drugsmile_GDSC.csv``: that file holds
    173 drugs, while both screens were calibrated against the 215-drug GDSC2
    set, and validating against the wrong corpus would silently change every
    reported rule count.
    """
    from_env = os.environ.get('GDSC2_SMILES')
    if from_env:
        path = Path(from_env).expanduser()
        return path if path.is_file() else None
    for candidate in _GDSC2_SMILES_CANDIDATES:
        if candidate.is_file():
            return candidate.resolve()
    return None


# ── worker pool sizing ───────────────────────────────────────────────────────

#: Upper bound on pool size regardless of core count. Each worker holds its own
#: copy of the model and the cell-expression matrix, so memory, not CPU, is the
#: binding constraint past this point.
MAX_POOL_SIZE = 6


def pool_size(override: Optional[int] = None) -> int:
    """How many persistent inference workers to run.

    Resolution order: explicit argument, ``GPDRP_POOL_SIZE``, then
    ``min(MAX_POOL_SIZE, cores - 1)``. Set the variable when running several
    seeds at once: each process would otherwise claim a full pool and
    oversubscribe the machine.
    """
    if override and override > 0:
        return override
    from_env = os.environ.get('GPDRP_POOL_SIZE')
    if from_env and from_env.isdigit() and int(from_env) > 0:
        return int(from_env)
    return max(1, min(MAX_POOL_SIZE, (os.cpu_count() or 4) - 1))


# ── diagnostics ──────────────────────────────────────────────────────────────

def check(gpdrp_dir_override: Optional[str] = None,
          gpdrp_python_override: Optional[str] = None) -> List[str]:
    """Validate the local setup. Returns a list of problems; empty means ready.

    Checks only what running a search actually requires. The GDSC2 calibration
    corpus is reported by :func:`doctor` but is not an error when missing.
    """
    problems: List[str] = []

    directory = gpdrp_dir(gpdrp_dir_override)
    if not directory.is_dir():
        problems.append(
            f"GPDRP checkout not found at {directory}. Set GPDRP_DIR to your "
            f"GPDRP clone."
        )
    else:
        for required in (MODEL_FILENAME, 'preprocess.py',
                         os.path.join('model', 'gin.py'), 'data'):
            if not (directory / required).exists():
                problems.append(f"{directory} is missing {required}.")

    interpreter = gpdrp_python(gpdrp_python_override)
    if not interpreter.is_file():
        problems.append(
            f"GPDRP interpreter not found at {interpreter}. Set GPDRP_PYTHON "
            f"to the python binary of a conda env with torch and "
            f"torch-geometric installed."
        )

    for script in (INFERENCE_SCRIPT, SERVER_SCRIPT):
        if not script.is_file():
            problems.append(f"Missing packaged script {script}.")

    if sascorer_dir() is None:
        problems.append(
            "RDKit's sascorer.py (contrib tree) not found in the active "
            "environment; the SA-score gate cannot run."
        )

    return problems


def doctor() -> int:
    """Print the resolved configuration and any problems. Returns an exit code."""
    directory = gpdrp_dir()
    interpreter = gpdrp_python()
    corpus = gdsc2_smiles_path()
    sa_dir = sascorer_dir()

    def mark(ok: bool) -> str:
        return 'ok     ' if ok else 'MISSING'

    print('GPDRP fitness function - local configuration')
    print('=' * 72)
    rows = [
        ('GPDRP checkout', directory, directory.is_dir(), 'GPDRP_DIR'),
        ('  trained weights', model_path(), model_path().is_file(), ''),
        ('GPDRP interpreter', interpreter, interpreter.is_file(), 'GPDRP_PYTHON'),
        ('sascorer (RDKit contrib)', sa_dir or '-', sa_dir is not None, ''),
        ('inference script', INFERENCE_SCRIPT, INFERENCE_SCRIPT.is_file(), ''),
        ('server script', SERVER_SCRIPT, SERVER_SCRIPT.is_file(), ''),
        ('GDSC2 corpus (optional)', corpus or '-', corpus is not None, 'GDSC2_SMILES'),
    ]
    for label, value, ok, env_var in rows:
        suffix = f'   [${env_var}]' if env_var else ''
        print(f'  {mark(ok)}  {label:<26} {value}{suffix}')

    print(f'\n  worker pool size            {pool_size()}   [$GPDRP_POOL_SIZE]')
    print(f'  starting sets               {", ".join(available_starting_sets())}')

    problems = check()
    if problems:
        print(f'\n{len(problems)} problem(s):')
        for problem in problems:
            print(f'  - {problem}')
        return 1
    print('\nReady to run inference.')
    return 0


if __name__ == '__main__':
    sys.exit(doctor())
