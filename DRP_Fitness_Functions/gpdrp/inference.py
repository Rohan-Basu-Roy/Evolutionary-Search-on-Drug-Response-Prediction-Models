#!/usr/bin/env python3
"""
GPDRP model inference: SMILES -> predicted ln(IC50).

THIS FILE RUNS IN THE GPDRP CONDA ENVIRONMENT, NOT THE SEARCH ENVIRONMENT.

GPDRP needs torch 1.11 and torch-geometric 2.0, which will not coexist with the
newer RDKit the search side uses, so it runs as a subprocess under its own
interpreter (see ``config.gpdrp_python``). That makes this file a plain script
rather than a package module:

* no relative imports, and nothing imported from the rest of this package
* configuration arrives through the ``GPDRP_DIR`` environment variable or
  ``--gpdrp-dir``, never through ``config.py``
* the only imports are torch, torch-geometric, numpy, RDKit, networkx, and the
  GPDRP checkout's own modules

Keep it that way. A relative import here breaks the worker with an exception
that surfaces only as a startup timeout.

Can be used standalone::

    python inference.py --smiles 'CC(=O)Nc1ccccc1' --cell-line 22RV1
    python inference.py --smiles 'CC(=O)Nc1ccccc1' --mode average

but an evolutionary search should drive ``server.py`` instead, which loads the
model once instead of once per molecule.
"""

import argparse
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import torch
from torch_geometric.data import Data

# RDKit logs a line to stderr for every failed parse. A worker evaluating an
# invalid molecule in average mode used to attempt one parse per cell line
# (~550), which was enough to fill the parent's stderr pipe buffer and deadlock
# the worker. Invalid molecules are reported through our own error dicts.
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

DEFAULT_CELL_LINE = '22RV1'
MODEL_FILENAME = 'model.pth'

#: Length of GPDRP's per-cell-line gene-expression vector.
CELL_FEATURE_DIM = 1329


def _resolve_gpdrp_dir(override=None):
    """GPDRP checkout from an explicit path, then ``GPDRP_DIR``, then a default."""
    if override:
        return os.path.abspath(os.path.expanduser(override))
    from_env = os.environ.get('GPDRP_DIR')
    if from_env:
        return os.path.abspath(os.path.expanduser(from_env))
    return os.path.join(os.path.expanduser('~'), 'Documents', 'GitHub', 'GPDRP')


GPDRP_DIR = _resolve_gpdrp_dir()
MODEL_PATH = os.path.join(GPDRP_DIR, MODEL_FILENAME)

# The GPDRP checkout is imported from, not installed, so it has to be on the
# path before `import preprocess` or `from model.gin import ...` can work.
if GPDRP_DIR not in sys.path:
    sys.path.insert(0, GPDRP_DIR)


def set_gpdrp_dir(directory):
    """Repoint this module at a different GPDRP checkout.

    Must be called before :func:`load_model`, since the model definition is
    imported from the checkout.
    """
    global GPDRP_DIR, MODEL_PATH
    GPDRP_DIR = os.path.abspath(os.path.expanduser(directory))
    MODEL_PATH = os.path.join(GPDRP_DIR, MODEL_FILENAME)
    if GPDRP_DIR not in sys.path:
        sys.path.insert(0, GPDRP_DIR)


# ── atom featurization ───────────────────────────────────────────────────────
# These must reproduce GPDRP's training-time featurization exactly. The element
# list, the bucket ranges, and the feature order are all load-bearing: change
# any of them and the tensors still have the right shape while the weights are
# being fed something they were never trained on.

#: Element vocabulary, in training order. 'Unknown' is the catch-all bucket.
ATOM_SYMBOLS = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe',
    'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co',
    'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn',
    'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown',
]

_DEGREE_BUCKETS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
_NUM_H_BUCKETS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
_VALENCE_BUCKETS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def one_of_k_encoding(x, allowable_set):
    """Strict one-hot: raises if ``x`` is outside the vocabulary."""
    if x not in allowable_set:
        raise Exception(f'input {x} not in allowable set {allowable_set}')
    return list(map(lambda s: x == s, allowable_set))


def one_of_k_encoding_unk(x, allowable_set):
    """One-hot that folds anything unrecognised into the last bucket."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def atom_features(atom):
    """78-dimensional atom feature vector, in GPDRP's training-time order."""
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), ATOM_SYMBOLS)
        + one_of_k_encoding(atom.GetDegree(), _DEGREE_BUCKETS)
        + one_of_k_encoding_unk(atom.GetTotalNumHs(), _NUM_H_BUCKETS)
        + one_of_k_encoding_unk(atom.GetImplicitValence(), _VALENCE_BUCKETS)
        + [atom.GetIsAromatic()]
    )


def smile_to_graph(smile):
    """SMILES -> (atom count, per-atom features, directed edge list).

    Raises:
        ValueError: if RDKit cannot parse the SMILES.
    """
    from rdkit import Chem
    import networkx as nx

    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        raise ValueError(f'RDKit could not parse SMILES: {smile}')

    c_size = mol.GetNumAtoms()

    # Row-normalised, as at training time.
    features = []
    for atom in mol.GetAtoms():
        feature = atom_features(atom)
        features.append(feature / sum(feature))

    edges = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()]
    # Message passing needs both directions; RDKit gives each bond once.
    graph = nx.Graph(edges).to_directed()
    edge_index = [[e1, e2] for e1, e2 in graph.edges]

    return c_size, features, edge_index


# ── cell-line expression features ────────────────────────────────────────────

def _load_cell_oge_matrix():
    """Load ``(cell_dict, cell_feature)`` from GPDRP's own preprocess module.

    Prefers the disk-cached loader when the checkout has it -- parsing the
    expression CSV takes seconds, and a worker pays this at startup. The
    chdir is required: GPDRP's loader resolves ``data/`` relative to the
    working directory.
    """
    original_dir = os.getcwd()
    os.chdir(GPDRP_DIR)
    try:
        import preprocess
        loader = getattr(preprocess, 'save_cell_oge_matrix_cached',
                         preprocess.save_cell_oge_matrix)
        with redirect_stdout(io.StringIO()):  # the loader prints its row count
            return loader()
    finally:
        os.chdir(original_dir)


def load_cell_feature(cell_line):
    """Expression vector for one cell line.

    Raises:
        ValueError: if the cell line is not in GPDRP's panel.
    """
    cell_dict, cell_feature = _load_cell_oge_matrix()
    if cell_line not in cell_dict:
        raise ValueError(f"Cell line '{cell_line}' not found")
    return cell_feature[cell_dict[cell_line]].astype(np.float32)


def load_all_cell_features():
    """Every cell line's expression vector, as ``{name: np.ndarray}``."""
    cell_dict, cell_feature = _load_cell_oge_matrix()
    return {
        name: cell_feature[idx].astype(np.float32)
        for name, idx in cell_dict.items()
    }


def load_cell_features_from_file(path):
    """Expression vectors restricted to the cell lines named in ``path``.

    Returns ``(features, missing)`` so a caller can report names that are not
    in the panel instead of silently averaging over a smaller set.
    """
    all_cells = load_all_cell_features()
    with open(path) as handle:
        wanted = {line.strip() for line in handle if line.strip()}
    subset = {k: v for k, v in all_cells.items() if k in wanted}
    return subset, sorted(wanted - set(subset))


# ── SMILES -> PyG Data ───────────────────────────────────────────────────────

def parse_molecule_graph(smiles):
    """Build the cell-line-independent graph tensors for one molecule.

    Split out from :func:`data_from_graph` because in average mode the same
    molecule is scored against ~550 cell lines while only the expression vector
    changes. Parsing and featurizing once per molecule rather than once per
    (molecule, cell line) pair is the difference between one RDKit parse and
    550 of them.
    """
    c_size, features, edge_index = smile_to_graph(smiles)

    x = torch.FloatTensor(np.array(features))
    if len(edge_index) > 0:
        edge_index_tensor = torch.LongTensor(edge_index).T
    else:
        # A molecule with no bonds still needs a well-shaped empty edge index.
        edge_index_tensor = torch.LongTensor([[], []])

    batch = torch.zeros(x.size(0), dtype=torch.long)
    return x, edge_index_tensor, batch, torch.LongTensor([c_size])


def data_from_graph(graph, cell_feature):
    """Combine a parsed molecular graph with one cell line's expression vector."""
    x, edge_index_tensor, batch, c_size_tensor = graph
    data = Data(x=x, edge_index=edge_index_tensor)
    data.batch = batch
    data.target_ge = torch.FloatTensor(cell_feature).unsqueeze(0)
    data.c_size = c_size_tensor
    return data


def smiles_to_data(smiles, cell_feature):
    """One-shot :func:`parse_molecule_graph` + :func:`data_from_graph`.

    Prefer the two separately when scoring one molecule against many cell
    lines.
    """
    return data_from_graph(parse_molecule_graph(smiles), cell_feature)


# ── model and prediction ─────────────────────────────────────────────────────

def inverse_transform(y):
    """Undo GPDRP's training-time squashing to recover ln(IC50).

    Training labels were mapped through a logistic into (0, 1); this is its
    inverse. The clip keeps a saturated prediction from becoming infinite.
    """
    y = np.clip(y, 1e-6, 1 - 1e-6)
    return -10 * np.log(1 / y - 1)


def load_model(device=None):
    """Load the trained GINConvNet once.

    ``server.py`` calls this at startup so a persistent worker pays the cost
    once rather than per molecule.
    """
    # Imported here, not at module top, so GPDRP_DIR is on sys.path first.
    from model.gin import GINConvNet

    if device is None:
        device = torch.device('cpu')
    model = GINConvNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model


def predict_one(model, device, smiles, cell_feature):
    """Predicted ln(IC50) for one molecule against one cell line."""
    data = smiles_to_data(smiles, cell_feature).to(device)
    with torch.no_grad():
        pred, _ = model(data)
    return inverse_transform(pred.item())


def predict_with_graph(model, device, graph, cell_feature):
    """Like :func:`predict_one`, reusing an already-parsed graph."""
    data = data_from_graph(graph, cell_feature).to(device)
    with torch.no_grad():
        pred, _ = model(data)
    return inverse_transform(pred.item())


def predict_per_cell_line(model, device, smiles, cell_features):
    """Predicted ln(IC50) for one molecule against every supplied cell line.

    Parses the molecule once and reuses its graph, so the cost is one RDKit
    parse rather than one per cell line. Per-cell-line failures are skipped
    rather than fatal: one bad expression vector should not lose the molecule.

    Returns:
        ``{cell_line: ln_ic50}``, possibly missing entries for lines that
        failed, and empty if every one did.

    Raises:
        ValueError: if the SMILES itself is invalid -- checked once, up front.
    """
    graph = parse_molecule_graph(smiles)
    predictions = {}
    for name, cell_feature in cell_features.items():
        try:
            predictions[name] = predict_with_graph(model, device, graph, cell_feature)
        except Exception:
            pass
    return predictions


def predict_average(model, device, smiles, cell_features):
    """Mean predicted ln(IC50) across a panel of cell lines.

    Returns:
        ``(mean, n_scored)``, or ``(None, 0)`` if every cell line failed.

    Raises:
        ValueError: if the SMILES itself is invalid.
    """
    # Defined in terms of the per-cell-line pass so the mean reported here can
    # never drift from the distribution reported by a profile.
    predictions = predict_per_cell_line(model, device, smiles, cell_features)
    values = list(predictions.values())
    return (float(np.mean(values)) if values else None), len(values)


# ── standalone CLI ───────────────────────────────────────────────────────────

def main():
    arg_parser = argparse.ArgumentParser(
        description='Predict ln(IC50) for a molecule with GPDRP.'
    )
    arg_parser.add_argument('--smiles', required=True)
    arg_parser.add_argument('--cell-line', default=DEFAULT_CELL_LINE)
    arg_parser.add_argument(
        '--mode', default='single', choices=['single', 'average'],
        help='single: one cell line. average: mean over the whole panel.'
    )
    arg_parser.add_argument(
        '--gpdrp-dir', default=None,
        help='GPDRP checkout (default: $GPDRP_DIR)'
    )
    arg_parser.add_argument(
        '--cell-lines-file', default=None,
        help='In average mode, restrict the panel to the names in this file.'
    )
    args = arg_parser.parse_args()

    if args.gpdrp_dir:
        set_gpdrp_dir(args.gpdrp_dir)

    device = torch.device('cpu')
    model = load_model(device)

    if args.mode == 'average':
        if args.cell_lines_file:
            cells, missing = load_cell_features_from_file(args.cell_lines_file)
            if missing:
                print(f'WARNING: {len(missing)} requested cell lines not found: '
                      f'{missing}', file=sys.stderr)
        else:
            cells, missing = load_all_cell_features(), []
        if not cells:
            print('ERROR: no requested cell lines matched', file=sys.stderr)
            sys.exit(1)

        average, n_scored = predict_average(model, device, args.smiles, cells)
        print(f'Averaged over {n_scored} cell lines', file=sys.stderr)
        print(f'Predicted value (IC50): {average if average is not None else 0.0:.4f}')
        return

    cell_feature = load_cell_feature(args.cell_line)
    data = smiles_to_data(args.smiles, cell_feature).to(device)
    with torch.no_grad():
        pred, _ = model(data)
    print(f'Predicted value (raw): {pred.item():.10f}')
    print(f'Predicted value (IC50): {inverse_transform(pred.item()):.4f}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
