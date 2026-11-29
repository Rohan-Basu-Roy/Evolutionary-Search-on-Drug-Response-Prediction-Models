#!/usr/bin/env python3
"""
Persistent GPDRP inference worker.

THIS FILE RUNS IN THE GPDRP CONDA ENVIRONMENT, NOT THE SEARCH ENVIRONMENT.
Like ``inference.py``, it is a plain script: no relative imports, nothing from
the rest of this package. ``import inference`` resolves because Python puts a
script's own directory first on ``sys.path``.

Why this exists
---------------
Calling ``inference.py`` per molecule pays process spawn, torch and RDKit
imports, the model load, and the cell-expression matrix parse -- several
seconds -- for every candidate. A search evaluating 100,000 molecules cannot
afford that. This loads the model and features once and then serves requests
for as long as its parent keeps it alive, over stdin/stdout so there is no IPC
dependency to install.

Protocol
--------
Newline-delimited JSON, one request and one response per line.

startup (written once, after the model is loaded)::

    {"status": "ready"}

request::

    {"id": <int>, "smiles": [<str>, ...], "mode": "single"|"average",
     "cell_line": <str|null>, "cell_lines_file": <str|null>}

response::

    {"id": <int>, "results": [{"smiles": <str>, "lnic50": <float>}
                              | {"smiles": <str>, "error": <str>}, ...]}

"per_cell" additionally returns the whole distribution behind that mean::

    {"smiles": <str>, "lnic50": <float>, "per_cell": {<cell line>: <float>}}

shutdown::

    {"cmd": "shutdown"}

A malformed or failing request never kills the worker: errors are reported per
molecule so the caller's batch keeps moving. Anything written to stdout other
than a response would desynchronise the protocol, so diagnostics go to stderr.
"""

import json
import sys
import traceback

# Reads GPDRP_DIR from the environment at import time; the launcher sets it
# before spawning this process.
import inference  # noqa: E402

import torch  # noqa: E402

# Parallelism comes from running several single-threaded worker *processes*,
# not from threads inside one. Without this each worker's intra-op pool would
# try to use every core, and N workers would oversubscribe the machine N-fold.
torch.set_num_threads(1)


def _log(message):
    print(message, file=sys.stderr, flush=True)


class _Predictor:
    """Holds the loaded model and cached expression vectors for this worker."""

    def __init__(self):
        self.device = torch.device('cpu')
        self.model = inference.load_model(self.device)
        self._all_cells = None   # whole panel, loaded on first average request
        self._single_cells = {}  # cell line (or subset key) -> features

    def _get_all_cells(self, cell_lines_file):
        """The panel to average over, cached per cell-lines file."""
        if self._all_cells is None:
            self._all_cells = inference.load_all_cell_features()

        if not cell_lines_file:
            return self._all_cells

        key = ('subset', cell_lines_file)
        if key not in self._single_cells:
            with open(cell_lines_file) as handle:
                wanted = {line.strip() for line in handle if line.strip()}
            self._single_cells[key] = {
                k: v for k, v in self._all_cells.items() if k in wanted
            }
        return self._single_cells[key]

    def _get_single_cell(self, cell_line):
        if cell_line not in self._single_cells:
            self._single_cells[cell_line] = inference.load_cell_feature(cell_line)
        return self._single_cells[cell_line]

    def predict(self, smiles, mode, cell_line, cell_lines_file):
        """Score one molecule. Returns ``{'lnic50': float}`` or ``{'error': str}``."""
        try:
            if mode in ('average', 'per_cell'):
                cells = self._get_all_cells(cell_lines_file)
                if not cells:
                    return {'error': f'no cell lines available for {mode} mode'}
                per_cell = inference.predict_per_cell_line(
                    self.model, self.device, smiles, cells
                )
                if not per_cell:
                    return {'error': 'all per-cell-line predictions failed'}
                average = float(sum(per_cell.values()) / len(per_cell))
                # 'per_cell' adds the whole distribution; the mean is reported
                # either way so a caller never has to recompute it.
                if mode == 'per_cell':
                    return {'lnic50': average, 'per_cell': per_cell}
                return {'lnic50': average}

            cell_feature = self._get_single_cell(cell_line)
            return {
                'lnic50': float(
                    inference.predict_one(self.model, self.device, smiles, cell_feature)
                )
            }
        except Exception as exc:
            return {'error': str(exc)}


def main():
    predictor = _Predictor()
    # The parent blocks on this line to know the model finished loading.
    print(json.dumps({'status': 'ready'}), flush=True)
    _log('GPDRP worker ready.')

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except Exception as exc:
            print(json.dumps({'id': None, 'error': f'bad request JSON: {exc}'}),
                  flush=True)
            continue

        if request.get('cmd') == 'shutdown':
            break

        results = []
        for smiles in request.get('smiles', []):
            try:
                result = predictor.predict(
                    smiles,
                    request.get('mode', 'single'),
                    request.get('cell_line'),
                    request.get('cell_lines_file'),
                )
            except Exception as exc:
                # Belt and braces: _Predictor.predict already catches, but a
                # failure here must still not take the worker down.
                result = {'error': f'{exc}\n{traceback.format_exc()}'}
            result['smiles'] = smiles
            results.append(result)

        print(json.dumps({'id': request.get('id'), 'results': results}), flush=True)

    _log('GPDRP worker shutting down.')


if __name__ == '__main__':
    main()
