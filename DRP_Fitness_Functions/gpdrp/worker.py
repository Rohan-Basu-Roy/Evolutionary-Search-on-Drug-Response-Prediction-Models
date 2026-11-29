"""
Persistent inference workers and the pool that dispatches to them.

This is the transport layer across the environment boundary. GPDRP runs under
its own conda environment (torch 1.11 / torch-geometric 2.0, incompatible with
the RDKit the search side needs), so inference happens in subprocesses. The job
here is to make those subprocesses cheap enough to use 100,000 times.

Two costs are being avoided:

* **Per-molecule startup.** Spawning a process, importing torch and RDKit,
  loading the weights and parsing the cell-expression matrix costs a few
  seconds. :class:`GPDRPWorker` pays it once at startup and then serves
  requests over stdin/stdout for its whole lifetime.
* **Serial evaluation.** A generation's offspring are independent, so
  :class:`GPDRPWorkerPool` splits them across several workers and evaluates
  them concurrently.

The protocol is described in ``server.py``. Each worker handles one request at
a time -- concurrency comes from having several workers, not from pipelining a
single pipe, which has no request multiplexing.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from . import config

#: Seconds to wait for a worker to load the model and report ready. Generous:
#: a cold filesystem cache makes the expression-matrix parse much slower than
#: the warm case, and a worker killed at startup is far more disruptive than a
#: slow one.
STARTUP_TIMEOUT = 180.0

#: Seconds to wait for one batch of predictions.
REQUEST_TIMEOUT = 600.0


class GPDRPWorkerError(RuntimeError):
    """A worker failed to start, died, or timed out.

    Carries the worker's stderr log path, which is where the real cause -- a
    missing torch-geometric, a bad checkout, an unreadable model file -- will
    be recorded.
    """


class GPDRPWorker:
    """One persistent inference subprocess.

    Loads the model and the cell-expression matrix once, then answers
    prediction requests until terminated.

    Args:
        gpdrp_dir: GPDRP checkout to load the model from.
        python_executable: Interpreter for the GPDRP environment. Defaults to
            :func:`config.gpdrp_python`.
        server_script: Worker script. Defaults to the packaged ``server.py``.
        startup_timeout: Seconds to wait for the ready handshake.
    """

    def __init__(
        self,
        gpdrp_dir: Optional[str] = None,
        python_executable: Optional[str] = None,
        server_script: Optional[str] = None,
        startup_timeout: float = STARTUP_TIMEOUT,
    ):
        self.gpdrp_dir = str(config.gpdrp_dir(gpdrp_dir))
        self.python_executable = str(config.gpdrp_python(python_executable))
        self.server_script = str(server_script or config.SERVER_SCRIPT)

        # Only one request in flight per worker: the protocol is a single
        # request/response pair per line with no way to match a response to a
        # request out of order.
        self._lock = threading.Lock()
        self._next_id = 0

        # The worker's stderr goes to a file rather than a pipe nobody reads.
        # A pipe would fill and deadlock the worker mid-run, and this is the
        # only place a startup failure's traceback can be recovered from.
        self._log_file = tempfile.NamedTemporaryFile(
            mode='w', prefix='gpdrp_worker_', suffix='.err.log', delete=False
        )
        self.log_path = self._log_file.name

        env = dict(os.environ)
        # How the far side of the boundary is configured: server.py imports
        # inference.py, which reads GPDRP_DIR at import time.
        env['GPDRP_DIR'] = self.gpdrp_dir
        # Alongside server.py's torch.set_num_threads(1), for BLAS and OpenMP
        # backends that read these at import time. Without them every pooled
        # worker spawns a thread per core and they fight each other.
        env.setdefault('OMP_NUM_THREADS', '1')
        env.setdefault('MKL_NUM_THREADS', '1')

        self.process = subprocess.Popen(
            [self.python_executable, self.server_script],
            cwd=self.gpdrp_dir,  # GPDRP's loader resolves data/ relative to cwd
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_file,
            text=True,
            bufsize=1,  # line buffered, matching the line-delimited protocol
        )
        self._await_ready(startup_timeout)

    def _await_ready(self, timeout: float) -> None:
        """Block until the worker reports it has loaded the model."""
        line = self._read_line_with_timeout(timeout)
        if not line:
            self.terminate()
            raise GPDRPWorkerError(
                f'GPDRP worker failed to start within {timeout}s. '
                f'Check its log: {self.log_path}'
            )
        try:
            message = json.loads(line)
        except Exception:
            self.terminate()
            raise GPDRPWorkerError(
                f'GPDRP worker sent unexpected startup output: {line!r}. '
                f'Check its log: {self.log_path}'
            ) from None
        if message.get('status') != 'ready':
            self.terminate()
            raise GPDRPWorkerError(
                f'GPDRP worker failed to initialize: {message}. '
                f'Check its log: {self.log_path}'
            )

    def _read_line_with_timeout(self, timeout: float) -> Optional[str]:
        """Read one line from the worker, giving up after ``timeout`` seconds.

        A blocking ``readline`` on a dead or wedged worker would hang the whole
        search, so the read happens on a throwaway thread we can abandon.
        """
        result: Dict[str, str] = {}

        def read():
            result['line'] = self.process.stdout.readline()

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            return None
        return result.get('line')

    def request(
        self,
        smiles_list: List[str],
        mode: str,
        cell_line: Optional[str],
        cell_lines_file: Optional[str],
        timeout: float = REQUEST_TIMEOUT,
    ) -> List[dict]:
        """Score a batch of molecules, returning results in input order.

        Each result is ``{'smiles': str, 'lnic50': float}`` or
        ``{'smiles': str, 'error': str}``.

        Raises:
            GPDRPWorkerError: if the worker has exited, dies mid-request, or
                does not answer within ``timeout``. These are pool-level
                failures, not per-molecule ones, so they propagate.
        """
        with self._lock:
            if self.process.poll() is not None:
                raise GPDRPWorkerError(
                    f'GPDRP worker exited unexpectedly (exit code '
                    f'{self.process.returncode}). Check its log: {self.log_path}'
                )

            self._next_id += 1
            request = {
                'id': self._next_id,
                'smiles': smiles_list,
                'mode': mode,
                'cell_line': cell_line,
                'cell_lines_file': cell_lines_file,
            }
            self.process.stdin.write(json.dumps(request) + '\n')
            self.process.stdin.flush()

            line = self._read_line_with_timeout(timeout)
            if line is None:
                raise GPDRPWorkerError(
                    f'GPDRP worker timed out after {timeout}s on a batch of '
                    f'{len(smiles_list)} molecules. Check its log: {self.log_path}'
                )
            if not line:
                raise GPDRPWorkerError(
                    f'GPDRP worker died mid-request. Check its log: {self.log_path}'
                )
            return json.loads(line)['results']

    def terminate(self) -> None:
        """Shut the worker down. Safe to call repeatedly."""
        try:
            self.process.stdin.close()
        except Exception:
            pass
        try:
            self.process.terminate()
            self.process.wait(timeout=5)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass
        try:
            self._log_file.close()
        except Exception:
            pass


class GPDRPWorkerPool:
    """Several :class:`GPDRPWorker` processes, fed concurrently.

    Workers start lazily on the first batch, so constructing a pool is free and
    a run that never evaluates anything never spawns a subprocess.

    Args:
        gpdrp_dir: GPDRP checkout.
        pool_size: Worker count. Defaults to :func:`config.pool_size`.
        python_executable: Interpreter for the GPDRP environment.
    """

    def __init__(
        self,
        gpdrp_dir: Optional[str] = None,
        pool_size: Optional[int] = None,
        python_executable: Optional[str] = None,
    ):
        self.gpdrp_dir = str(config.gpdrp_dir(gpdrp_dir))
        self.python_executable = python_executable
        self.pool_size = config.pool_size(pool_size)
        self._workers: List[GPDRPWorker] = []
        self._executor: Optional[ThreadPoolExecutor] = None
        self._start_lock = threading.Lock()

    def _ensure_started(self) -> None:
        if self._workers:
            return
        with self._start_lock:
            if self._workers:  # another thread won the race
                return
            workers = []
            try:
                for _ in range(self.pool_size):
                    workers.append(
                        GPDRPWorker(
                            self.gpdrp_dir,
                            python_executable=self.python_executable,
                        )
                    )
            except Exception:
                # Never leave half a pool running: a partially started pool
                # would hold model-sized memory for workers nothing can reach.
                for worker in workers:
                    worker.terminate()
                raise
            self._workers = workers
            self._executor = ThreadPoolExecutor(max_workers=self.pool_size)

    def calculate_batch(
        self,
        smiles_list: List[str],
        mode: str,
        cell_line: Optional[str],
        cell_lines_file: Optional[str],
    ) -> List[dict]:
        """Score a batch across the pool, returning results in input order."""
        if not smiles_list:
            return []

        self._ensure_started()

        # One contiguous chunk per worker. Contiguous rather than round-robin
        # so reassembling the results is a concatenation in order.
        n_workers = len(self._workers)
        chunk_size = -(-len(smiles_list) // n_workers)  # ceiling division
        chunks = [
            smiles_list[i:i + chunk_size]
            for i in range(0, len(smiles_list), chunk_size)
        ]

        futures = [
            self._executor.submit(
                worker.request, chunk, mode, cell_line, cell_lines_file
            )
            for worker, chunk in zip(self._workers, chunks)
        ]

        results: List[dict] = []
        for future in futures:
            results.extend(future.result())
        return results

    def close(self) -> None:
        """Terminate every worker. Safe to call repeatedly."""
        for worker in self._workers:
            worker.terminate()
        self._workers = []
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
