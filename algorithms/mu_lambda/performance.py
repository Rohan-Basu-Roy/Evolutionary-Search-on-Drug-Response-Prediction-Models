#!/usr/bin/env python3
"""
Convergence figures for a finished run.

Static PNG + PDF rather than an interactive chart: these are research figures
that go into papers and notebooks, so they are sized and styled for print.

Two figures:

``convergence``
    Best-so-far and population mean against generation, for one run. The mean
    carries a +/- 1 SD band; the best-so-far line is monotone by construction,
    because (mu + lambda) selection is elitist.

``seed_comparison``
    Every seed's best-so-far on one axis, with the median emphasized. Replicate
    seeds are not distinct identities, so they share one recessive color rather
    than each taking a palette slot -- 20 cycled hues would be unreadable and
    would imply a distinction that is not there.

Usage::

    python -m algorithms.mu_lambda.performance RESULTS_DIR
    python -m algorithms.mu_lambda.performance --seeds run_seed_*/ -o figures/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use('Agg')  # no display on a compute node
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# Categorical slots 1 and 2 of the project palette, unchanged. Validated: both
# clear 3:1 contrast on the light surface, and the pair clears every separation
# floor with room to spare -- OKLab dE x100 of 24.7 protan, 31.7 deutan, 33.6
# unsimulated, against floors of 8 and 15.
SERIES_BEST = '#2a78d6'   # blue
SERIES_MEAN = '#eb6834'   # orange

# Ink and surface tokens. Text never wears a series color; the line beside the
# label carries identity.
SURFACE = '#fcfcfb'
INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#8a8880'
GRID = '#e5e4e0'

#: Replicate curves: one recessive color, no identity claim.
REPLICATE = '#b8b6ae'

FIGSIZE = (7.0, 4.2)
DPI = 200

#: Fitness magnitudes at or above this are penalties, not predictions, and are
#: excluded from every axis. Leaving them in would set the y-range to 1e9 and
#: flatten the actual curve to a horizontal line.
PENALTY_THRESHOLD = 1e8


def _style_axes(ax: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    """Recessive grid and axes; the data is the only prominent thing."""
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    # Generations are whole numbers; a short run would otherwise get ticks at
    # 0.5, 1.5, ... which name generations that do not exist.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=10)
    ax.set_title(title, color=INK_PRIMARY, fontsize=12, loc='left', pad=12)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in ('png', 'pdf'):
        path = out_dir / f'{stem}.{suffix}'
        fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor=SURFACE)
        written.append(path)
    plt.close(fig)
    return written


def _mask_penalties(values: Sequence[float]) -> np.ndarray:
    """Replace penalty fitnesses with NaN so they leave gaps, not spikes."""
    array = np.asarray(values, dtype=float)
    return np.where(np.abs(array) >= PENALTY_THRESHOLD, np.nan, array)


def _label_line_ends(
    ax: plt.Axes,
    x: np.ndarray,
    series: Sequence[Tuple[np.ndarray, str]],
) -> None:
    """Annotate each line at its right end, nudged apart so labels never collide.

    Converging series -- which is exactly what a working optimizer produces, as
    the population catches up with its best member -- would otherwise stack
    their end labels on top of each other. Room is also reserved to the right of
    the axes so the text is not clipped.
    """
    ends = []
    for values, text in series:
        finite = np.flatnonzero(np.isfinite(values))
        if finite.size:
            last = finite[-1]
            ends.append([float(x[last]), float(values[last]), text])
    if not ends:
        return

    # Reserve ~12% of the x-range to the right for the label text.
    x_lo, x_hi = ax.get_xlim()
    ax.set_xlim(x_lo, x_hi + 0.12 * (x_hi - x_lo))

    # Push labels apart vertically when they are closer than 6% of the y-range.
    y_lo, y_hi = ax.get_ylim()
    min_gap = 0.06 * (y_hi - y_lo)
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        if ends[i][1] - ends[i - 1][1] < min_gap:
            ends[i][1] = ends[i - 1][1] + min_gap

    for x_end, y_label, text in ends:
        ax.annotate(
            text,
            xy=(x_end, y_label),
            xytext=(8, 0), textcoords='offset points',
            color=INK_SECONDARY, fontsize=9, va='center',
            annotation_clip=False,
        )


def load_metrics(results_dir: Path) -> Dict:
    """Read one run's ``performance_metrics.json``."""
    path = Path(results_dir) / 'performance_metrics.json'
    if not path.is_file():
        raise FileNotFoundError(f'No performance_metrics.json in {results_dir}')
    with open(path) as handle:
        return json.load(handle)


def _running_best(values: np.ndarray, maximize: bool) -> np.ndarray:
    """Best-so-far, ignoring NaN gaps."""
    return np.fmax.accumulate(values) if maximize else np.fmin.accumulate(values)


def plot_convergence(
    results_dir: Path,
    out_dir: Optional[Path] = None,
    label: Optional[str] = None,
) -> List[Path]:
    """Best-so-far and mean against generation for one run."""
    metrics = load_metrics(results_dir)
    objective = metrics.get('objective', 'fitness')
    maximize = bool(metrics.get('maximize', False))

    generations = np.asarray(metrics['generations'], dtype=float)
    best = _running_best(_mask_penalties(metrics['best_fitness']), maximize)
    mean = _mask_penalties(metrics['mean_fitness'])
    std = _mask_penalties(metrics.get('std_fitness', []))

    fig, ax = plt.subplots(figsize=FIGSIZE)

    direction = 'maximizing' if maximize else 'minimizing'
    _style_axes(
        ax,
        'Generation',
        objective,
        label or f'{Path(results_dir).name} - {objective} ({direction})',
    )

    if std.size == mean.size and np.isfinite(std).any():
        ax.fill_between(generations, mean - std, mean + std,
                        color=SERIES_MEAN, alpha=0.14, linewidth=0, zorder=1,
                        label='population +/- 1 SD')

    ax.plot(generations, mean, color=SERIES_MEAN, linewidth=2.0, zorder=2,
            label='population mean')
    ax.plot(generations, best, color=SERIES_BEST, linewidth=2.0, zorder=3,
            label='best so far')

    # Direct labels at the line ends, so identity is never color-alone. A
    # legend is present regardless.
    _label_line_ends(ax, generations,
                     [(best, 'best'), (mean, 'mean')])

    legend = ax.legend(loc='best', frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)

    written = _save(fig, Path(out_dir or results_dir), 'convergence')
    print(f'wrote {", ".join(str(p) for p in written)}')
    return written


def plot_seed_comparison(
    results_dirs: Sequence[Path],
    out_dir: Path,
    label: Optional[str] = None,
) -> List[Path]:
    """Every seed's best-so-far on one axis, median emphasized."""
    curves: List[Tuple[str, np.ndarray, np.ndarray]] = []
    objective, maximize = 'fitness', False

    for directory in results_dirs:
        try:
            metrics = load_metrics(Path(directory))
        except FileNotFoundError:
            print(f'skipping {directory}: no metrics file', file=sys.stderr)
            continue
        objective = metrics.get('objective', objective)
        maximize = bool(metrics.get('maximize', maximize))
        generations = np.asarray(metrics['generations'], dtype=float)
        best = _running_best(_mask_penalties(metrics['best_fitness']), maximize)
        curves.append((Path(directory).name, generations, best))

    if not curves:
        raise ValueError('No runs with metrics found.')

    fig, ax = plt.subplots(figsize=FIGSIZE)
    direction = 'maximizing' if maximize else 'minimizing'
    _style_axes(ax, 'Generation', objective,
                label or f'{len(curves)} seeds - {objective} ({direction})')

    for index, (_name, generations, best) in enumerate(curves):
        ax.plot(generations, best, color=REPLICATE, linewidth=1.0, zorder=1,
                label='individual seeds' if index == 0 else None)

    # Median across seeds, on the shortest common prefix so every point is a
    # median over the full set rather than over whichever runs went longest.
    length = min(len(best) for _n, _g, best in curves)
    if length:
        stacked = np.vstack([best[:length] for _n, _g, best in curves])
        median = np.nanmedian(stacked, axis=0)
        ax.plot(curves[0][1][:length], median, color=SERIES_BEST, linewidth=2.0,
                zorder=3, label=f'median of {len(curves)} seeds')

    legend = ax.legend(loc='best', frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)

    written = _save(fig, Path(out_dir), 'seed_comparison')
    print(f'wrote {", ".join(str(p) for p in written)}')
    return written


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Convergence figures for a (mu + lambda) run.'
    )
    parser.add_argument('results_dir', nargs='?', default=None,
                        help='A single run directory to plot.')
    parser.add_argument('--seeds', nargs='+', default=None, metavar='DIR',
                        help='Several run directories to overlay as replicates.')
    parser.add_argument('-o', '--out-dir', default=None, metavar='DIR',
                        help='Where to write figures (default: the run directory).')
    args = parser.parse_args(argv)

    if not args.results_dir and not args.seeds:
        parser.error('give a results directory, or --seeds with several.')

    if args.results_dir:
        plot_convergence(Path(args.results_dir),
                         Path(args.out_dir) if args.out_dir else None)
    if args.seeds:
        plot_seed_comparison(
            [Path(d) for d in args.seeds],
            Path(args.out_dir or '.'),
        )
    return 0


if __name__ == '__main__':
    sys.exit(main())
