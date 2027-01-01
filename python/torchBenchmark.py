"""Reproducible timing and allocation measurements of sessions.

The cases match the MATLAB function ``torchBenchmark``. Timings are
informational: they depend on the machine and never fail a check.
"""

import argparse
import copy
import json
from pathlib import Path
import platform
import statistics
import time
import tracemalloc

import numpy as np

from cfdSolver import Simulation

# dimension, geometry, cells per axis (full, quick), reactive, adaptive
CASES = (
    (1, "cartesian", 2000, 512, False, False),
    (2, "cartesian", 200, 96, False, False),
    (3, "cartesian", 48, 24, False, False),
    (3, "spherical", 48, 24, False, False),
    (3, "annular", 32, 16, True, False),
    (2, "cartesian", 48, 16, False, True),
    (3, "cartesian", 16, 8, False, True),
)


def make_session(dimension, geometry, n, reactive, adaptive):
    """Smooth pressure pulse along x with a uniform drift."""
    x = (np.arange(n) + 0.5) / n
    p = np.ones((dimension + 2, *([n] * dimension)))
    p[1:-1] = 0.1
    p[-1] = (1e6 if reactive else 1.0) * (
        1 + 0.3 * np.exp(-(((x - 0.5) / 0.1) ** 2))
    )
    origins, lengths = [0.0] * dimension, [1.0] * dimension
    if geometry != "cartesian":
        origins, lengths = [0.5, 0.3, 0.0], [0.5, 1.0, 1.0]
    session = Simulation(
        p,
        lengths,
        origins=origins,
        geometry=geometry,
        reactive=reactive,
        t_end=10.0,
    )
    if adaptive:
        session = session.to_adaptive(
            max_level=1, refine_threshold=0.02, coarsen_threshold=0.005
        )
    return session


def measure(case, workers=1, steps=5, repeats=3, warmup=2):
    """Median step time, and allocations traced in a separate run.

    Peak traced bytes cover steps after warmup, excluding the initial
    state and mesh. They are not process RSS.
    """
    for value in (steps, repeats, warmup):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("Steps, repeats and warmup must be positive")
    template = make_session(*case)
    template.set_workers(workers)
    template.run(step_limit=warmup)
    samples = []
    for _ in range(repeats):
        session = copy.deepcopy(template)
        start = time.perf_counter()
        session.run(step_limit=steps)
        samples.append((time.perf_counter() - start) / steps)
        session.close()
    session = copy.deepcopy(template)
    tracemalloc.start()
    try:
        session.run(step_limit=steps)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    session.close()
    template.close()
    seconds = statistics.median(samples)
    cells = session.state[0].size
    scale = np.maximum(np.abs(session.initial_integral), 1.0)
    return dict(
        dimension=case[0],
        geometry=case[1],
        cells=cells,
        reactive=case[3],
        adaptive=case[4],
        workers=workers,
        measured_steps=steps,
        seconds_per_step=seconds,
        seconds_per_step_samples=samples,
        cell_updates_per_second=cells / seconds,
        peak_traced_bytes=peak,
        relative_balance_linf=float(
            np.max(np.abs(session.balance_residual) / scale)
        ),
    )


def benchmark(quick=False, workers=(1,), steps=5, repeats=3):
    rows = [
        measure((d, g, small if quick else n, r, a), w, steps, repeats)
        for d, g, n, small, r, a in CASES
        for w in workers
    ]
    return dict(
        schema_version=2,
        suite="TORCH session benchmark",
        implementation="python",
        runtime=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        results=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--out", type=Path, default=Path("out/benchmark-python.json")
    )
    args = parser.parse_args()
    report = benchmark(args.quick, args.workers, args.steps, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in report["results"]:
        print(
            f"{row['dimension']}D {row['geometry']:<11} "
            f"reactive={row['reactive']:d} adaptive={row['adaptive']:d} "
            f"workers={row['workers']} cells={row['cells']:>7}: "
            f"{row['seconds_per_step'] * 1000:8.2f} ms/step, "
            f"{row['peak_traced_bytes'] / 2**20:6.1f} MiB peak"
        )
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
