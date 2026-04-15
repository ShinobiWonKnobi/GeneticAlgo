"""Parallel fitness evaluation (process pool) for faster generations."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from biped import run_episode
from config import MAX_EVAL_WORKERS, SIM_STEPS


def _eval_serial(pop: np.ndarray, seeds: list[int]) -> np.ndarray:
    return np.array(
        [run_episode(pop[i], SIM_STEPS, seed=seeds[i]) for i in range(len(pop))],
        dtype=np.float64,
    )


def evaluate_population(
    pop: np.ndarray,
    seed_base: int,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Returns (all_fitnesses, best_fitness, best_genome_copy)."""
    n = len(pop)
    seeds = [seed_base + i * 9973 for i in range(n)]

    if executor is None or n < 4:
        fits = _eval_serial(pop, seeds)
    else:
        try:
            futures = [executor.submit(run_episode, pop[i], SIM_STEPS, seeds[i]) for i in range(n)]
            fits = np.array([f.result() for f in futures], dtype=np.float64)
        except (BrokenProcessPool, OSError, RuntimeError):
            # If multiprocessing breaks (common on Windows in some environments),
            # fall back to deterministic serial evaluation instead of crashing.
            fits = _eval_serial(pop, seeds)

    best_i = int(np.argmax(fits))
    return fits, float(fits[best_i]), pop[best_i].copy()


def make_pool() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=max(1, MAX_EVAL_WORKERS))
