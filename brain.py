"""Tiny tanh MLP: genome is a flat float64 vector."""

from __future__ import annotations

import numpy as np

# Architecture: state -> hidden -> motor targets
INPUT_DIM = 12
HIDDEN_DIM = 16
OUTPUT_DIM = 4

GENOME_SIZE = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM


def unpack(genome: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g = np.asarray(genome, dtype=np.float64).reshape(-1)
    i = 0
    w1 = g[i : i + INPUT_DIM * HIDDEN_DIM].reshape(INPUT_DIM, HIDDEN_DIM)
    i += INPUT_DIM * HIDDEN_DIM
    b1 = g[i : i + HIDDEN_DIM]
    i += HIDDEN_DIM
    w2 = g[i : i + HIDDEN_DIM * OUTPUT_DIM].reshape(HIDDEN_DIM, OUTPUT_DIM)
    i += HIDDEN_DIM * OUTPUT_DIM
    b2 = g[i : i + OUTPUT_DIM]
    return w1, b1, w2, b2


def forward_packed(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    state_1d: np.ndarray,
) -> np.ndarray:
    """Fast path: no unpack; state_1d shape (INPUT_DIM,)."""
    h = np.tanh(state_1d @ w1 + b1)
    return np.tanh(h @ w2 + b2)


def forward(genome: np.ndarray, state: np.ndarray) -> np.ndarray:
    """state: (INPUT_DIM,) — returns motor commands in [-1, 1]."""
    w1, b1, w2, b2 = unpack(genome)
    x = np.asarray(state, dtype=np.float64).reshape(INPUT_DIM)
    return forward_packed(w1, b1, w2, b2, x)


def random_genome(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=GENOME_SIZE).astype(np.float64)
