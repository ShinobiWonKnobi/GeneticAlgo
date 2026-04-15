"""Central settings for GA and simulation (tune here for demos)."""

from __future__ import annotations

import os

# Population / evolution
POPULATION_SIZE = 48
ELITE_COUNT = 3
TOURNAMENT_K = 3
MUTATION_SIGMA = 0.16
MUTATION_GENE_PROB = 0.11
CROSSOVER_RATE = 0.5

# Physics
SIM_STEPS = 360
PHASE_SPEED = 2.5  # multiplier on pi for gait clock
SPACE_ITERATIONS = 18  # lower = faster; 18–22 is usually stable

# Parallel evaluation (0 = use all logical CPUs, capped)
MAX_EVAL_WORKERS = min(8, max(1, (os.cpu_count() or 4)))

# Fitness shaping
FITNESS_VELOCITY_WEIGHT = 0.35  # reward forward motion during episode
FITNESS_UPRIGHT_WEIGHT = 0.08
FITNESS_HEAD_HEIGHT_WEIGHT = 0.12
EARLY_EXIT_FALL_STREAK = 45  # consecutive bad frames → stop sim (0 = disable)
