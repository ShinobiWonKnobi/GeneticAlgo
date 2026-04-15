"""Genetic operators: tournament selection, uniform crossover, Gaussian mutation."""

from __future__ import annotations

import numpy as np

from brain import GENOME_SIZE, random_genome
from config import (
    CROSSOVER_RATE,
    ELITE_COUNT,
    MUTATION_GENE_PROB,
    MUTATION_SIGMA,
    POPULATION_SIZE,
    TOURNAMENT_K,
)


def tournament(
    population: np.ndarray,
    fitness: np.ndarray,
    rng: np.random.Generator,
    k: int = TOURNAMENT_K,
) -> np.ndarray:
    """Return one parent genome."""
    k = min(k, len(population))
    idx = rng.choice(len(population), size=k, replace=False)
    best = idx[np.argmax(fitness[idx])]
    return population[best].copy()


def crossover(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    crossover_rate: float = CROSSOVER_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    mask = rng.random(GENOME_SIZE) < crossover_rate
    c1 = np.where(mask, a, b)
    c2 = np.where(mask, b, a)
    return c1, c2


def mutate(
    genome: np.ndarray,
    rng: np.random.Generator,
    sigma: float = MUTATION_SIGMA,
    gene_prob: float = MUTATION_GENE_PROB,
) -> np.ndarray:
    g = genome.copy()
    mask = rng.random(GENOME_SIZE) < gene_prob
    g[mask] += rng.normal(0.0, sigma, size=np.sum(mask))
    np.clip(g, -3.0, 3.0, out=g)
    return g


def next_generation(
    population: np.ndarray,
    fitness: np.ndarray,
    rng: np.random.Generator,
    elite: int = ELITE_COUNT,
    population_size: int = POPULATION_SIZE,
    crossover_rate: float = CROSSOVER_RATE,
    mutation_sigma: float = MUTATION_SIGMA,
    mutation_gene_prob: float = MUTATION_GENE_PROB,
) -> np.ndarray:
    order = np.argsort(-fitness)
    new_pop = np.empty((population_size, GENOME_SIZE), dtype=np.float64)
    for i in range(elite):
        new_pop[i] = population[order[i]].copy()

    i = elite
    while i < population_size:
        p1 = tournament(population, fitness, rng)
        p2 = tournament(population, fitness, rng)
        c1, c2 = crossover(p1, p2, rng, crossover_rate=crossover_rate)
        c1 = mutate(c1, rng, sigma=mutation_sigma, gene_prob=mutation_gene_prob)
        c2 = mutate(c2, rng, sigma=mutation_sigma, gene_prob=mutation_gene_prob)
        new_pop[i] = c1
        i += 1
        if i < population_size:
            new_pop[i] = c2
            i += 1
    return new_pop


def initial_population(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=(n, GENOME_SIZE)).astype(np.float64)
