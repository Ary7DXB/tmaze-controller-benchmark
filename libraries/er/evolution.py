"""Seeded tournament GA with uniform crossover, Gaussian mutation and elitism."""
import numpy as np
from .network import parameter_count


def initialize(cfg, rng):
    """Generation 0: every gene drawn uniformly from [-1, 1] (seeded rng)."""
    return rng.uniform(-1.0, 1.0, (cfg["population_size"], parameter_count(cfg["hidden_size"])))


def tournament(fitness, rng, size):
    """Pick `size` candidates at random (with replacement); return the fittest one's index."""
    candidates = rng.integers(0, len(fitness), size=size)
    return int(candidates[np.argmax(np.asarray(fitness)[candidates])])


def reproduce(population, fitness, cfg, rng):
    """Build the next generation from the current one and its fitness values."""
    population = np.asarray(population, dtype=float)
    fitness = np.asarray(fitness, dtype=float)
    if len(fitness) != len(population) or not np.isfinite(fitness).all():
        raise ValueError("Need one finite fitness value per candidate")
    # Elitism: the best `elite_count` genomes are copied unchanged.
    order = np.argsort(-fitness, kind="stable")
    children = [population[i].copy() for i in order[:cfg["elite_count"]]]
    while len(children) < len(population):
        parent = population[tournament(fitness, rng, cfg["tournament_size"])]
        child = parent.copy()
        # Uniform crossover: each gene comes from either parent with probability 0.5.
        if rng.random() < cfg["crossover_probability"]:
            other = population[tournament(fitness, rng, cfg["tournament_size"])]
            child = np.where(rng.random(child.size) < 0.5, child, other)
        # Gaussian mutation: each gene mutates with probability mutation_probability,
        # by N(0, mutation_sigma); genes are then clipped to [-gene_bound, gene_bound].
        mutate = rng.random(child.size) < cfg["mutation_probability"]
        child += mutate * rng.normal(0.0, cfg["mutation_sigma"], child.size)
        children.append(np.clip(child, -cfg["gene_bound"], cfg["gene_bound"]))
    return np.asarray(children)


def aggregate_fitness(trials):
    """Equal maze weight plus a worst-maze term discourages solving only one maze."""
    means = [np.mean([t["fitness"] for t in trials if t["maze"] == maze]) for maze in ("A", "B")]
    if not np.isfinite(means).all():
        raise ValueError("Fitness requires trials in both mazes")
    return float(0.5 * np.mean(means) + 0.5 * min(means))
