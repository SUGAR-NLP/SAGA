from __future__ import annotations

import random


def sign_flip_pvalue(differences: list[float], permutations: int, seed: int) -> float:
    if not differences:
        raise ValueError("differences must not be empty")
    rng = random.Random(seed)
    observed = abs(sum(differences) / len(differences))
    extreme = 0
    for _ in range(permutations):
        value = sum(diff if rng.random() < 0.5 else -diff for diff in differences)
        if abs(value / len(differences)) >= observed:
            extreme += 1
    return (extreme + 1.0) / (permutations + 1.0)


def bootstrap_mean_ci(
    values: list[float], samples: int, seed: int, confidence: float = 0.95
) -> tuple[float, float]:
    if not values:
        raise ValueError("values must not be empty")
    rng = random.Random(seed)
    size = len(values)
    means = []
    for _ in range(samples):
        means.append(sum(values[rng.randrange(size)] for _ in range(size)) / size)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    low = min(int(tail * samples), samples - 1)
    high = min(int((1.0 - tail) * samples), samples - 1)
    return means[low], means[high]

