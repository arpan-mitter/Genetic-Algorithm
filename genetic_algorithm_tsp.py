"""
Genetic Algorithm for the Traveling Salesman Problem (TSP)
==========================================================

A from-scratch implementation of a Genetic Algorithm (GA) to find
near-optimal solutions to the classical Traveling Salesman Problem.

The TSP asks: given a set of N cities and pairwise distances, find
the shortest possible tour that visits every city exactly once and
returns to the starting city. It is NP-hard, which means exact
solvers do not scale to large N. Metaheuristics such as the GA
trade optimality for tractability.

This implementation deliberately avoids GA libraries (e.g. DEAP) so
that every operator -- selection, crossover, mutation, elitism --
is visible and modifiable. It is intended as a baseline for further
study of neural-augmented metaheuristics, where a learned cost
predictor or policy network replaces or accelerates parts of the
search loop.

Author: Arpan Mitra
"""

import random
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Reproducibility
random.seed(42)
np.random.seed(42)


# ---------------------------------------------------------------
# 1. Problem instance
# ---------------------------------------------------------------
def generate_cities(n_cities: int, grid_size: int = 100) -> np.ndarray:
    """Return n_cities random 2D points in a [0, grid_size]^2 square."""
    return np.random.rand(n_cities, 2) * grid_size


def compute_distance_matrix(cities: np.ndarray) -> np.ndarray:
    """Pre-compute pairwise Euclidean distances. Vectorised for speed."""
    diff = cities[:, np.newaxis, :] - cities[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


# ---------------------------------------------------------------
# 2. Fitness
# ---------------------------------------------------------------
def tour_distance(tour: List[int], dist: np.ndarray) -> float:
    """Total round-trip length of a tour (returns to start)."""
    total = 0.0
    n = len(tour)
    for i in range(n):
        total += dist[tour[i], tour[(i + 1) % n]]
    return total


# ---------------------------------------------------------------
# 3. Population initialisation
# ---------------------------------------------------------------
def random_tour(n_cities: int) -> List[int]:
    """A uniformly random permutation of [0, n_cities)."""
    tour = list(range(n_cities))
    random.shuffle(tour)
    return tour


def initialise_population(pop_size: int, n_cities: int) -> List[List[int]]:
    return [random_tour(n_cities) for _ in range(pop_size)]


# ---------------------------------------------------------------
# 4. Selection: tournament selection
# ---------------------------------------------------------------
def tournament_selection(population: List[List[int]],
                         dist: np.ndarray,
                         k: int = 3) -> List[int]:
    """
    Pick k random individuals; return the one with the shortest tour.
    Larger k -> more selection pressure (less exploration).
    """
    competitors = random.sample(population, k)
    return min(competitors, key=lambda t: tour_distance(t, dist))


# ---------------------------------------------------------------
# 5. Crossover: Order Crossover (OX1)
# ---------------------------------------------------------------
def order_crossover(parent1: List[int], parent2: List[int]) -> List[int]:
    """
    OX1 preserves the relative ordering of cities from parent2 while
    inheriting a contiguous segment from parent1.

    Steps:
      1. Choose two cut points (a, b) at random in parent1.
      2. Copy parent1[a:b+1] into the same positions of the child.
      3. Walk through parent2 in order and fill the remaining
         positions of the child with cities not already present.

    Crucially, this guarantees the child remains a valid permutation
    (no duplicate cities). Naive single-point crossover would not.
    """
    size = len(parent1)
    a, b = sorted(random.sample(range(size), 2))

    child = [None] * size
    child[a:b + 1] = parent1[a:b + 1]

    inherited = set(child[a:b + 1])
    fill_iter = (c for c in parent2 if c not in inherited)
    for i in range(size):
        if child[i] is None:
            child[i] = next(fill_iter)

    return child


# ---------------------------------------------------------------
# 6. Mutation: swap mutation
# ---------------------------------------------------------------
def swap_mutation(tour: List[int], mutation_rate: float = 0.02) -> List[int]:
    """
    For each position, with probability `mutation_rate`, swap that
    city with another randomly chosen city. Preserves permutation
    validity by construction.
    """
    tour = tour.copy()
    n = len(tour)
    for i in range(n):
        if random.random() < mutation_rate:
            j = random.randint(0, n - 1)
            tour[i], tour[j] = tour[j], tour[i]
    return tour


# ---------------------------------------------------------------
# 7. Main GA loop
# ---------------------------------------------------------------
def genetic_algorithm(cities: np.ndarray,
                      pop_size: int = 100,
                      n_generations: int = 500,
                      elitism: int = 5,
                      mutation_rate: float = 0.02,
                      tournament_k: int = 3,
                      verbose: bool = True
                      ) -> Tuple[List[int], List[float]]:
    """
    Standard generational GA with elitism.

    Returns:
        best_tour: the shortest tour found across all generations.
        history:   best-tour distance at each generation (for plots).
    """
    n_cities = len(cities)
    dist = compute_distance_matrix(cities)

    population = initialise_population(pop_size, n_cities)
    history: List[float] = []

    for gen in range(n_generations):
        # Sort ascending by tour distance
        population.sort(key=lambda t: tour_distance(t, dist))
        best_distance = tour_distance(population[0], dist)
        history.append(best_distance)

        if verbose and gen % 50 == 0:
            print(f"Generation {gen:4d} | Best distance: {best_distance:7.2f}")

        # Elitism: top-N tours pass through unchanged
        new_population = [t.copy() for t in population[:elitism]]

        # Generate offspring until population is refilled
        while len(new_population) < pop_size:
            p1 = tournament_selection(population, dist, tournament_k)
            p2 = tournament_selection(population, dist, tournament_k)
            child = order_crossover(p1, p2)
            child = swap_mutation(child, mutation_rate)
            new_population.append(child)

        population = new_population

    population.sort(key=lambda t: tour_distance(t, dist))
    return population[0], history


# ---------------------------------------------------------------
# 8. Visualisation
# ---------------------------------------------------------------
def plot_tour(cities: np.ndarray,
              tour: List[int],
              title: str = "Tour",
              save_path: str = "best_tour.png") -> None:
    plt.figure(figsize=(8, 6))
    closed_tour = tour + [tour[0]]
    coords = cities[closed_tour]
    plt.plot(coords[:, 0], coords[:, 1], 'b-o', markersize=8, linewidth=1.5)
    plt.scatter(cities[:, 0], cities[:, 1], c='red', s=80, zorder=3)
    for i, (x, y) in enumerate(cities):
        plt.annotate(str(i), (x, y),
                     textcoords="offset points",
                     xytext=(6, 6), fontsize=9)
    plt.title(title)
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_convergence(history: List[float],
                     save_path: str = "convergence.png") -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(history, color='green', linewidth=1.5)
    plt.title("Convergence: Best Tour Distance per Generation")
    plt.xlabel("Generation")
    plt.ylabel("Best Distance")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


# ---------------------------------------------------------------
# 9. Entry point
# ---------------------------------------------------------------
if __name__ == "__main__":
    N_CITIES = 25

    cities = generate_cities(N_CITIES)
    print(f"Solving TSP with {N_CITIES} cities using a Genetic Algorithm")
    print("-" * 60)

    best_tour, history = genetic_algorithm(
        cities,
        pop_size=100,
        n_generations=500,
        elitism=5,
        mutation_rate=0.02,
        tournament_k=3,
    )

    final_distance = tour_distance(best_tour, compute_distance_matrix(cities))
    print("-" * 60)
    print(f"Best tour: {best_tour}")
    print(f"Final distance: {final_distance:.2f}")
    print(f"Improvement: {history[0]:.2f} -> {history[-1]:.2f} "
          f"({(1 - history[-1] / history[0]) * 100:.1f}% reduction)")

    plot_tour(cities, best_tour,
              title=f"Best Tour ({N_CITIES} cities, distance = {final_distance:.2f})")
    plot_convergence(history)
    print("\nSaved best_tour.png and convergence.png")
