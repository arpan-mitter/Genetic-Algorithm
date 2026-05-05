# Genetic Algorithm for the Traveling Salesman Problem

A from-scratch implementation of a Genetic Algorithm (GA) for the Traveling Salesman Problem (TSP), written in Python with no GA libraries — every operator is visible and modifiable.

## Motivation

The TSP is the canonical NP-hard combinatorial optimisation problem. Modern research increasingly tackles it (and its richer cousin, the Vehicle Routing Problem) by combining classical metaheuristics with deep learning — for example, learned cost predictors that accelerate the inner loop of a GA, or attention-based policy networks that construct routes directly. To engage with that line of work it helps to first have a clean, transparent baseline GA. That is what this repository is.

## What it does

Given N city coordinates in 2D, the algorithm searches for a near-shortest closed tour visiting every city exactly once.

A 25-city instance solved by the default configuration:

![Best tour found](best_tour.png)

Convergence over 500 generations:

![Convergence curve](convergence.png)

Best distance falls from ~1100 (random) to ~450 (evolved) — a 59% reduction, with the steepest improvement in the first 100 generations and slower refinement thereafter, which is the typical GA pattern.

## Algorithm components

1. **Representation.** A tour is a permutation of city indices.
2. **Population initialisation.** Random permutations.
3. **Selection.** Tournament selection with k=3 — pick three random tours, keep the shortest. Larger k increases selection pressure at the cost of diversity.
4. **Crossover.** Order Crossover (OX1). A standard single-point or two-point crossover cannot be used directly because it produces invalid tours (duplicate cities). OX1 inherits a contiguous segment from one parent and fills the rest in the relative order they appear in the other parent, guaranteeing a valid permutation.
5. **Mutation.** Swap mutation at a low per-gene rate (~2%). Preserves permutation validity by construction and adds enough noise to escape local optima.
6. **Elitism.** The top 5 tours pass to the next generation unchanged. Without elitism the GA can lose its best solution to bad crossovers.

## How to run

```bash
pip install numpy matplotlib
python genetic_algorithm_tsp.py
```

Outputs `best_tour.png` and `convergence.png` in the working directory.

## What I learned building this

- **Encoding determines operator design.** TSP solutions are permutations; this rules out naive crossover and forces the use of permutation-preserving operators such as OX1, PMX, or cycle crossover. The same lesson applies to other combinatorial problems — encoding is half the problem.
- **Exploration vs exploitation is a knob, not a setting.** Mutation rate around 2% works well here; pushing it higher turns the GA into random search, while removing it traps the population in local optima.
- **GAs alone scale poorly.** Past ~50 cities, this implementation slows and quality degrades. This is precisely why current research couples GAs with neural networks — for example, replacing expensive cost evaluations with a learned predictor (Sobhanan et al., *Transportation Science*, 2024), or using a learned policy to seed the initial population.

## Possible extensions

- Replace swap mutation with a 2-opt local search step (memetic algorithm).
- Implement Partially Mapped Crossover (PMX) and compare against OX1.
- Solve the Capacitated VRP variant: extend the encoding to include vehicle assignments.
- Replace the cost function with a small neural cost predictor and study how prediction error propagates through the search.
- Benchmark against Google OR-Tools as a baseline.

## References

- Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*.
- Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*.
- Sobhanan, A., Park, J., Park, J., & Kwon, C. (2024). Genetic Algorithms with Neural Cost Predictor for Solving Hierarchical Vehicle Routing Problems. *Transportation Science*.
