# Evolutionary Computation: 3D HP Protein Folding

Implementation and experiments for a university artificial intelligence assignment. This repository contains the source, configurations, tests, and benchmark data for assignment 5; generated experiment logs and figures are not included.

Assignment 6 adds triangle-image approximation, resumable IEC, offline comparison questionnaires, and a small RLHF bandit pilot. See [TRIANGLE.md](TRIANGLE.md) for preparation, evaluation, and limitations.

Feedback surveys: [open the three-image evaluation page](https://shunta-kimura.github.io/Evolutionally-Computation/). Each image has eight comparisons, followed by response JSON download and the corresponding Drive submission link.

## Methods

- A three-dimensional cubic-lattice HP model and Darwinian, Baldwinian, and Lamarckian genetic algorithms.
- Hill climbing, simulated annealing, and a discrete Adam-inspired local search.
- Learned embeddings and attention-based mating, with optional cross-attention-based crossover.
- An optional ablation runner for model size, embedding dimensions, and neural update frequency. The ablation is prepared but has not been run as a full experiment.

All methods use a self-avoiding chain and count nonconsecutive neighboring H-H contacts. Lower energies are better. The Adam-inspired local search is a discrete heuristic, not the original Adam optimizer. Attention models are trained online from crossover outcomes; a new model is initialized for each trial.

## Setup and tests

Run commands from the repository root. Python 3 and a virtual environment are required.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

`requirements-lock.txt` records the original experiment environment; package availability may depend on your Python version and platform.

## Running experiments

```sh
# Baseline GA and hill-climbing experiments
sh scripts/run_baseline.sh

# Additional local-search comparisons (run the baseline first)
sh scripts/run_sa.sh
sh scripts/run_momentum.sh

# Attention mating and crossover (run the baseline first)
sh scripts/run_attention.sh

# Capacity ablation: print the plan without starting experiments
sh scripts/run_attention_capacity.sh
# Start or resume the full ablation explicitly
sh scripts/run_attention_capacity.sh --execute
```

The ablation defaults to 5,700 trials, and the other full experiments can also take many hours. Check configuration files under `configs/` before running. Results and figures are written locally under `results/` and `figures/`. The full ablation uses its own output directory, checkpoints each generation, and supports resuming with the same configuration and code. If interrupted partway through a generation, that generation is recomputed. On macOS, display sleep is compatible with execution, but closing the lid may put the machine to sleep.

The original full attention run used 10 48-mer benchmarks, five seeds, three GA variants, and both fixed-generation and fixed-energy-evaluation budgets. Local search uses additional energy evaluations, so equal generations do not imply equal evaluation counts. The additional model-capacity ablation has not yet been measured.

## Benchmark data

`data/benchmarks_original.json` preserves the assignment sequences as originally transcribed. The first and tenth sequences expand to 47 residues, although the assignment calls them 48-mers. `data/benchmarks.json` corrects HP1 and HP10 using Table 1 of [the 48-mer benchmark paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4030990/), retaining reference energies -32 and -33. The other eight 48-mers were also checked for full sequence agreement. `data/paper_table1.json` and `data/benchmark_audit.json` record the comparison.

## Layout

- `src/`: models, search algorithms, experiments, and analysis.
- `configs/`: experiment budgets and neural hyperparameters.
- `scripts/`: runners, benchmark utilities, and result validation.
- `tests/`: unit and small integration tests.
- `data/`: benchmark sequences and verification records.
- `references/attention_capacity_original/`: original attention source snapshots used by compatibility tests.

The code is research coursework. Results depend on seeds, computational budgets, and hardware; the provided methods do not guarantee reaching the reference minimum energies.
