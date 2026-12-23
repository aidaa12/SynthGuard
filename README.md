# SynthGuard: A Study of Symbolic Repair for Constrained Neural Melody Generation

**Authors:** Aida Jemberu and Senaf Geleta, Columbia University.

## Overview

SynthGuard is a controlled proof-of-concept study investigating symbolic repair for constrained neural melody generation. It uses a small autoregressive GRU trained on procedurally generated eight-note monophonic melodies and evaluates five methods:

1. Unconstrained generation.
2. Greedy per-note projection.
3. Rejection sampling with a maximum of 16 attempts.
4. Exact minimum-cost symbolic repair using dynamic programming.
5. Online constrained generation with future-reachability masking.

The symbolic checker enforces pitch-class membership, pitch range, allowed note durations, maximum adjacent pitch intervals and an optional final tonic.

A weighted MaxSAT formulation implemented using Z3 provides an additional comparison with dynamic-programming repair and supports constraints linking distant notes. The two methods agree on minimum repair cost across all 900 draft-regime comparisons.

The optimality guarantee applies only to the specified melody representation, constraints and weighted edit-cost function. The study does not evaluate musical quality, human-composed music, pretrained language models or polyphonic generation.

## Installation

Install Python 3.10 or later and the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproducing the experiments

To train the GRU and evaluate all five methods:

```bash
python synthguard.py --trials 300
```

To evaluate the existing trained model without retraining:

```bash
python synthguard.py --eval-only --trials 300
```

To reproduce the solver experiments, diversity ablation and conditional sampling reference:

```bash
python z3_repair.py
```

The training seed is 173. The evaluation reuses the same 300 initial melodies across three constraint regimes, producing 4,500 trial-method records. Runtime measurements may vary across hardware and software environments.

## Solver-based repair

Z3 and dynamic programming agree on the minimum weighted edit cost in all 900 comparisons.

| Regime | Same cost | Same melody | DP median (ms) | Z3 median (ms) |
|---|---:|---:|---:|---:|
| Relaxed | 300/300 | 290/300 | 0.185 | 18.9 |
| Standard | 300/300 | 282/300 | 0.170 | 30.0 |
| Strict | 300/300 | 286/300 | 0.093 | 21.6 |

The solver also supports two additional constraints: requiring the third and seventh notes to have the same pitch, and limiting each pitch to at most two occurrences. All 1,200 extended-constraint trials returned valid repairs. The equality constraint was independently verified using repeated dynamic-programming searches across 600 comparisons.

## Diversity ablation

The strict-regime diversity ablation compares the same 300 initial melodies under different repair conditions.

| Condition | Distinct pitch sequences |
|---|---:|
| Raw drafts | 289 |
| Pitch-window clipping only | 198 |
| Full strict repair | 183 |
| Repair with restored 60–79 pitch range | 279 |

These results indicate that the narrow pitch range accounts for most of the observed diversity loss under strict repair.

## Additional verification

The supplementary verification function performs 100 exhaustive optimality comparisons under the standard and strict specifications using three- and four-note sequences. All 100 comparisons passed.

An additional experiment evaluated the saved GRU using 20,000 seeds ranging from 1,000,000 to 1,019,999.

| Specification | Raw validity |
|---|---:|
| Relaxed | 39.850% |
| Standard | 13.465% |
| Strict | 7.900% |

To reproduce these checks without retraining:

```bash
python -u -c "import synthguard as s, torch; torch.set_num_threads(1); m=s.TinyGRU(); m.load_state_dict(torch.load('results/model.pt',map_location='cpu',weights_only=False)['state']); m.eval(); s.extra_checks(m)"
```

## Repository contents

- `synthguard.py`: Neural generator, checker, repair algorithm, baselines and evaluation code.
- `z3_repair.py`: Weighted MaxSAT repair and supplementary experiments.
- `extra_figures.py`: Additional plotting code.
- `requirements.txt`: Python dependencies.
- `results/model.pt`: Saved trained GRU weights.
- `results/trial_results.csv`: Original trial-level experimental metrics.
- `results/summary.csv`: Aggregate experimental results.
- `results/diversity.csv`: Output diversity metrics.
- `results/train_losses.csv`: Training and held-out losses.
- `results/z3_results.csv`: Solver comparison results.
- `figures/`: Experimental and illustrative figures.
- `samples/`: Generated MIDI examples.
- `z3_log.txt`: Solver and supplementary experiment logs.
- `extra_checks_log.txt`: Supplementary optimality and sampling verification results.
- `additional_statistics_log.txt`: Additional training-corpus and evaluation statistics.

## Data provenance

The training melodies are generated procedurally using the `synthetic_phrase` function. No human-composed music dataset was used or redistributed. The MIDI examples are generated by the supplied model or its symbolic enforcement methods.
