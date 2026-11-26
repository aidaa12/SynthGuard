# SynthGuard: a reproducible neurosymbolic melody-repair pilot

**Paper:** `paper.pdf` (18-page Springer LNCS document)

**Authors listed in the manuscript:** Aida Jemberu (atj2119), Senaf Geleta (sfg2131).

## What this artifact does

This is a self-contained *proof-of-concept* experiment, not an evaluation on a public real-music corpus or a large pretrained language model. It trains a small autoregressive GRU on **procedurally generated eight-note monophonic melodies**, and evaluates five methods:

1. Unconstrained generation.
2. Independent per-note greedy projection.
3. Rejection sampling with 16 attempts.
4. Exact, minimum-cost symbolic repair by dynamic programming.
5. Online constrained generation with a future-reachability mask.

The checker enforces a selected C-major pitch range, allowed durations, maximum adjacent pitch leap, and optional final tonic. These rules are intentionally *requirements of a chosen composition task* and are not general statements about what constitutes valid music.

**The code does not implement a theorem prover, an LLM, arbitrary temporal logic, or expressive polyphonic MIDI editing.** The paper carefully avoids those claims. The symbolic repair's exact optimality applies only to the specified finite melody representation and cost function.

## Run

Install Python 3.10+ packages listed in `requirements.txt` and run:

```bash
python synthguard.py
```

This trains the GRU, runs implementation checks, evaluates 300 melody samples per specification regime, writes tables and MIDI examples, and makes vector plots. The random seed for training is `173`. To rerun only the experiments with the supplied trained model:

```bash
python synthguard.py --eval-only --trials 300
```

The measured millisecond timings depend on the CPU and load; the constraints and methods are otherwise deterministic under saved weights and seeds. Main output files:

- `results/trial_results.csv`: 4,500 rows, one per trial/method/regime.
- `results/summary.csv`: success rates, exact binomial confidence bounds, timing, draw counts, etc.
- `results/diversity.csv`: diversity metrics calculated from generated sequences.
- `results/train_losses.csv`: neural training and held-out token losses.
- `results/model.pt`: trained neural weights.
- `figures/*.pdf`: vector figures used in the paper.
- `samples/*.mid`: examples from the same generator.

For the manuscript, compile the source from this folder with:

```bash
pdflatex paper.tex
pdflatex paper.tex
```

This requires Springer's `llncs.cls` package, used unmodified. The bibliography is included in the `.tex` file for ease of editing.

## Research transparency and submission check

This manuscript was drafted with assistance and the included pilot was executed in this working environment. It **should not be represented as experiments that the named students independently conducted**. Before submission, both authors should review and rerun the code, verify all claims and references, and decide whether to use this pilot or replace it with their own implementation and empirical results. Check that the course permits the intended level of AI assistance and disclose it if required. Do not describe the synthetic motifs as real compositions or the GRU as a pretrained LLM.

## License / data

The original input motifs are generated procedurally by `synthetic_phrase`; no human-music dataset was redistributed. External papers and their authors are acknowledged in the bibliography. The MIDI examples are produced by the supplied model, not copied from third-party songs.
