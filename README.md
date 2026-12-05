# Algorithmic collusion lab

Q-learning agents that learn to collude without communicating, built in three steps:

1. **Calvano, Calzolari, Denicolò & Pastorello (2020, AER)** — two pricing algorithms in a
   Bertrand duopoly. Replicated at the published scale (1,000 sessions); the published
   profit gain Δ ≈ 0.85 is the check that the learning code is correct.
2. **Dou, Goldstein & Ji (2025, NBER WP 34054)** — informed AI speculators in a Kyle-type
   market with an adaptive market maker. Implemented from the paper's equations and run
   at laptop scale. The environment is validated against analytical benchmarks; the
   learning results are a *qualitative* comparison, not a replication.
3. **Extension (this project)** — speculators observe the value with *different precision*.
   Benchmarks are derived for any precision profile; the code supports two monitoring
   variants (A: realised past value, B: own past signal). Results so far are
   pre-registered (`PREREGISTRATION.md`: parts 1–10 run, 11–14 drafted); the main setting
   is the price grid per lagged value (since part 8).

Author: Renat Shyhin. The code was developed with the help of an AI coding assistant;
model choices, validation and results are documented here and in `TECHNICAL.md`.

`TECHNICAL.md` explains every equation, where it lives in the code, every deviation
from the papers and why, and what does not reproduce.

---

## Setup on a MacBook Pro (Apple M4)

Everything runs natively on Apple Silicon. Numba compiles the simulation loops to
machine code for the M4 and spreads independent sessions over all cores.

**1. Open Terminal and check you are on a native arm64 shell**

```bash
uname -m
```

It must print `arm64`. If it prints `x86_64`, Terminal runs under Rosetta.

Copy only the commands in these boxes. In macOS Terminal (zsh), anything you add after a
command, including a `# note`, is passed to the command as an argument.

**2. Install `uv`** (a fast Python and package manager; it also downloads Python itself)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen Terminal afterwards. If you use Homebrew, `brew install uv` does the same.

**3. Create the environment** (inside the unzipped project folder)

```bash
cd ~/code/algo-collusion-lab
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Use the folder where you put the project; the safest way to get the path right is to type
`cd ` and drag the folder from Finder into the Terminal window. Keep it out of iCloud
Drive, and keep the folder name free of spaces. `uv venv` downloads an arm64 Python 3.12
if needed. Repeat `source .venv/bin/activate` in every new Terminal window.

Python 3.12 is used because every package here ships ready-made Apple Silicon wheels
for it. Without uv: install Python 3.12 from python.org (the "universal2" installer is
native on M4), then `python3.12 -m venv .venv`, `source .venv/bin/activate`,
`pip install -r requirements.txt`.

**4. Check the installation and measure your Mac**

```bash
python scripts/00_check_setup.py
pytest -q
```

`pytest` should report 118 passed and 1 skipped (as of 5 Dec; the skipped test waits for Renat's hand-solved Q-loss example).

`00_check_setup.py` warns if Python runs as x86_64 (about 2× slower), compiles the
code once (cached afterwards, so later runs start immediately), prints your
performance/efficiency core counts and estimates how long each script will take on
**your** machine.

## Running the experiments

Run them in this order. Each script prints its headline numbers and writes JSON and
PNG files to `results/`. The outputs of a verification run (2-core cloud machine, fewer
sessions) and of the full M4 control run are in `reference_results/`, so you can compare. The same seed gives the same
learning path on Apple Silicon and on the x86 test machine (checked on an M4:
Δ equal to 14 significant digits), so differences come only from running more sessions.

| Script | What it does | Default size |
|---|---|---|
| `01_calvano_baseline.py` | Rung 1: Calvano baseline, Δ vs published 0.85, deviation-and-punishment figure | 1,000 sessions |
| `02_dgj_baseline.py` | Rung 2: DGJ at σᵤ = 0.1 and σᵤ = 100 | 30 sessions each |
| `03_dgj_sigma_sweep.py` | Δ across ln σᵤ = −5 … 5 (DGJ Fig. 2A analogue) | 6 × 30 sessions |
| `04_dgj_impulse_response.py` | Price-trigger test (DGJ Fig. 3 analogue) | 30 sessions |
| `05_heterogeneity_pilot.py` | Rung 3 pilot: symmetric vs asymmetric noise, Variants A and B | 26 points × 20 sessions |
| `06_control_experiment.py` | Controls for the pilot: equal action grid, and one learner against a fixed Nash opponent | 32 points × 20 sessions |
| `07_robustness.py` | Robustness of the first results: grid widths, variant B, longer learning; applies the rules in `PREREGISTRATION.md` | 92 points × 20 sessions (~2.5 h) |
| `08_precision_sweep.py` | Collusive part across the precision gap, incl. a both-noisy profile; rules in `PREREGISTRATION.md` (part 2) | 44 points × 20 sessions (~1 h) |
| `09_noise_vs_inequality.py` | Separates the effect of noise from that of inequality at equal average noise; rules in `PREREGISTRATION.md` (part 3); reuses the sweep's points | 28 new points × 20 sessions (~30 min) |
| `10_shock_test.py` | Punishment test: reaction to a price shock in the pair minus that of a lone learner; rules in `PREREGISTRATION.md` (part 4) | 24 runs × 20 sessions (~45 min) |
| `11_final_checks.py` | Market quality for all precision profiles, punishment at equal noise 0.125, finer value grid (n_v = 10); rules in `PREREGISTRATION.md` (part 5) | 50 runs × 20 sessions (~1.5 h) |
| `12_hygiene_checks.py` | Checks of weak points: opponent fixed at its lone-learner level, α and β halved and doubled, baseline at the paper's grid sizes; rules in `PREREGISTRATION.md` (part 6) | 46 runs (~1.5 h) |
| `13_price_grid_audit.py` | Audit: price grid per lagged value (footnote 25 in the July 2025 version of the paper; the clause that a coarser grid lowers collusion is not in that version's text and counts as unverified, see `PREREGISTRATION.md` part 8) at the paper's sizes and at laptop sizes; rules in `PREREGISTRATION.md` (part 8) | 26 runs (~1.5 h; part M alone ~15 min) |
| `14_fine_grid_core.py` | Precision sweep, noise versus inequality and shock test repeated with the price grid per lagged value; same rules (`PREREGISTRATION.md` part 9) | 96 runs (~2 h) |
| `15_shared_noise.py` | Shared versus private noise at equal precision 0.5: Renat's prediction (`PREREGISTRATION.md` part 7) | 24 runs (~45 min) |
| `16_measure_checks.py` | Is the measure sound? Shared-noise curve on new seeds with session-level errors, direct measure, period cap ×4 (`PREREGISTRATION.md` part 10) | 14 runs (~25 min, 17 Nov run) |
| `17_discount_test.py` | Which channel? Discount 0 and 0.5 against 0.95; punishment needs a future (`PREREGISTRATION.md` part 11) | 24 runs (~30–50 min) |
| `18_matched_correlation.py` | Equal against unequal precision at matched signal correlation; run after 16; level w = 0.75 also at cap 8 × 10⁸ (`PREREGISTRATION.md` part 12) | 9 runs (~20 min) |
| `save_qloss_data.py` | Repeats six existing points and saves their Q-tables for the Q-loss analysis; checks them against the saved means | 6 runs (~8 min) |
| `19_qloss.py` | Q-loss: exact best response to the learned rival, against the myopic gain (`PREREGISTRATION.md` part 13); needs `--preregistered` for the saved sessions | no simulation runs (~minutes) |
| `20_gap_check.py` | Small gap check at the paper's sizes: part P's baseline again plus one pre-registered candidate (`PREREGISTRATION.md` part 14) | 2 runs × 12 sessions (~30 min–1.5 h) |
| `plot_correlation.py` | Figure: collusive part against measured signal correlation, existing data | — |
| `playground.py` | One setting (pair and lone learner) in one to two minutes, for practice and live demos; not part of any pre-registered experiment | 4 runs |

A small version of everything, to check that it all works:

```bash
QUICK=1 zsh scripts/run_all.sh
```

Everything at default size (keeps the Mac awake on its own):

```bash
zsh scripts/run_all.sh
```

or one at a time:

```bash
python scripts/01_calvano_baseline.py
caffeinate -i python scripts/03_dgj_sigma_sweep.py
```

`caffeinate -i` keeps the Mac awake while the script runs.

The full default set adds up to about 8 core-hours on the test machine (most of it the
pilot), which should be somewhere between half an hour and an hour and a half on an M4,
depending on the chip. `00_check_setup.py` prints the estimate for yours.

Measured on a 2-core cloud machine (an M4 has 10–16 cores and faster cores, so expect
several times faster; `00_check_setup.py` gives the estimate for your machine):

| Run | Sessions | Wall clock, 2 cores |
|---|---|---|
| 01 Calvano | 1,000 | 1.8 min |
| 02 DGJ baseline | 12 per point | 1.6 min (σᵤ = 0.1), 4.3 min (σᵤ = 100) |
| 04 impulse response | 12 | 2 min |
| 03 sweep | 12 per point | 16 min |
| 05 pilot (σᵤ = 0.1 only, 2 noise levels) | 8 per point | 35 min |

Long runs: plug in the charger, turn off Low Power Mode, keep the lid open, and start
the script with `caffeinate -i` so macOS does not sleep. Sessions at high noise
(σᵤ ≥ e³) hit the 200 M-period cap, so they take the longest.

Useful options (every script has `--help`):

| Command | What it does |
|---|---|
| `python scripts/02_dgj_baseline.py --sessions 10` | quick look with fewer sessions |
| `python scripts/04_dgj_impulse_response.py --sigma-u 100` | impulse responses at high noise |
| `python scripts/04_dgj_impulse_response.py --set n_p=25` | coarser price grid (writes to its own folder) |
| `python scripts/05_heterogeneity_pilot.py --sigma-u 0.1 --noise 0.5 1.0` | smaller pilot |
| `python scripts/01_calvano_baseline.py --threads 4` | limit the number of cores |
| `python scripts/05_heterogeneity_pilot.py --plot-only` | redraw a chart from saved results |
| `python scripts/06_control_experiment.py --sigma-u 0.1` | control at low noise only (about half the time) |
| `python scripts/07_robustness.py --stage caps` | only the longer-learning check (rule R2) |
| `python scripts/07_robustness.py --analyze-only` | verdicts from saved results, without running anything |
| `open results` | show the results folder in Finder |

Every session has its own seed, and parallel runs give bit-identical results to serial
runs, so on the same machine every number reproduces exactly.

## Repository map

```
lab/calvano.py          Calvano model, Nash/monopoly benchmarks, Q-learning, deviation test
lab/dgj_benchmarks.py   Nash and cartel benchmarks for any signal-precision profile
lab/dgj.py              DGJ market: adaptive market maker, Q-learning speculators,
                        evaluation, impulse responses, fixed-strategy validation
lab/qloss.py            Q-loss: the deviator's exact decision problem, best response,
                        simulation check
scripts/00 … 20         run scripts (see table above)
tests/                  118 checks (as of 5 Dec): published values, closed forms, Kyle limit,
                        environment vs theory, reproducibility, decision rules
TECHNICAL.md            equations ↔ code, derivations, scaling decisions, open problems
```
