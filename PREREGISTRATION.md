# Pre-registration: robustness of the first results

Written on 19 October 2026, **before** any of the runs below were made. The decision rules
are fixed here so that "robust" cannot be redefined after the numbers are in. Changes to
this file after the runs start are visible in the git history and must be explained in a
dated note at the end. `scripts/07_robustness.py` applies these rules automatically.

## What the first results claim

From `reference_results/control` (equal action grid ±30 %, 20 runs per point):

- Under **equal** precision, each speculator trades 7–10 % below its static best response,
  and only when the other one also learns. This is the *collusive part* of restraint.
- Under **unequal** precision (noise q = 0.5 or 1.0 for speculator 2), the collusive part
  falls to 0–3 %.
- The worse-informed speculator still trades 6–13 % below its best response against a
  *fixed* Nash opponent. This is a single-agent *learning bias*, not coordination.

Known weakness: almost all runs with unequal precision (and all at σᵤ = 100) hit the cap
of 2 × 10⁸ periods without formally converging. Only one grid width has been tried.

## Measures

For speculator *i* in a cell, *r* = average aggressiveness ÷ static best response to the
other's actual behaviour (1 = no restraint). With *r*<sub>pair</sub> from runs where both
learn and *r*<sub>fixed</sub> from runs where the other is fixed at its Nash strategy:

- collusive part *c* = *r*<sub>fixed</sub> − *r*<sub>pair</sub>
- learning bias *b* = 1 − *r*<sub>fixed</sub>

Under equal precision *c*<sub>sym</sub> uses the mean of both speculators in the pair.
Standard errors are across runs; the SE of a difference treats the two runs as
independent (different simulations, same seed list).

## Design

| Stage | Cells | Purpose |
|---|---|---|
| grid | widths ±20 %, ±30 %, ±40 % × σᵤ ∈ {0.1, 100} × q ∈ {0, 0.5, 1.0}, pair + fixed-opponent controls, variant A | R1, S1, H3 |
| monitor | width ±30 %, same cells, variant B (own past signal) | Teilfrage: monitoring channel |
| caps | width ±30 %, variant A, all cells, caps 1, 2, 4 × 10⁸ periods, same seeds | R2 |

20 runs (seeds 1–20) per point. Same seeds across caps, so a longer cap continues the
same learning path; the cap comparison is paired.

## Decision rules

**R1 — Fragility (H1) survives the grid width.** At a given width and σᵤ the test is
*informative* only if the symmetric collusive part exists: *c*<sub>sym</sub> ≥ 0.03 and
*c*<sub>sym</sub> > 2 SE. If informative, H1 *holds* there if for both q and both
speculators *c*<sub>asym</sub> ≤ 0.5 · *c*<sub>sym</sub>.
- *Robust*: holds at every informative width and both σᵤ, with at least two widths informative.
- *Grid-dependent*: holds at some informative widths, fails at others. Reported as such.
- *Fails*: fails at ±30 % (the width the first results came from).

**R2 — Capped runs are not transients.** For every cell where fewer than half of the runs
converged: each speculator's mean *r* moves by at most 0.01 between the 2 × 10⁸ and
4 × 10⁸ caps, and the R1 verdict at ±30 % is the same at both caps. If only the
1 × 10⁸ and 2 × 10⁸ caps are available, the same rule on those is a *provisional* pass.
If R2 fails, the first results are reported as statements about a fixed learning budget,
not about learned long-run behaviour.

**S1 — The learning bias of the worse-informed speculator is not a grid artefact.** Its
*b* ≥ 0.03 and > 2 SE at every width, both σᵤ, both q.

**H3 proxy — the two mechanisms react differently.** The collusive part corresponds to
coordinated restraint, the learning bias to restraint without coordination. Supported if,
at ±30 % and both σᵤ, the collusive part falls by at least half from equal to unequal
precision (R1 holds) **and** the learning bias of the worse-informed speculator does not
fall by half (*b*<sub>asym</sub> ≥ 0.5 · max(*b*<sub>sym</sub>, 0.03)). This is a proxy;
the impulse-response test named in the Exposé remains the main H3 test.

**Monitoring channel (A vs B).** Two-sided, no predicted direction. A difference is
reported if |*c*<sub>B</sub> − *c*<sub>A</sub>| > max(0.02, 2 SE) in a cell. Otherwise
"no detectable difference at this scale", which is not evidence of no difference.

## What is not decided by these runs

Results at the scale of Dou, Goldstein & Ji (larger grids, longer windows), more than two
speculators, and the impulse-response analysis.

## Amendments

**20 October 2026 — added after seeing the results.** The planned runs finished on
19 October (`reference_results/robustness`). R2 failed at σᵤ = 100: between the
2 × 10⁸ and 4 × 10⁸ caps the collusive part moved by at most 0.003, but the restraint of
the worse-informed speculator against a fixed opponent moved by up to 0.030. As a
follow-up, not part of the original design, the σᵤ = 100 cells are rerun at an
8 × 10⁸ cap with the same seeds. The R2 verdict above stays "fail" whatever this shows;
the follow-up only tells whether the learning bias levels off, and is reported as an
exploratory check.

---

# Pre-registration 2: precision sweep

Written on 20 October 2026, **before** any of these runs. Applied automatically by
`scripts/08_precision_sweep.py`.

## Question

The first results use two noise levels for speculator 2 (q = 0.5, 1.0) while
speculator 1 sees the value exactly. The research question is about *continuous*
differences in precision. Two things are open:

1. **Shape.** Does the collusive part fade gradually as the precision gap grows, or is it
   already gone at a tiny gap? At q = 0.1 the Nash strategies of the two speculators differ
   by less than 1 %, but the cartel benchmark jumps to a corner where only the informed
   speculator trades. So a collapse at q = 0.1 would point to the changed incentives of
   joint profit maximisation rather than to the information gap itself.
2. **Corner.** Does fragility need one perfectly informed speculator? With noise
   (0.25, 0.75) both speculators trade in the cartel benchmark.

## Design

Equal grid ±30 %, variant A, cap 2 × 10⁸, 20 runs (seeds 1–20), σᵤ ∈ {0.1, 100}.

| Profile (q₁, q₂) | Cells | Role |
|---|---|---|
| (0, 0) | pair, one learner alone | reference for P1 |
| (0, q), q ∈ {0.1, 0.25, 0.5, 1, 2} | pair, each speculator alone against the other fixed at Nash | P1 |
| (0.5, 0.5) | pair, one learner alone | reference for P2 (same average noise) |
| (0.25, 0.75) | pair, each speculator alone | P2 |

Measures as in pre-registration 1. For an unequal profile, ρ = the larger of the two
speculators' collusive parts divided by the collusive part of its reference profile.

## Decision rules

A reference is *informative* if its collusive part is ≥ 0.03 and > 2 SE; otherwise the rule
reports "uninformative".

**P1 — shape** (per σᵤ, reference (0, 0)):
- *Collapse*: ρ(0.1) ≤ 0.5.
- *Gradual*: ρ(0.1) > 0.5 and ρ(q) ≤ 0.5 for q = 1 and q = 2.
- *Mixed*: anything else (reported with the full curve).
Overall: the common verdict if both σᵤ agree, otherwise "depends on noise trading".

**P2 — no perfectly informed speculator needed** (per σᵤ, reference (0.5, 0.5)):
*Holds* if ρ(0.25, 0.75) ≤ 0.5. Overall: holds if it holds at every informative σᵤ.

**Descriptive, no rule:** the learning bias of the worse-informed speculator across q.

## Amendments

None yet.

---

# Pre-registration 3: noise versus inequality

Written on 20 October 2026, after the precision sweep and **before** any of these runs.
Applied automatically by `scripts/09_noise_vs_inequality.py`.

## Why

In the precision sweep, symmetric noise (0.5, 0.5) already reduced the collusive part
from 10.2 % to 2.4 % (σᵤ = 0.1) and from 7.2 % to 3.0 % (σᵤ = 100). So the drop under
unequal precision could come from noise as such rather than from inequality. This run
separates the two by comparing profiles with the same **average noise** m (mean of the
two speculators' noise standard deviations), with and without inequality.

Matching on the mean noise standard deviation is a choice; other matches (e.g. on price
informativeness) are possible and are discussed, not tested, here.

## Design

Equal grid ±30 %, variant A, cap 2 × 10⁸, 20 runs, σᵤ ∈ {0.1, 100}. Points already run
in the precision sweep are reused (same seeds and code give identical results).

| m | equal (m, m) | unequal, one exact (0, 2m) | unequal, both noisy (m/2, 3m/2) |
|---:|---|---|---|
| 0.05 | new | (0, 0.1) from sweep | – |
| 0.125 | new | (0, 0.25) from sweep | – |
| 0.25 | new | (0, 0.5) from sweep | (0.125, 0.375) new |
| 0.5 | from sweep | (0, 1) from sweep | (0.25, 0.75) from sweep |
| 1.0 | new | (0, 2) from sweep | (0.5, 1.5) new |

Equal profiles: pair and one learner alone; unequal: pair and each speculator alone.

## Measures

c(·) as before; for an unequal profile, c is the **mean** of the two speculators'
collusive parts. With c₀ the collusive part at (0, 0):
- noise effect N(m) = c₀ − c(m, m)
- inequality effect E(m) = c(m, m) − c(unequal profile with mean m)
- inequality share s(m) = E / (N + E), only when N + E ≥ 0.02.

## Decision rules (one-exact family; the both-noisy family is reported with the same rules as a secondary check)

**I1 — inequality has an effect of its own** (one-exact family, 5 values of m). At a given σᵤ, E(m) is *detected* at m if
E(m) ≥ 0.01 and E(m) > 2 SE.
- *Yes*: detected at ≥ 3 of the 5 m values at both σᵤ.
- *No*: detected at ≤ 1 m value at both σᵤ — the drop is explained by noise.
- *Partial*: anything else.

For the both-noisy family (3 values of m): *yes* at ≥ 2, *no* at 0, at both σᵤ.

**I2 — which effect is larger.** Over the m values where s is defined:
*mainly noise* if s < 0.5 at every one, *mainly inequality* if s > 0.5 at every one,
otherwise *mixed*. Per σᵤ; overall the common verdict or "depends on noise trading".

## Amendments

None yet.

---

# Pre-registration 4: shock test (punishment)

Written on 31 October 2026, **before** any of these runs. Applied automatically by
`scripts/10_shock_test.py`.

## Why

The restraint decomposition shows *that* speculators hold back together, not *how*.
Collusion sustained by punishment shows up as a reaction to a deviation: after a large
adverse price shock, colluding speculators trade more aggressively for a period
(Dou, Goldstein & Ji 2025, Section 5.3). This run tests for that reaction, and uses a
control that the original test lacks: the same shock applied to a speculator that learned
**alone** against a fixed Nash opponent. A lone learner can also react to a price shock,
simply because its strategy depends on the price; only the part of the reaction beyond
that control requires another learner.

It also addresses the open question from the noise-versus-inequality run: is the
collusive part that remains at equal noise m = 1 (about 2.5 % after removing the part
explained by independent learning biases) sustained by punishment?

## Design

Equal grid ±30 %, variant A, cap 2 × 10⁸, 20 runs (seeds 1–20), σᵤ ∈ {0.1, 100}.
Profiles (q₁, q₂): (0, 0), (0, 0.25), (0, 1), (0.5, 0.5), (1, 1); for each the pair and the
lone-learner controls as in pre-registration 2. After learning, learning is switched off and
a one-off adverse noise-trade shock hits at t = 3, with DGJ's sizes 0.25 %, 2.5 %, 11.5 %,
15 % of the average absolute order; 5,000 paired paths per run (common random numbers).

## Measures

R = change in a speculator's aggressiveness at t = 4 (the period after the shock), in % of
its average aggressiveness, averaged over runs. Punishment response P = R(pair) − R(alone),
SE from the two independent sets of runs.

## Decision rules

A speculator **punishes** if P > 2 SE and P ≥ 0.5 % at both the 11.5 % and the 15 % shock.
The reaction is reported as **trigger-like** if in addition P at the 0.25 % shock is below a
quarter of P at the 11.5 % shock. A profile shows punishment if at least one speculator
punishes.

- **T1 — the test works.** (0, 0) at σᵤ = 0.1 shows punishment. If not, T2–T4 are reported as
  *inconclusive*: the test cannot detect punishment in this setting.
- **T2 — the rebound at m = 1.** (1, 1) at σᵤ = 0.1: punishment → *punishment-based*;
  none → *not punishment-based*.
- **T3 — inequality.** (0, 1) at σᵤ = 0.1: no speculator punishes → *inequality removes
  punishment*; otherwise *punishment survives* (naming the speculator).
- **T4 — H3, main test.** *Supported* if T1 holds, T3 = removes punishment, and S1 (the
  learning bias of the worse-informed speculator) held in the robustness run.

Descriptive, no rule: (0, 0.25), (0.5, 0.5), and every profile at σᵤ = 100, where DGJ find
no price-trigger strategies.

## Amendments

None yet.

---

# Pre-registration 5: final checks

Written on 1 November 2026, **before** any of these runs. Applied automatically by
`scripts/11_final_checks.py`. After this run no further experiments are planned for the
final report; everything else is listed as a limitation.

## Part M — market quality (descriptive, no rule)

The Exposé names price informativeness, liquidity (price impact) and individual profits as
outcome measures; they were not saved in the earlier runs. The pair runs of all 14
precision profiles of pre-registrations 2 and 3 are repeated (same seeds and code, so
restraint is identical) and these are saved: price informativeness var(Σx)/var(u),
realised price impact λ̂ of the market maker, mispricing, profit and aggressiveness per
speculator, Δ, and the Nash and cartel benchmarks of each profile. Reported as curves over
the precision profiles, compared with the Nash and cartel benchmarks. No hypothesis is
tested.

## Part P — does inequality specifically break punishment?

The shock test found punishment by both speculators at (0, 0), by the exactly informed one
only at (0, 0.25), and none at (0.5, 0.5), (1, 1) and (0, 1). Missing is equal noise at
the same average as (0, 0.25): profile (0.125, 0.125), σᵤ = 0.1, pair and lone learner,
same shock test and the same punishment rule as pre-registration 4.

- **P5**: both speculators punish → *inequality specifically weakens punishment* (at the
  same average noise, equal noise keeps it two-sided); no speculator punishes → *noise
  alone already removes punishment at this level*; one → *mixed*.

## Part G — finer value grid

All runs so far use 6 value levels (Dou, Goldstein & Ji: 10). Repeated with n_v = 10 for
profiles (0, 0), (0, 0.5), (0, 1), (0.5, 0.5) at σᵤ ∈ {0.1, 100}, pair and lone-learner
controls, otherwise as pre-registration 2.

- **G1 — main result**: at each σᵤ, the symmetric collusive part at (0, 0) is informative
  (≥ 0.03, > 2 SE) and the larger collusive part at (0, 0.5) and at (0, 1) is at most half
  of it. *Holds* at both σᵤ / *fails* at any informative σᵤ / *uninformative*.
- **G2 — noise effect**: the collusive part at (0.5, 0.5) is at most half of that at (0, 0).
  Same verdicts.

## Amendments

None yet.

---

# Pre-registration 6: three checks of weak points

Written on 10 November 2026, **before** any of these runs. Applied automatically by
`scripts/12_hygiene_checks.py`. These runs test weak points of the existing results;
they do not add a new research question.

## Part S — is the correction for independent learning biases right?

The exploratory "phantom" correction (data/COLUMNS.md) assumes that a speculator keeps the
same aggressiveness when the other one trades less. It then subtracts the restraint that
two such speculators would show without coordinating. This assumption is replaced by a
measurement: speculator *i* learns against an opponent **fixed at the level the opponent
reached when it learned alone** (its lone-learner restraint × its Nash strategy, taken
from `reference_results/precision`). The measured collusive part is then

  c_clean = restraint of *i* in that run − restraint of *i* in the pair.

Profiles (0, 0), (0.25, 0.25), (0.5, 0.5), (1, 1), (0, 0.25), (0, 1); σᵤ ∈ {0.1, 100};
equal grid ±30 %, variant A, cap 2 × 10⁸, 20 runs. Pair values from `reference_results/precision`.

- **S1 — which estimate was closer?** Over the speculator-cases where measured and corrected
  collusive part differ by at least 0.01: *correction supported* if c_clean is closer to the
  corrected value in at least two thirds, *correction rejected* if closer to the measured
  value in at least two thirds, otherwise *mixed*. From here on c_clean is the estimate
  used where it exists.
- **S2 — main result with c_clean.** At each σᵤ: c_clean at (0, 0) is ≥ 0.03 and the larger
  c_clean at (0, 1) is at most half of it. *Holds* at both σᵤ / *fails*.
- **S3 — rebound at (1, 1).** *Real* if c_clean ≥ 0.02 and > 2 SE at both σᵤ, *gone* if
  below 0.02 at both, otherwise *unclear*.

## Part H — learning rate and exploration

All runs so far use α = 0.01 and β = 5 × 10⁻⁷, taken from Dou, Goldstein & Ji before any
run with unequal information; they were never tuned. Here each is halved and doubled, one
at a time (4 settings), for profiles (0, 0), (0, 1), (0.5, 0.5) at σᵤ = 0.1, pair and
lone-learner controls, otherwise as pre-registration 2.

- **H1 — main result.** A setting is *informative* if the collusive part at (0, 0) is
  ≥ 0.03 and > 2 SE. *Robust* if in every informative setting the larger collusive part at
  (0, 1) is at most half of that at (0, 0), with at least 3 informative settings;
  *fails* if it fails in any informative setting; otherwise *insufficient*.
- **H2 — noise effect** (descriptive): the same ratio for (0.5, 0.5).

## Part B — baseline at the paper's grid sizes

The symmetric baseline at laptop scale gives Δ = 0.38 (paper's action grid) to 0.54 (equal
grid); Dou, Goldstein & Ji show about 0.75 for σᵤ = 0.1 (read from their figure, see
TECHNICAL.md 8.2). This run uses their discretisation (10 value levels, 15 actions, 31
price bins, their action grid), their convergence rule (strategies unchanged for 10⁶
periods) and a cap of 2 × 10⁹ periods; σᵤ = 0.1, exact equal information, 50 runs for the
pair and 20 for a lone learner.

- **B1.** *Reproduced* if mean Δ ≥ 0.65; *partly* if 0.50 ≤ Δ < 0.65; *not reproduced*
  below 0.50. Whatever the outcome, the collusive part and the share of converged runs at
  this scale are reported.

## Amendments

None yet.

---

# Pre-registration 7: shared versus private noise (signal similarity)

Committed on 11 November 2026, **before** the engine was changed to allow shared noise and
before any run. The prediction and its thresholds are Renat Shyhin's own, written before
any result of this experiment existed; the design below it was fixed by Claude (AI
assistant), which also proposed the experiment.

## Question

All earlier runs changed how *precise* the signals are. They cannot say whether collusion
breaks because signals are imprecise or because the two speculators no longer see the
*same* thing. This experiment holds precision fixed and changes only how much of the
noise the two speculators share.

## My prediction (11 November 2026, 16:08 CET, unchanged wording)

> 1. At 100 % shared noise, coordination returns to roughly the exact-information level,
>    about 10 %. Reason: the signal is common, so the situation is symmetric. Each
>    speculator can predict the other's order and notice a deviation. Symmetry matters,
>    not the blur of the signal. Confidence: "most likely".
> 2. "Collusion survives" means coordination at 100 % shared noise is ≥ 6 % and more than
>    2 SE.
> 3. I am wrong if coordination at 100 % is below 3 %, i.e. at the level of independent
>    noise. A result between 3 % and 6 % counts as "partly right / inconclusive".

## Design

Both speculators receive a signal with noise standard deviation 0.5:

  signal_i = value + 0.5 · ( √w · η + √(1 − w) · e_i ),

with η, e₁, e₂ independent standard normal and w the shared part of the noise variance,
w ∈ {0, 0.25, 0.5, 0.75, 1}. The signal is then placed on the value grid as before. Each
signal is equally precise for every w; at w = 1 both speculators receive the identical
signal, at w = 0 this is the earlier profile (0.5, 0.5).

σᵤ ∈ {0.1, 100}; for every w the pair and one lone learner against a fixed Nash opponent;
equal grid ±30 %, variant A, cap 2 × 10⁸, 20 runs (seeds 1–20). Nash strategies and best
responses are derived for the joint signal distribution of each w before the runs; at
w = 0 they must reproduce the existing benchmarks of (0.5, 0.5).

"Coordination" is the collusive part *c* of pre-registration 1 (restraint of the lone
learner − restraint in the pair). For reference, at σᵤ = 0.1: exact information
*c* = 10.2 %, independent noise 0.5 (w = 0) *c* = 2.4 % in the earlier runs.

## Decision rules

**V1 — the prediction (σᵤ = 0.1, w = 1).** *Confirmed* if *c* ≥ 0.06 and *c* > 2 SE.
*Wrong* if *c* < 0.03. Anything else: *partly right / inconclusive*.

**V2 — high noise trading (σᵤ = 100, w = 1), secondary, added by Claude.** The same rule
with the thresholds in proportion to the exact-information level there (7.2 %):
*confirmed* if *c* ≥ 0.043 and > 2 SE, *wrong* if *c* < 0.022.

**V3 — punishment (σᵤ = 0.1, w = 1), secondary, added by Claude.** The prediction's reason
is that a deviation can be noticed. Shock test and punishment rule of pre-registration 4:
*punishment returns* if at least one speculator punishes, otherwise *no punishment*.

**Descriptive, no rule:** *c* for every w (does it rise steadily with the shared part?);
the direct measurement of pre-registration 6 (opponent fixed at its lone-learner level)
at w = 0 and w = 1.

## Amendments

**11 November 2026, before any run of this experiment.** The audit in pre-registration 8
found that the price grid in the state was coarser than the paper's. Which price grid this
experiment uses is decided by rule L1 there, before it is run; the prediction, its
thresholds and the design above are unchanged.

**12 November 2026, before any run of this experiment.** Rule L1 held, so this experiment
uses the price grid per lagged value (`price_grid="per_value"`, variant A). Rule V3, which
was added by Claude and is not part of Renat's prediction, is tightened because of the
observation in pre-registration 9: a speculator now counts as punishing only if, in
addition to the rule of pre-registration 4, **its own reaction in the pair** to the 11.5 %
and the 15 % shock is ≥ 0.005 and > 2 SE. V1 and V2 are unchanged.

**12 November 2026, later, before any run of this experiment.** V2 (Claude's rule) is
rewritten. Its thresholds (4.3 % and 2.2 %) were scaled to the exact-information level of
the coarse grid (7.2 %). With the fine grid, independent noise alone (w = 0) already gives
a collusive part of 4.7 % at σᵤ = 100 (pre-registration 9), so the old V2 could
"confirm" without any effect of sharing. New V2 at σᵤ = 100: *wrong* if
c(w = 1) − c(w = 0) ≤ 2 SE; *confirmed* if that rise is larger than 2 SE and
c(w = 1) ≥ 0.6 × 11.1 % (the fine-grid exact-information level); otherwise *partly right /
inconclusive*.

*Note on V1 (Renat's rule, unchanged).* With the fine grid, independent noise (w = 0)
gives c = 3.3 % at σᵤ = 0.1 (pre-registration 9), just above V1's "wrong" threshold of 3 %,
which the prediction describes as "the level of independent noise". V1 stays exactly as
committed unless Renat amends it before the run.

---

# Pre-registration 8: price grid per lagged value (audit of the implementation)

Written on 11 November 2026, before the two runs below were made on the full budget.

## What the audit found

The baseline at the paper's grid sizes gave Δ = 0.31 instead of about 0.75 (check B1).
Comparing the code with the paper's text line by line turned up one difference. The paper
builds the price grid "similarly" to the order grid, which is defined per value, and its
footnote 16 says that with n_p ≈ 2 n_x "a one-grid point change in one informed AI
speculator's order will result in a change in price p_t over the grid", and that a coarser
grid "lowers the possibility of algorithmic collusion through price-trigger strategies".
The code used **one price grid for all values**. There one order step moves the price by
0.001–0.012, while a price bin is 0.088 wide (paper's sizes), so a deviation is almost
never visible in the state. With **one price grid per lagged value** (option
`price_grid="per_value"`) one order step moves the price by one grid point, as the
footnote requires. Results with the old setting are unchanged bit for bit.

A first look on the slow cloud machine (12 runs, cap 10⁹, not a full-budget run and seen
before this text was written): Δ = 0.39, collusive part 5.9 %, no run converged. So the
difference matters but does not close the gap by itself at that learning length.

All results of pre-registrations 1–7 were obtained with the single price grid. They stand
as results for a market with coarse price monitoring; whether they carry over to the
paper's finer monitoring is what part L tests.

## Runs

**Part P — paper's sizes, price grid per value.** As check B (10 value levels, 15 actions,
31 price bins, paper's action grid and convergence rule, σᵤ = 0.1, exact equal
information), cap 10¹⁰ periods, 12 runs for the pair and 6 for a lone learner.

- **P1.** *Reproduced* if mean Δ ≥ 0.65; *partly* if 0.50 ≤ Δ < 0.65; *not reproduced*
  below 0.50. Converged share and collusive part are reported.

**Part L — laptop sizes, price grid per value.** Profiles (0, 0), (0, 1), (0.5, 0.5);
σᵤ ∈ {0.1, 100}; pair and lone-learner controls; equal action grid ±30 %, variant A, cap
2 × 10⁸, 20 runs. With noisy signals the grid is the one of the realised lagged value;
prices outside it fall into its end bins.

- **L1 — main result.** At each σᵤ: *informative* if the collusive part at (0, 0) is
  ≥ 0.03 and > 2 SE; then *holds* if the larger collusive part at (0, 1) is at most half of
  it. Overall *holds* at every informative σᵤ / *fails* / *uninformative*.
- **L2 — noise effect** (descriptive): the same ratio for (0.5, 0.5).
- Descriptive: how the collusive part at (0, 0) compares with the single-grid value
  (10.2 % and 7.2 %), and the converged shares.

## What follows from the outcome

If L1 holds, the experiments are repeated with the per-value grid as the main setting
before the final report, and pre-registration 7 is run with it (amendment below). If L1
fails or is uninformative, the earlier results are reported as specific to coarse price
monitoring, and the design is reconsidered before any further run.

## Amendments

**11 November 2026, after parts P and L were run (P1 not reproduced, L1 holds) and before
part M was run.** Reading the L results showed a weakness in how the finer grid was built
for noisy signals. The grid is the one of the *realised* lagged value, but a speculator
with a noisy signal traded on its *signal*. When signal and value differ, its own order
already pushes the price outside its grid, although it knows that order. Part of the drop
under noise in part L could therefore come from this construction and not from the
economics. Part M repeats the noisy profiles of part L with the grid of the speculator's
**own past signal** (variant B, `monitor="own_signal"`), which removes exactly this effect:
profiles (0, 1) and (0.5, 0.5), σᵤ ∈ {0.1, 100}, pair and controls, otherwise as part L.
At (0, 0) the two constructions are identical.

- **M1 — does the construction matter?** For every noisy case and speculator, the collusive
  part with the own-signal grid is compared with part L. *Matters* if any differs by more
  than max(0.02, 2 SE); otherwise *does not matter*.
- **M2 — main result with the own-signal grid:** rule L1 applied to part M.

If M1 = *matters*, results under noisy signals depend on how the price memory is built,
and that has to be settled (in the report, as a design choice with both versions shown)
before pre-registration 7 is run.

**12 November 2026.** Part M was run: M1 = *does not matter* (no case differs by more than
max(0.02, 2 SE); the largest differences are −1.1 and −1.3 points at (0.5, 0.5)),
M2 = *holds*.

**16 November 2026, citation note (no rule changes).** In the paper version checked now
(NBER WP 34054, July 2025) the sentence about n_p ≈ 2 n_x is **footnote 25**, and the second
quoted clause (a coarser grid "lowers the possibility of algorithmic collusion through
price-trigger strategies") does not appear in its text. It may come from an earlier
version of the paper; until that is found, the clause counts as unverified.

---

# Pre-registration 9: core experiments with the price grid per lagged value

Written on 12 November 2026, before any of these runs. Rule L1 of pre-registration 8 held,
so the price grid per lagged value (`price_grid="per_value"`, grid of the realised lagged
value, variant A) becomes the main setting. The three core experiments are repeated with
it, with **the same designs and the same decision rules as before**, applied by the same
scripts (`scripts/14_fine_grid_core.py` runs them):

| Experiment | Earlier pre-registration | Rules | Output |
|---|---|---|---|
| Precision sweep, 44 points | 2 | P1 (shape), P2 (no perfectly informed speculator needed) | `results/precision_fine` |
| Noise versus inequality, 28 further points | 3 | I1, I2 | `results/precision_fine` |
| Shock test, 24 runs | 4 | T1–T4 | `results/shock_fine` |

Nothing else changes: equal action grid ±30 %, cap 2 × 10⁸, 20 runs (seeds 1–20),
σᵤ ∈ {0.1, 100}. For T4 the learning bias of the worse-informed speculator must again be
≥ 0.03 at (0, 1) in the new runs.

**How the two sets of results are used.** The runs with the single price grid
(pre-registrations 1–6) are reported as the *coarse monitoring* condition, the new runs as
the *fine monitoring* condition, which is the one closest to the paper. Where the two
disagree, the report says so and gives both; the fine-monitoring verdicts are the main ones.
The exploratory correction rejected by rule S1 is not used.

**Not repeated here:** grid widths, learning length, α and β, the direct measurement of
coordination and the finer value grid. A short version of these checks for the fine grid
follows in a separate pre-registration once these results exist.

## Amendments

**12 November 2026, after the runs.** Verdicts as computed by the scripts: P1 *gradual* at
both σᵤ; P2 *fails* (σᵤ = 0.1: the better-informed speculator at (0.25, 0.75) keeps
ρ = 0.89 of the coordination at (0.5, 0.5); σᵤ = 100: holds); I1 *partial* (one exact),
*yes* (both noisy); I2 *mixed* / *mainly noise*; T1 *yes*; T2 *not punishment-based*;
T3 *punishment survives (spec1)*; T4 *not supported*.

*Exploratory observation, not a rule.* T3 is driven by the control, not by the pair. At
(0, 1) the better-informed speculator in the pair hardly reacts to the 15 % shock
(+0.07 %, 2 of 20 runs negative, 4 positive), while the same speculator learning alone
reacts by −3.9 % (all 20 runs negative). The difference passes the rule, but the pair does
not trade more aggressively after the shock, which is what punishment means. With the
coarse grid the lone learners reacted little, so the issue did not arise. The rule of
pre-registration 4 stays as it is for experiments 4 and 9 and is reported with this
observation. Looking at the pair's own reaction, the pattern of experiment 4 repeats:
+3.2 % / +3.3 % at (0, 0) (all 20 runs positive), +2.6 % / +0.6 % at (0, 0.25), +0.1 % /
+0.2 % at (0, 1), and ≤ +0.4 % with equal noise.

---

# Pre-registration 10: is the measure sound? (new sample, corrected errors, cap test)

Written on 14 November 2026, **before** any full run of this experiment (smoke tests with a
tiny budget only). Design and rules by Claude (AI assistant); the prediction is Renat
Shyhin's own. Applied by `scripts/16_measure_checks.py`, output `results/measure_checks`.

**Status: confirmation, except the cap test.** The rise of *c* with the shared part w is
already visible in pre-registration 7 (3.3 → 3.6 → 4.4 → 6.3 → 9.7 %). This run repeats it
on new seeds with a correct standard error. Only the cap test (C1) has an outcome that the
existing data do not suggest.

## Why

The ± in pre-registration 7 (`scripts/15_shared_noise.py`, `collusive_part`) treats the two
speculators of one session as independent. If their restraint moves together, that
understates the error. The saved files hold only means, so the corrected error needs a new
sample with per-session data. Pre-registration 6 made the direct measurement (opponent
fixed at its lone-learner level) the preferred estimate where it exists, so it is tested
too. At w = 0.75 no pair converged within the cap (0 of 20), so the cap might shape *c*.

## My prediction (16 November 2026, 21:06 CET)

The phrasing and format were tidied by Claude at my request.

> 1. Yes. Coordination c rises with the shared part of the noise w. The more noise the two
>    speculators share, the more alike their signals are, so the more they coordinate. At
>    w = 1 the signals are identical, so c is clearly higher than at w = 0.
>    Size: on seeds 21–40, c at each w is within ±20 % (relative) of its value on seeds 1–20.
>    I'm wrong if: on seeds 21–40 the slope is not more than 2 SE, or c(w = 1) − c(w = 0) is
>    not more than 2 SE.
> 2. Cap-robust. At w = 0.75, raising the cap from 2 × 10⁸ to 8 × 10⁸ will change c only a
>    little, within 2 SE. An earlier check with smaller caps (2 × 10⁸ vs 4 × 10⁸) moved c by
>    at most 0.003. The point of this run is to repeat the result qualitatively, and the
>    result should stay about the same.
>    I'm wrong if: |c(8 × 10⁸) − c(2 × 10⁸)| is 2 SE or more.

No confidence figure is given: Renat regards this run as qualitative. (The 0.003 comes
from the 20 October amendment to pre-registration 1: σᵤ = 100, single price grid.)

## Design

As pre-registration 7 at σᵤ = 0.1 (noise 0.5 each, w ∈ {0, 0.25, 0.5, 0.75, 1}, pair and
lone learner against a fixed Nash opponent for every w, direct measurement at w = 0 and 1;
equal grid ±30 %, variant A, price grid per lagged value, cap 2 × 10⁸), with **seeds 21–40**
(new). Every point saves per-session arrays. Cap test: w = 0.75, pair and lone learner, cap
8 × 10⁸, seeds 21–40.

Per session k: c_k = restraint of the lone learner − mean restraint of the two speculators
in the pair; c_direct,k = restraint of speculator 1 against the opponent fixed at its
lone-learner level − its restraint in the pair. Points are paired by seed; the SE of a
difference is the standard deviation of the per-seed differences / √20.

## Decision rules

- **R1 — slope.** OLS slope of mean *c* on w over the five w. SE from a session-level
  bootstrap (the 20 seeds resampled with replacement, the same draw for all points,
  10,000 draws, bootstrap seed 12345). *Rises* if slope > 2 SE, otherwise *no clear rise*.
- **R2 — difference.** c(w = 1) − c(w = 0) with paired SE. *Higher at w = 1* if > 2 SE,
  otherwise *not clearly higher*. Applied to *c* and to the direct measure.
- **C1 — cap.** Δc = c(8 × 10⁸) − c(2 × 10⁸) at w = 0.75, paired SE. *Cap-robust* if
  |Δc| < 2 SE, otherwise *cap-sensitive*. Converged shares for both caps are reported.

- **R3 — size (Renat's ±20 %).** *Holds* if c on seeds 21–40 lies within ±20 % of its
  seeds 1–20 value at every w, i.e. inside 2.66–3.99 % (w = 0; old value 3.32 %),
  2.90–4.35 % (0.25; 3.63 %), 3.55–5.33 % (0.5; 4.44 %), 5.03–7.55 % (0.75; 6.29 %) and
  7.75–11.63 % (1; 9.69 %); otherwise *fails*, with the w outside their range named. Read
  from the verdict table of `16_measure_checks.py`.

**Descriptive, no rule:** pair term and lone-learner term separately for every w; the old ±
next to the corrected SE; seeds 21–40 next to seeds 1–20.

## Amendments

**17 November 2026, after the run** (14 points, seeds 21–40, 25 min). Verdicts as computed
by the script: R1 *rises* (slope +6.18 points per unit w, bootstrap SE 0.47); R2 *higher at
w = 1* for c (+6.78, SE 0.51) and for the direct measure (+5.94, SE 0.41); C1
**cap-sensitive** (Δc = −1.03 points, SE 0.45, i.e. 2.3 SE; c falls from 5.91 % to 4.88 %;
converged pairs 0 % → 100 %, lone learners 0 % → 100 %). R3 (±20 %), read from the table:
**fails at w = 0.5** (5.40 % against the range 3.55–5.33 %); the other four lie inside
(3.02, 4.03, 5.91, 9.80 %). So part 1 of the prediction is confirmed in direction and
misses its size claim at one point; part 2 is wrong by its own rule. The corrected SE is
larger than the old ± at four of five w (e.g. 0.31 against 0.25 at w = 0).

**5 December 2026, after the results — my clarification of the size claim.** The ±20 % in
part 1 was a placeholder; I had misunderstood what the size claim was for. What I meant: c
on seeds 21–40 is at most 8 % (relative) below its seeds 1–20 value at every w; anything
above counts as consistent, because a drop of a few percent can be noise. This was written
after the results were known, so R3 and its verdict above stay as pre-registered. Read
from the same table, the clarified claim **fails at w = 0** (3.02 % against a floor of
3.05 %, i.e. −9.0 %); the other four lie at or above their floors (4.03 ≥ 3.34, 5.40 ≥
4.08, 5.91 ≥ 5.79, 9.80 ≥ 8.91 %).

**5 December 2026 — my verdict.** Part 1: the direction holds. Coordination rises with the
shared part of the noise. My size claim is wrong by its own rule at w = 0 (−9 % against my
8 %). The miss (0.30 points) is smaller than the standard error of the difference (about
0.40, from the new SE 0.31 and the old ± 0.25), so my threshold was tighter than the noise.
Part 2 is wrong: with four times the learning steps every pair finished learning, and
coordination at w = 0.75 fell from 5.91 % to 4.88 %.
*My explanation:* with four times the steps, the effect of chance in single steps evens
out, and the number becomes more stable and closer to the true value.
*Claude's explanation (hypothesis, unverified):* the seeds are the same in both runs, so
the shift is systematic, not chance evening out. At 2 × 10⁸ steps the pairs were still
learning and still experimenting; part of the measured restraint was that they had not yet
learned to trade aggressively. At 8 × 10⁸ steps every pair finished learning.
I still trust the rise with w, but it is measured where most pairs had not finished
learning. Whether it holds at full convergence at every w is untested.

---

# Pre-registration 11: which channel is it? (discount factor)

Written on 14 November 2026, **before** any full run of this experiment. Design and rules
by Claude; the prediction is Renat Shyhin's own. Applied by `scripts/17_discount_test.py`,
output `results/discount_test`.

**Status: open.** No existing run varies the discount factor.

## Why

Dou, Goldstein & Ji (NBER WP 34054, July 2025) name two mechanisms (Introduction, p. 4):
price-trigger strategies with a punishment regime ("artificial intelligence", Definition
3.2) and a learning bias that over-prunes aggressive strategies, without punishment
("artificial stupidity", Definition 3.3). Proposition 3.4 (p. 19): with price triggers, a
lower discount factor ρ lowers collusion capacity; in the bias equilibrium "ρ does not
affect ΔC". Their simulations (Section 6, Figure 8, p. 41, ρ from 0.05 to 0.95) show Δ
falling steeply with ρ at σᵤ = 0.1 and staying roughly flat at σᵤ = 100. This project
found no punishment under shared noise (pre-registration 7, V3), so the question is
whether its coordination behaves like the bias channel.

**The inference runs one way.** Agents with discount 0 put no weight on the future, so
they cannot punish. Coordination that survives at discount 0 is strong evidence against a
punishment channel. Coordination that falls is **not** proof of punishment, because the
discount also changes learning itself (the initial Q-values scale with 1/(1 − ρ),
`lab/dgj.py` `setup`, as in DGJ Section 4.2; convergence changes). ρ = 0 lies outside the
paper's range (0, 1) and is chosen on purpose, as the case where punishment is impossible.

## My prediction (5 December 2026, 12:02 CET)

The phrasing and format were tidied by Claude at my request.

> At discount 0 the agents care only about the current round. For each of them, competing
> is then the dominant strategy, as in a prisoner's dilemma, so they stop holding back.
> 1. Shared noise (w = 1, σᵤ = 0.1): coordination *falls*, from about 9.7 % to below 2 %.
>    I'm wrong if it stays at half or more of its value at discount 0.95.
> 2. Exact information at σᵤ = 0.1 (the gate): coordination also *falls*, to below 30 % of
>    its value at discount 0.95. I'm wrong if it stays at half or more.
> 3. Discount 0.5: coordination is not near the middle. It is either above 65 % or below
>    35 % of its value at discount 0.95.
>
> No prediction for independent noise or for exact information at σᵤ = 100.

## Design

Price grid per lagged value, equal grid ±30 %, variant A, cap 2 × 10⁸, **seeds 1–20**, pair
and lone learner, both learning with the same discount. Four profiles: exact information,
independent noise 0.5 (w = 0) and fully shared noise 0.5 (w = 1) at σᵤ = 0.1; exact
information at σᵤ = 100 (the bias regime, control). Discounts ρ ∈ {0, 0.5}, compared with
ρ = 0.95. The ρ = 0.95 points are rerun with the same seeds to get per-session arrays; they
must reproduce the saved means (pre-registrations 7 and 9) exactly, and any mismatch is
reported. Sixteen new points and eight reruns.

## Decision rules

For each profile and ρ′ ∈ {0, 0.5}: Δc = c(ρ′) − c(0.95), paired SE (by seed).
*Unchanged* if |Δc| < max(0.01, 2 SE); *falls* if c(ρ′) < 0.5 · c(0.95); *rises* if
Δc > max(0.01, 2 SE); otherwise *in between*.

**Gate.** The test counts only if exact information at σᵤ = 0.1, the profile that does
punish in the shock test (pre-registrations 4 and 9, T1), *falls* at ρ = 0. If it does
not, the verdict is *test not informative*.

**J1 (main, ρ = 0, shared noise w = 1, σᵤ = 0.1).** If the gate passes: *unchanged* →
*evidence against a punishment channel*; *falls* → *consistent with punishment, not proof*;
anything else → *inconclusive*.

**Descriptive, same labels, no further rule:** ρ = 0.5 (with its own gate: exact
information at σᵤ = 0.1 must fall at ρ = 0.5); w = 0; exact information at σᵤ = 100;
converged shares and learning length per point.

## Amendments

**5 December 2026, after the run** (24 points, seeds 1–20, 12:25–13:05 CET). The eight
ρ = 0.95 reruns reproduce the saved means exactly (max |diff| 0). Verdicts as computed by
the script: **gate not passed** — exact information at σᵤ = 0.1 *rises* at ρ = 0 (c 12.39 →
14.33 %, Δc +1.94, SE 0.34) instead of falling; so **J1: test not informative** (and the
same at ρ = 0.5, where it is *unchanged*, 12.65 %). Descriptive, by label: shared noise
w = 1 *unchanged* at ρ = 0 (9.69 → 9.72 %, Δc +0.03, SE 0.25) and *in between* at 0.5
(8.35 %); w = 0 *unchanged* at 0 (3.07 %), *in between* at 0.5 (2.00 %); exact information
at σᵤ = 100 *rises* at 0 (11.14 → 12.79 %), *unchanged* at 0.5 (10.45 %). No profile falls
at either discount. Δ of the pair at σᵤ = 0.1, exact information: 0.64 (ρ = 0.95), 0.60
(ρ = 0). My prediction, read from the table: part 1 wrong (9.72 %, not below 2 %); part 2
wrong (the gate rose, not below 30 %); part 3 (ρ = 0.5 not in the middle, 35–65 % of the
ρ = 0.95 value) holds for exact information (102 %), w = 1 (86 %) and σᵤ = 100 (94 %),
fails for w = 0 (60 %). Results in `reference_results/discount_test`.

**5 December 2026 — my verdict.** My prediction was wrong in both main parts. With no
weight on the future, coordination did not fall: it stayed the same with shared noise
(9.72 %) and rose with exact information (14.33 %). I had reasoned from the prisoner's
dilemma, where caring only about now means competing. Part 3 (ρ = 0.5 not in the middle)
held except at w = 0.
*My explanation:* when neither agent thinks about the future, neither thinks about what
the other will do. Both chase the same goal in the current round, so they act alike.
*Claude's explanation (hypothesis, unverified):* c measures holding back, not how alike the
actions are. With exact information at ρ = 0 a lone learner trades exactly the competitive
amount (restraint 1.000), while in the pair each trades about 14 % less (0.857). Neither
can value the future, so this cannot be punishment. It must come from learning next to
another learner: while the other is still experimenting, aggressive trades earn noisy and
often poor payoffs, and the agent learns to avoid them (the learning bias in Dou,
Goldstein & Ji).

---

# Pre-registration 12: correlation is not enough (matched experiment)

Written on 14 November 2026, **before** any full run of this experiment. Design and rules
by Claude; the prediction is Renat Shyhin's own. Applied by `scripts/18_matched_correlation.py`,
output `results/matched_correlation`; figure by `scripts/plot_correlation.py` (existing
data, descriptive).

**Status: confirmation.** Existing data already point this way: equal precision with
half-shared noise (measured correlation 0.859) gives c = 4.4 %, unequal precision (0, 0.5)
(measured correlation 0.866) gives 2.5 % (mean of 3.7 and 1.2 for the two speculators).

## Why

If coordination depended only on how similar the two signals are, a single number (their
correlation) would predict *c*. The existing data say that unequal precision sits lower at
the same correlation, which would mean inequality matters in its own right. This
experiment compares the two at exactly matched correlation.

## My prediction (5 December 2026, 12:02 CET)

The phrasing and format were tidied by Claude at my request.

> At the same correlation, coordination is lower when precision is unequal, at both levels.
> The two speculators are otherwise identical. If one sees the value less precisely, even a
> small difference in what they see makes them act differently, so coordinating is harder.
> Size: it depends on how noisy the less precise signal is; no number.
> I'm wrong if unequal precision is not clearly lower (more than 2 SE) at either level.

## Design

Correlation = correlation of the two **discretised** signals (values on the value grid),
uniform value prior, computed from `joint_signal_matrix`. Two levels: the correlation of the
equal profile (0.5, 0.5) at w = 0.5 and at w = 0.75. For each level, q is chosen so that the
unequal profile (0, q) with independent noise has the same correlation (root search; q and
the achieved correlation are reported). Computed before any run, from the signal
distributions alone: w = 0.5 → correlation 0.8585, q = 0.519; w = 0.75 → correlation
0.9146, q = 0.378. Only the unequal arm is run: pair and both lone
learners, σᵤ = 0.1, seeds 21–40, settings as pre-registration 10 (6 points). The equal arm
is taken from pre-registration 10 (same seeds).

c of the unequal arm, per seed: the mean over the two speculators of (restraint learning
alone − restraint in the pair).

## Decision rule

**A1.** At each level, d = c_equal − c_unequal, paired SE. *Lower* if d > 2 SE.
*Correlation is not enough* if lower at both levels, *partly* if at one, *not supported* if
at neither.

**Descriptive, no rule:** the figure of *c* against measured correlation for the three
families (equal precision, unequal precision, shared noise), existing data, at σᵤ = 0.1
and σᵤ = 100 (the matched experiment runs only at σᵤ = 0.1).

## Amendments

**5 December 2026, before any run — cap.** Pre-registration 10 found c cap-sensitive at
w = 0.75 (C1), and the equal arm of level 2 is that point at cap 2 × 10⁸. The main
comparison stays at cap 2 × 10⁸; level 2 is read as a comparison at a fixed learning
budget, not at convergence. In addition, level 2 is run once at cap 8 × 10⁸: only the
unequal arm (pair and both lone learners, seeds 21–40, 3 points), since the equal arm at
8 × 10⁸ exists from the cap test of pre-registration 10 (same seeds). Rule A1 is applied to
it and reported next to the main result.

**5 December 2026, after the run** (9 points, seeds 21–40, 13:18–13:29 CET). Verdicts as
computed by the script: **A1: correlation is not enough** — *lower* at both levels. Level
w = 0.5 (correlation 0.8585, q = 0.519): c equal 5.40 %, unequal 2.13 %, d = +3.27 (SE
0.38). Level w = 0.75 (0.9146, q = 0.378): 5.91 % against 2.62 %, d = +3.30 (SE 0.53). At
cap 8 × 10⁸ (amendment above): 4.88 % against 2.54 %, d = +2.34 (SE 0.51), also *lower*;
all three unequal points converged at that cap (pair 80 % at 2 × 10⁸). Descriptive: in the
unequal arm the precise speculator holds back more than the noisy one (3.73 / 0.53,
3.47 / 1.76, 3.58 / 1.51 %); the unequal arm barely moves with the cap (2.62 → 2.54 %).
My prediction (lower at both levels) is confirmed. Results in
`reference_results/matched_correlation`.

**5 December 2026 — my verdict.** My prediction is confirmed: at the same correlation,
coordination is lower with unequal precision, at both levels and at the longer cap.
*My explanation:* the speculator with the noisier signal coordinates much less. If one sees
the value less precisely, the two act differently.
*Claude's explanation (hypothesis, unverified):* this experiment tests the level, not the
reason. The correlation is matched, so the two signals differ by the same amount in both
setups; what differs is that in the unequal setup one speculator is always right. The
noisy one already trades cautiously when learning alone (0.94–0.96 of the competitive
amount) and barely changes in the pair. The precise one trades almost fully alone
(0.98–0.99) and in the pair comes down to nearly the noisy one's level (0.94–0.95).
Coordination in the unequal pair looks like the precise speculator adjusting to the
cautious one, not both holding back together.

---

# Pre-registration 13: could a rational deviator gain? (Q-loss)

Written on 16 November 2026, **before** any Q-loss is computed on the saved sessions (only
smoke data and synthetic tables have been used). Design and rules by Claude; the prediction
is Renat Shyhin's own. Applied by `scripts/19_qloss.py` to `results/qloss_data`, output
`results/qloss`.

**Status: mostly confirmation.** The shock tests (pre-registrations 4, 7, 9) already found
punishment at exact information and none under shared noise; this analysis asks the same
question with a different instrument. The size of the pair part is not known in advance.

## Why

A jury will ask whether the restraint is collusion at all or just a learning error. Calvano,
Calzolari, Denicolò & Pastorello (2020, AER) answer this for their market by computing
each agent's best response to the rival's learned strategy and the profit it forgoes
("Q-loss"). This analysis carries their method to the DGJ market with noisy and shared
signals; new here are the setting and the split into a single-agent part (lone learner)
and a pair part.

## Data and model

Seeds 1–20 of exact information, independent noise (w = 0) and fully shared noise (w = 1)
at σᵤ = 0.1, pair and lone learner, saved before this pre-registration and checked against
the saved means (`results/qloss_data/check.json`, all six match). For each session and
learning speculator, with the rival's learned (or fixed) strategy and the final pricing
rule frozen, the deviator's problem is solved exactly on its own state (price bin, last
value, own signal; 1,332 states, 13 actions); this is exact because both speculators share
the price bin and the last value under variant A (`lab/qloss.py`). All quantities are
weighted by how often the learned play visits each state and expressed relative to the
learned policy's value:

- **G** — Q-loss: gain of the dynamic best response.
- **Mₛ** — one-period gain of the myopic best action (immediate profit only).
- **M_d** — dynamic gain of playing that myopic action in every state, future included.
- **Deterrence** D = Mₛ − M_d: the part of the immediate gain that the rival's (and the
  market's) reaction takes back.

Pair values are the mean of the two speculators per session; pair and lone learner are
compared by seed (paired SE).

## Validity conditions (checked before any verdict)

1. The solver reproduces Renat's hand-solved two-state example (`tests/test_qloss.py`).
2. Model and a 10⁶-period simulation of the same policies agree: the simulated gain lies
   within 4 SE of the model's in at least 95 % of session × speculator cases.
If either fails, the verdict is *not computed* and the cause is reported.

## Decision rules (per profile: exact, w = 0, w = 1)

- **B1 — pair part of the forgone gain.** P = G(pair) − G(lone), paired SE. *Extra gain in
  the pair* if P > max(0.01, 2 SE); *no extra gain* if |P| < max(0.01, 2 SE); *less gain in
  the pair* otherwise.
- **B2 — deterrence in the pair.** D(pair) − D(lone), paired SE. *Deterrence* if
  > max(0.005, 2 SE), otherwise *no deterrence*.
- **Gate.** Exact information is the positive control (punishment found in the shock
  tests): B2 must give *deterrence* there. If not, B2 at w = 0 and w = 1 is *not
  informative*.
- **B3 — main (w = 1).** If the gate passes: *no deterrence* at w = 1 → *the shared-noise
  coordination is not protected by a reaction to deviations*; *deterrence* → *a reaction
  protects it, which the shock test missed*.

**Descriptive, no rule:** G − Mₛ (how much the best response gains by steering the rival
through the shared state); converged sessions only; share of states where the best
response differs from the learned policy; the old static deviation gain as a cross-check;
the market maker learning during the deviation (`--robustness`), against the
10,000-period window.

## My prediction (date and time, own words)

> *(to be written by Renat before the analysis)*

## Amendments

---

# Pre-registration 14: small gap check (why the baseline stays below the paper's)

Written on 16 November 2026, **before** any run of this check. The ranked candidate list was
written by Claude (`private/reports/2026-11-16 DGJ gap candidates.md`); Renat picks the
candidate; the rule is the project's existing scale (pre-registrations 6 B and 8 P).

**Status: open.** No run so far has varied the chosen detail at the paper's sizes.

## Why

At the paper's sizes the baseline gives Δ = 0.42 (pre-registration 8, part P) against the
paper's ≈ 0.75 (p. 30). The paper's stated profit, ≈ 54 per speculator (p. 39), lies above
part P's 51.5 on the same normalisation, so the gap is in what the agents learn, not in the
formula for Δ. A line-by-line comparison with the main text found no coding error; the
candidates are details the text leaves open or allows two ways.

## Candidate (Renat's pick, date and time)

> *(to be filled in by Renat: which candidate, and his prediction in his own words)*

## Design

Part P's settings (paper's sizes: 10 value levels, 15 actions, 31 price bins, action grid
between the benchmarks, convergence = greedy strategies unchanged for 10⁶ periods, cap 10¹⁰,
price grid per lagged value), σᵤ = 0.1, exact equal information, pair, **seeds 1–12**,
changing only the chosen detail. Part P's baseline is rerun with the same seeds to get
per-session values; it must reproduce the saved mean (Δ = 0.423) exactly, and any mismatch
is reported. Comparisons are paired by seed.

## Decision rule

**G1.** With ΔG = Δ(candidate) − Δ(part P), paired SE: *reproduced* if Δ(candidate) ≥ 0.65
and ΔG > 2 SE; *partly* if Δ(candidate) ≥ 0.50 and ΔG > 2 SE; otherwise *not reproduced*.
Descriptive: ΔG with its SE in every case (*moves Δ* if > 2 SE even when the level stays
below 0.50), converged share and learning length.

A second candidate is run only if the first finishes within the same night and time is left
before the freeze; it gets the same rule. If the authors reply first with the cause, their
answer replaces the list.

## Amendments
