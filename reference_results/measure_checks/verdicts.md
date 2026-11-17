# Measure checks

Rules: PREREGISTRATION.md, pre-registration 10. σᵤ = 0.1, noise 0.5 each, seeds 21–40. c = collusive part (% of best response); SE = session level (paired by seed); old ± = formula of 15_shared_noise.py (speculators treated as independent).

- **R1 (slope of c on w):** rises — slope +6.18 per unit w, bootstrap SE 0.47
- **R2 (c(1) − c(0)):** higher at w = 1 — +6.78, SE 0.51 (old ± 0.35)
- **R2 direct (c_direct(1) − c_direct(0)):** higher at w = 1 — +5.94, SE 0.41 (old ± 0.41)
- **C1 (cap 8×10⁸ vs 2×10⁸, w = 0.75):** cap-sensitive — Δc -1.03, SE 0.45 (old ± 0.49); converged pair 0% → 100%, lone learner 0% → 100%

| w | c | SE | old ± | direct | SE | old ± | pair term | SE | old ± | lone term | SE | old ± | conv pair | conv alone |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +3.02 | 0.31 | 0.25 | +2.65 | 0.32 | 0.33 | 0.9064 | 0.0020 | 0.0015 | 0.9365 | 0.0020 | 0.0020 | 50% | 0% |
| 0.25 | +4.03 | 0.25 | 0.23 | – | – | – | 0.8937 | 0.0026 | 0.0020 | 0.9339 | 0.0012 | 0.0012 | 50% | 0% |
| 0.5 | +5.40 | 0.32 | 0.24 | – | – | – | 0.8779 | 0.0020 | 0.0016 | 0.9319 | 0.0018 | 0.0018 | 5% | 0% |
| 0.75 | +5.91 | 0.35 | 0.38 | – | – | – | 0.8653 | 0.0037 | 0.0028 | 0.9245 | 0.0026 | 0.0026 | 0% | 0% |
| 1 | +9.80 | 0.28 | 0.24 | +8.59 | 0.22 | 0.25 | 0.8105 | 0.0014 | 0.0011 | 0.9084 | 0.0022 | 0.0022 | 60% | 45% |
