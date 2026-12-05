# Discount test

Rules: PREREGISTRATION.md, pre-registration 11. c = collusive part (% of best response), seeds 1–20; Δc = c(ρ′) − c(0.95), paired SE by seed; old ± = formula of 15_shared_noise.py.

- **Channel (ρ = 0, main):** test not informative  (gate: exact information σᵤ = 0.1 must fall)
- Channel (ρ = 0.5, secondary): test not informative

| profile | ρ | c | SE | old ± | Δc | SE | label |
|---|---:|---:|---:|---:|---:|---:|---|
| exact | 0.95 | +12.39 | 0.31 | 0.29 | – | – | reference |
| exact | 0 | +14.33 | 0.11 | 0.08 | +1.94 | 0.34 | rises |
| exact | 0.5 | +12.65 | 0.30 | 0.24 | +0.26 | 0.39 | unchanged |
| w0 | 0.95 | +3.32 | 0.29 | 0.30 | – | – | reference |
| w0 | 0 | +3.07 | 0.21 | 0.21 | -0.26 | 0.36 | unchanged |
| w0 | 0.5 | +2.00 | 0.30 | 0.25 | -1.32 | 0.39 | in between |
| w1 | 0.95 | +9.69 | 0.27 | 0.22 | – | – | reference |
| w1 | 0 | +9.72 | 0.16 | 0.18 | +0.03 | 0.25 | unchanged |
| w1 | 0.5 | +8.35 | 0.25 | 0.26 | -1.34 | 0.34 | in between |
| exact100 | 0.95 | +11.14 | 0.16 | 0.14 | – | – | reference |
| exact100 | 0 | +12.79 | 0.09 | 0.09 | +1.64 | 0.19 | rises |
| exact100 | 0.5 | +10.45 | 0.14 | 0.12 | -0.69 | 0.25 | unchanged |

## Reference check (ρ = 0.95 rerun against saved means, atol 1e-09)

- exact pair: match (max |diff| 0.00e+00)
- exact only0: match (max |diff| 0.00e+00)
- w0 pair: match (max |diff| 0.00e+00)
- w0 only0: match (max |diff| 0.00e+00)
- w1 pair: match (max |diff| 0.00e+00)
- w1 only0: match (max |diff| 0.00e+00)
- exact100 pair: match (max |diff| 0.00e+00)
- exact100 only0: match (max |diff| 0.00e+00)

## Convergence per point

| point | converged | mean learning periods |
|---|---:|---:|
| exact ρ=0.95 pair | 100% | 1.29e+08 |
| exact ρ=0.95 only0 | 100% | 1.1e+08 |
| w0 ρ=0.95 pair | 45% | 1.88e+08 |
| w0 ρ=0.95 only0 | 0% | 2e+08 |
| w1 ρ=0.95 pair | 55% | 1.92e+08 |
| w1 ρ=0.95 only0 | 50% | 1.91e+08 |
| exact100 ρ=0.95 pair | 0% | 2e+08 |
| exact100 ρ=0.95 only0 | 0% | 2e+08 |
| exact ρ=0 pair | 100% | 7.63e+07 |
| exact ρ=0 only0 | 100% | 5.54e+07 |
| w0 ρ=0 pair | 0% | 2e+08 |
| w0 ρ=0 only0 | 20% | 1.97e+08 |
| w1 ρ=0 pair | 100% | 1.6e+08 |
| w1 ρ=0 only0 | 100% | 1.37e+08 |
| exact100 ρ=0 pair | 0% | 2e+08 |
| exact100 ρ=0 only0 | 0% | 2e+08 |
| exact ρ=0.5 pair | 100% | 1.71e+08 |
| exact ρ=0.5 only0 | 100% | 1.28e+08 |
| w0 ρ=0.5 pair | 0% | 2e+08 |
| w0 ρ=0.5 only0 | 0% | 2e+08 |
| w1 ρ=0.5 pair | 80% | 1.8e+08 |
| w1 ρ=0.5 only0 | 100% | 1.62e+08 |
| exact100 ρ=0.5 pair | 5% | 1.99e+08 |
| exact100 ρ=0.5 only0 | 0% | 2e+08 |
