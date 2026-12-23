# Person 3 — Frank–Wolfe, Shared Benchmark & Cost-Model Comparison

Topic 2: *Randomized Mirror Descent vs. Full-Gradient Methods on the Simplex Quadratic*  
Modern Algorithmical Optimization, HSE University (Dec 2026)  
Author: Vsevolod Karimov (Person 3)

## Deliverables

- `person3_slides.pdf` — 5-slide 16:9 presentation covering the shared problem generator, 3-step Frank–Wolfe on the simplex, column-read scaling across dimension and sparsity, column reads vs. wall-clock time reversal, and the project-wide takeaway.
- `project_report.pdf` — 3-page consolidated team report (all three methods, unified cost model, charts, summary table, and references).
- `benchmark.py` — standalone script reproducing the unified benchmark across Projected Nesterov, full Entropic MD, Randomized MD (`m = 1` and `m = 8`), standard Frank–Wolfe (`2/(k+2)` and exact 1D line search), and 1-column incremental Frank–Wolfe.
- `problems.py`, `frank_wolfe.py` — modular shared problem generator and simplex Frank–Wolfe solver.
- `final_summary.json` — median objective gaps and NumPy wall-clock times across 3 seeds.
- `deck_plot1_grid.png`, `deck_plot2_reversal.png`, `plot3_dim_crossover.png` — figures used in the slides and report.

## Reproduce

```bash
pip install numpy matplotlib
python3 benchmark.py
```

## Main Findings (`d = 500`, sparse `s = 25`, `kappa = 20`, 30 full-pass equivalents)

1. **Low column-read budget (up to 10 passes):** Randomized MD (`m = 1, 8`) outperforms full Entropic MD and standard full-`Ax` Frank–Wolfe by 1–2 orders of magnitude, and the advantage grows with dimension `d`.
2. **Higher budget / high accuracy (past 5–7 passes):** Projected Nesterov overtakes stochastic sampling and drops rapidly toward machine precision, while Randomized MD hits a noise floor.
3. **Quadratic 1-column Frank–Wolfe:** Maintaining `Ax_{k+1} = (1 - gamma_k) Ax_k + gamma_k A_{:,j}` lowers Frank–Wolfe's cost to 1 column read per step with zero stochastic noise.
4. **Wall-clock reversal in NumPy:** Under CPU NumPy wall-clock time, vectorized full-`Ax` Projected Nesterov (`~18 ms`) is much faster than 15,000 single-column Python iterations of Randomized MD (`~3.0 s`). Minibatching (`m = 8`) reduces Randomized MD runtime by about `4x` (`~740 ms`).
