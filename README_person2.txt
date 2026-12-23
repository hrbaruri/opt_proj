PERSON 2 - RANDOMIZED ENTROPIC MIRROR DESCENT
=============================================

Deliverables
------------
person2_slides.pdf                 Compiled 12-slide Beamer presentation
person2_slides.tex                 Editable Beamer source (Madrid / HSE blue theme)
person2_algorithms.py              Full-gradient and sampled-column entropy MD routines
person2_experiments.py              Reproducible column-read and wall-clock comparison
person2_experiment_results.json     Full benchmark settings, curves, and timing repetitions
person2_experiment_summary.csv      Final median gaps by dimension/support/method
person2_experiment_curves.csv       Median and quartile gaps at each read checkpoint
person2_tuned_stepsizes.csv         Pilot-selected step sizes
person2_validation.json             Independent estimator/covariance validation
validate_person2.py                 Reproduces the estimator validation
test_person2.py                    Unit tests (8 tests)
*.png                               Figures used in the presentation and covariance check

Reproduce
---------
1. Install Python dependencies: numpy, matplotlib, pytest, threadpoolctl.
2. Run tests:
       pytest -q test_person2.py
3. Reproduce the oracle validation:
       python validate_person2.py
4. Reproduce the performance comparison and plots:
       python person2_experiments.py
5. Compile the slides twice (to settle references/page numbers):
       pdflatex person2_slides.tex
       pdflatex person2_slides.tex
   Keep all PNG figures in the same directory as person2_slides.tex.

Experiment definition
---------------------
A = Q diag(lambda) Q^T is SPD with eigenvalues geometrically spaced from 1 to 20.
The target x_star is a simplex vector with support s, and b = A x_star. Therefore
x_star is the exact minimizer and the objective gap is computed exactly as
0.5 * (x - x_star)^T A (x - x_star).

Dimensions: d in {50, 100, 200}.
Supports: s = max(5, floor(0.1*d)) and s = d.
Methods: full gradient (d column reads/update), one sampled column (1 read/update),
         and minibatch size 8 (8 reads/update, sampling with replacement).
Read checkpoints: 1,000; 2,000; 5,000; 10,000.
Step sizes are selected per setting/method on a separate pilot instance from
{0.08, 0.12, 0.16, 0.20}. Reported objective gaps are medians over 3 held-out
problem instances. Wall-clock numbers are medians over 5 repeats at d=200,s=20,
for 10,000 column reads and one BLAS thread.

Important scope limitation
--------------------------
The group's shared problem generator was not included among the files supplied
for this task. The performance experiments therefore use the controlled
synthetic generator described above. The slides explicitly label this. Before
making a final project-wide claim, replace make_quadratic() with the shared
generator and rerun the benchmark so Persons 1-3 compare on identical instances.

Interpretation
--------------
The column-read metric counts only columns used by the gradient oracle. It does
not count the O(d) exponentiated-gradient update or categorical-sampling/Python
overhead. In this run, randomized methods improve objective gap per column read,
but the full-gradient method is faster in measured wall-clock time. Timing is
implementation- and hardware-dependent, not a universal complexity result.

Implementation note
-------------------
The stochastic routine validates the full input matrix once before the loop.
The previous version revalidated matrix symmetry/finiteness at every sample,
which would cause a full-matrix scan and defeat the intended one-column oracle.
The revised loop avoids that repeated scan. A matching full-gradient routine is
also included and reports d column reads per iteration.
