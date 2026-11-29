# Reproducing the four-mode circulation certificate

**Funding.** I personally funded this research for Null Limit Co.

**Contributions.** I directed the testing and review of the results reported in this paper.

**AI assistance.** I used ChatGPT (OpenAI), Claude (Anthropic), and Gemini (Google) to help develop and check the mathematical arguments and code, and to prepare the manuscript.

## Reproduce the paper

Extract the source archive. Open a terminal in the directory containing the checker files (`anc/` in the arXiv package). Keep all the Python files together. The commands use Python 3 and its standard library, with assertions enabled.

```sh
python -I -B check_d2_four_mode_exclusion.py
python -I -B oracle.py
python -I -B test_checker_controls.py
```

1. The four-mode checker imports the edge integration routines from `check_d2_three_mode_perturbation.py` and the numerical witness from `independent_matrix_witness.py`. A successful run reports 196 rational entry enclosures to `1e-7`, an inverse row-sum norm below 279 for the center matrix and below 280 for the true matrix, and passing perturbation endpoint tests. The witness independently evaluates all 196 entries by 48-point Gauss–Legendre quadrature on the same squares. The `1e-8` threshold checks floating-point agreement. The proof uses the rational enclosures.
2. The oracle computes a signed rational interval for the linear order-two entry on square 2 using Stokes' theorem. This checks orientation and division by the square's side length.
3. The controls exercise the clean matrix, deliberate corruptions, nonfinite comparisons and invalid tolerances. They also check that optimized invocations are refused. A successful suite exits with status zero.

## Related certificates

The three-mode integration file also runs as a standalone checker. The higher-dihedral checker uses `test_peak_sign.py` for interval arithmetic. To reproduce these earlier bounds, run the following in the same directory.

```sh
python -I -B check_d2_three_mode_perturbation.py
python -I -B check_higher_dihedral_bounds.py
```

The three certificate entry points refuse `-O` and `-OO` because optimization disables assertions.
