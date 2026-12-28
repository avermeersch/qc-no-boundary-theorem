# Verification Suite

Standalone assertion scripts (`numpy`, `sympy`, `mpmath`) verifying the analytical derivations, asymptotics, parameter scans, and numerical claims of `paper/companion.tex`.

Run the suite from the **repository root**:

```bash
python3 verify.py --list      # list all scripts, speeds, and [live] vs [reads data/] tags
python3 verify.py --quick     # run the fast subset (~1 min)
python3 verify.py -j 4        # run the full suite + claim-map check
```

For the complete mapping between equations/sections of `paper/companion.tex` and the scripts in this directory, see the auto-generated **Claim-to-test map** in the top-level [`README.md`](../README.md) (maintained by `claimmap.py` against `paper/companion.aux`).

## Mutation testing

Two optional harnesses test that the suite's assertions actively catch perturbations to the underlying formulas:

* `mutation_test.py` — deterministic hand-crafted mutations of key closed-form expressions.
* `mutation_auto.py` — AST-generated mutations across the core verification scripts (see [`MUTATION_NOTES.md`](MUTATION_NOTES.md) for usage).
