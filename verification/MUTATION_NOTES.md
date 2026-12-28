# Mutation Testing Harness

Two harnesses verify that assertions in `verification/` fail when closed forms or numerical gates are perturbed:

1. **`mutation_test.py`** — applies hand-written mutations of key formulas and checks that each makes an assertion fail. It works on temporary copies, requires every script to pass unmodified first, and treats a missing or ambiguous target, a timeout, or any error other than an `AssertionError` as a failure. `verify.py` runs `mutation_test.py --check` to confirm that every target still exists.
2. **`mutation_auto.py`** — generates deterministic AST mutations per file (ten per script by default) and records results in `data/mutation_auto_summary.json` keyed by file SHA-256 hash.

## Usage

Run from the repository root:

```bash
python3 verification/mutation_test.py -j 4             # all hand-written mutants (~2 min)
python3 verification/mutation_test.py --check          # only check the targets
python3 verification/mutation_auto.py                  # run across target scripts
python3 verification/mutation_auto.py --report         # print ledger summary
python3 verification/mutation_auto.py <script.py>      # run on a single script
```

Use `--offset` and `--count` on `mutation_auto.py` to split slow scripts (`two_param_scan.py`, `covariant_bc.py`) across invocations without changing the deterministic mutant set. Any edit to a target script invalidates its hash in the ledger (`STALE`) until that script is re-run.
