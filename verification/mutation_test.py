#!/usr/bin/env python3
"""Mutation test for the verification suite.

Changes one expression at a time in a verification script to a known-incorrect
one and checks that an assertion fails.

  python3 verification/mutation_test.py           # run every mutant
  python3 verification/mutation_test.py -j 4      # four at a time
  python3 verification/mutation_test.py --check   # only check the targets (fast)

RULES
  * Every target text must occur exactly once in its script.  A missing or
    ambiguous target is a failure: such a mutant tests nothing.
  * Every script must pass unmodified before its mutants count.
  * A mutant is caught only by an AssertionError.  Any other error means the
    mutant itself is broken, and is a failure; so is a timeout.

Each run uses its own temporary copy of verification/, results/ and data/. The
scripts in the repository are never modified.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# (file, original fragment, mutated fragment, label).  Where possible the
# computation is mutated rather than the value it is compared with.
MUTATIONS = [
    ('lambda_ensemble.py', 'dgy - 6*(1 - 2*r)', 'dgy + 6*(1 - 2*r)',
     "sign of g_bdy'"),
    ('lambda_ensemble.py', '(1 - 2*r)**2 * (4*r + 1)/r**2',
     '(1 - 2*r)**2 * (4*r + 2)/r**2', "coefficient of g_bulk'"),
    ('final_battery.py', 'Y=sp.diff((z-sp.I)**3/(1+z**2),z)',
     'Y=sp.diff((z-sp.I)**4/(1+z**2),z)', 'eq:closedform, mode function'),
    ('final_battery.py', 'f_lo=lambda r: 4*pi**2*(1-2*(1-r)**3)',
     'f_lo=lambda r: 4*pi**2*(1-3*(1-r)**3)', 'eq:envelope, cubic coefficient'),
    ('series_audit.py', '_pred = float(-8*pi**2*abs(w)**3)',
     '_pred = float(-8.1*pi**2*abs(w)**3)', 'Borel singularity t0, by 1.25%'),
    ('limits_check.py', 'ReF_V  = 4*pi**2*(1 - 2*w**3)',
     'ReF_V  = 4*pi**2*(1 - 2*w**2)', 'eq:envelope, power of 1-r'),
    ('indep_check.py', '_lnPsi - 32.8423', '_lnPsi - 32.9423', 'ln|Psi| from quadrature'),
    ('pert_derive.py', 'indicial = B**2*s*(s+1) + N**2*l*(l+2)',
     'indicial = B**2*s*(s+2) + N**2*l*(l+2)', 'indicial equation'),
    ('bc_scheme_check.py', '_ci > 1e-3', '_ci < 1e-3',
     'complex Robin data break antisymmetry'),
    ('covariant_bc.py', "abs(fl - 0.5) < 1e-12, 'flip moved at g",
     "abs(fl - 0.4) < 1e-12, 'flip moved at g", 'location of the flip'),
    ('closed_form_modes.py', 'lam = 4*N*N*L2/(rtD*rtD)', 'lam = 2*N*N*L2/(rtD*rtD)',
     'eq:generalzsol, nu^2'),
    ('closed_form_modes.py', 'r1 = r0*cmath.exp((lp + lm)/2)', 'r1 = cmath.sqrt(1 + s1*s1)',
     'eq:generalzsol, branch of the root'),
    ('closed_form_modes.py', 'bdy = 2*PI**4*c0.real**4', 'bdy = 2*PI**4*c0.real**3',
     'boundary-term identity, boundary term'),
    ('large_l_zeros.py', '2 * pi**2 * u**2 * (3 * r + 2 * u)',
     '2 * pi**2 * u**2 * (3 * r - 2 * u)', 'eq:largelexcess, sign of 2u in excess limit'),
]


def target_problems():
    """Mutants whose target text does not occur exactly once."""
    bad = []
    for fname, old, _, label in MUTATIONS:
        n = open(os.path.join(HERE, fname), encoding='utf-8').read().count(old)
        if n != 1:
            bad.append('%s (%s): target occurs %d times: %s' % (fname, label, n, old))
    return bad


def run(fname, mutation=None, timeout=900):
    """Run a script in a temporary copy.  Returns (outcome, last line of stderr)
    with outcome 'pass', 'assertion', 'error' or 'timeout'."""
    with tempfile.TemporaryDirectory(prefix='mutation_') as tmp:
        for sub in ('verification', 'results', 'data'):
            shutil.copytree(os.path.join(ROOT, sub), os.path.join(tmp, sub),
                            ignore=shutil.ignore_patterns('__pycache__'))
        path = os.path.join(tmp, 'verification', fname)
        if mutation:
            old, new = mutation
            src = open(path, encoding='utf-8').read()
            assert src.count(old) == 1, 'target changed during the run: %s' % old
            open(path, 'w', encoding='utf-8').write(src.replace(old, new))
        try:
            p = subprocess.run([sys.executable, path], capture_output=True, text=True,
                               timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return 'timeout', ''
    if p.returncode == 0:
        return 'pass', ''
    # the exception line is the last unindented line of the traceback
    lines = [ln for ln in p.stderr.splitlines() if ln and not ln[0].isspace()]
    exc = next((ln for ln in reversed(lines) if ln.startswith('AssertionError')), None)
    return ('assertion', exc) if exc else ('error', lines[-1] if lines else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true',
                    help='only check that every target occurs exactly once')
    ap.add_argument('-j', '--jobs', type=int, default=1, metavar='N')
    args = ap.parse_args()

    bad = target_problems()
    if bad:
        print('MUTANTS WITHOUT A UNIQUE TARGET (update MUTATIONS):')
        print('\n'.join('  ' + b for b in bad))
        return 1
    print('All %d mutation targets occur exactly once.' % len(MUTATIONS))
    if args.check:
        return 0

    files = list(dict.fromkeys(m[0] for m in MUTATIONS))
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        base = dict(zip(files, ex.map(run, files)))
        res = list(ex.map(lambda m: run(m[0], (m[1], m[2])), MUTATIONS))

    print('\n%-23s %s' % ('script', 'unmodified'))
    for f in files:
        print('%-23s %s' % (f, 'passes' if base[f][0] == 'pass' else '*** %s *** %s' % base[f]))
    print('\n%-23s %-38s %s' % ('script', 'mutant', 'result'))
    caught = 0
    for (f, _, _, label), (outcome, msg) in zip(MUTATIONS, res):
        ok = outcome == 'assertion' and base[f][0] == 'pass'
        caught += ok
        text = {'assertion': 'caught: ' + msg[len('AssertionError'):].lstrip(': ')[:90],
                'pass': '*** SURVIVED ***', 'timeout': '*** TIMEOUT ***',
                'error': '*** BROKEN MUTANT *** ' + msg}[outcome]
        print('%-23s %-38s %s' % (f, label, text))
    print('\ncaught %d / %d mutants' % (caught, len(MUTATIONS)))
    return 0 if caught == len(MUTATIONS) else 1


if __name__ == '__main__':
    sys.exit(main())
