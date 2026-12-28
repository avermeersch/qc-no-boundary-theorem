#!/usr/bin/env python3
"""Run the verification suite and report what passed.

Every script under verification/ is self-checking: it asserts its claims rather
than printing them for inspection, so a clean exit means the assertions held.
This runner executes them, times them, and exits non-zero if any fail. It is
the one command a reader needs in order to find out whether the repository
supports the paper.

    python3 verify.py                 # the whole suite, serially
    python3 verify.py -j 4            # four at a time, much faster
    python3 verify.py --quick         # skip the scripts that take minutes
    python3 verify.py --only airy     # just the ones whose name matches
    python3 verify.py --list          # what would run, and nothing else
    python3 verify.py --with-mutation # add the mutation harness (very slow)

Run it from the repository root. The scripts resolve data/ and each other
relative to the root, so running from elsewhere will read the wrong files.

The suite reads data/ and writes nothing, verifying after the run that no file
under data/ was modified. The scripts that regenerate data/ live under results/
and are listed in README.md under "Reproduction order".
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
VDIR = os.path.join(ROOT, 'verification')

# (script, what it establishes, slow?) with an optional fourth element giving
# the arguments it needs. thimble_zero_defence.py is the one that uses it: its
# full sweep takes hours and is not something a reader should be made to run, so
# the suite runs the self-contained part that carries the assertions.
# "slow" means it has taken more than about forty seconds in practice, and is
# what --quick drops. The times printed by a run are the authority; these flags
# only decide what --quick skips.
# Scripts whose assertions read committed outputs under data/ rather than
# recomputing everything from scratch.
READS_DATA = {
    'claims_check.py',
    'external_sources.py',
    'swept_zeros.py',
    'direct_one_loop.py',
}

SUITE: list[tuple] = [
    ('indep_check.py',             'S_eff re-derived from the action; independent quadrature', False),
    ('limits_check.py',            'Dirichlet and Neumann limits',                             False),
    ('claims_check.py',            'headline numerics against committed data',                 False),
    ('external_sources.py',        'sign and structural checks against published results',     False),
    ('pert_derive.py',             'mode-sector Frobenius exponents and the real reduction',   False),
    ('pert_eq26_final.py',         'closed form for the Hartle-Hawking spectrum',              False),
    ('dtl_normalization.py',       'the V_3 convention behind the tensor-action factor',        False),
    ('dtls_window_check.py',       'singular-geometry edge against DTLS Eq. (69)',             False),
    ('amn_shift_dictionary.py',    'dictionary to the AMN Robin parameter',                    False),
    ('amn_convention_map.py',      'the AMN parameter runs inversely to ours',                 False),
    ('lambda_ensemble.py',         'boundary action, weights, the fixed-width ensemble',        False),
    ('series_audit.py',            'the hbar-series generator, reimplemented',                 False),
    ('final_battery.py',           'precision escalation and the third-order transition',       False),
    ('bc_scheme_check.py',         'which perturbation data preserve the antisymmetry',         True),
    ('covariant_bc.py',            'covariantly tied data keep the threshold at half',          True),
    ('two_param_scan.py',          'both Robin axes; the all-mode threshold',                   True),
    ('scalar_sector.py',           'scalar equals tensor harmonic problem; the threshold',      True),
    ('unique_crossing.py',         'the r=1/2 sign change is the only one; conjugate points',   False),
    ('closed_form_modes.py',       'closed-form mode functions on and off the saddle; the boundary-term identity', False),
    ('large_l_asymptotics.py',     'the midpoint value and the displacement law',               True),
    ('determinant_in_lapse.py',    'the determinant branch locus in the lapse plane',           True),
    ('determinant_zero_census.py', 'where determinant zeros cross the contour',                 True),
    ('thimble_zero_defence.py',    'the zeros against the Lefschetz contour; the r=1/2 collision', True,
     ['--mechanism-only']),
    ('pl_flow_general.py',         'intersection numbers at general alpha',                     True),
    ('general_alpha.py',           'the general-alpha family; no fixed saddle off a^2=1',       True),
    ('two_sided_robin.py',         'Robin data at both boundaries; the saturation statement',   True),
    ('interference_window.py',     'the two-saddle interval and the universal Airy argument',   True),
    ('interference_quadrature.py', 'the interval is the oscillatory side of the uniform law',   True),
    ('endpoint_regime.py',         'the zero-lapse endpoint and the exact upper edge',          True),
    ('exact_wavefunction.py',      'the closed-form wave function against quadrature, with phase', True),
    ('weight_normalization.py',    'the normalized exponent; what the sign of the weight depends on', False),
    ('lambda_dependence.py',       'd ln|Psi|/d Lambda = Im V_4 and sign c_l = sign u for a <= 1 (plus a > 1 boundary)', False),
    ('perturbation_data_general_a.py', 'Robin data for the modes at general a; the family at large width', False),
    ('full_line_amplitude.py',     'the full-line integral is Ai x Ai; dictionary to AMN Eq. (106)', True),
    ('mode_determinant_scan.py',   'zeros of the mode determinant on the two-parameter family; eq:GYscaling', True),
    ('stable_side_scan.py',        'no return to instability at u < 0; the image saddle of the full line', True),
    ('swept_zeros.py',             'determinant zeros crossed by the contour deformation, from the sweep output', False),
    ('direct_one_loop.py',         'the one-loop lapse integral evaluated directly for the quadrupole; tab:direct', False),
    ('large_l_zeros.py',           'asymptotic high-multipole obstruction and exact excess limit 2 pi^2 u^2(3r+2u)', False),
    ('initial_state_criterion.py', 'arbitrary data for the modes: the sign of u decides the high multipoles', True),
    ('vacuum_state_modes.py',      'the conformal vacuum for the modes: one threshold per harmonic, u_* > 0', True),
]

# Not a claim about physics: checks that README's claim map still matches the
# paper's labels. Hand-maintained equation numbers drifted twice, so this is
# guarded too.
DOCS = ('claimmap.py', '--check', "README's claim map matches the paper's labels")

# Read-only modes that produce the paper's TABLES but are off by default
# because they take minutes. --deep adds them; they write nothing.
DEEP = [
    ('scalar_sector.py',           'the supremum-of-crossings table', True, ['--scan']),
    ('interference_quadrature.py', 'the oscillation and its measured period', True, ['--scan']),
    ('determinant_zero_census.py', 'the K-stability gate on the census', True, ['--gate']),
]

MUTATION = [
    ('mutation_test.py',  'hand-written mutants of the assertions', True),
    ('mutation_auto.py',  'AST-generated mutants; use --report for the ledger', True),
]


def run_one(script: str, timeout: int,
            extra: list[str] | None = None) -> tuple[str, bool, float, str]:
    path = os.path.join(VDIR, script)
    label = script + (' ' + ' '.join(extra) if extra else '')
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, path] + (extra or []), cwd=ROOT, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = p.stdout.decode('utf-8', 'replace')
        return label, p.returncode == 0, time.time() - t0, out
    except subprocess.TimeoutExpired:
        return label, False, time.time() - t0, 'TIMEOUT after %ds\n' % timeout
    except Exception as exc:                                   # pragma: no cover
        return label, False, time.time() - t0, 'runner error: %r\n' % (exc,)


def main() -> int:
    ap = argparse.ArgumentParser(description='Run the verification suite.')
    ap.add_argument('--quick', action='store_true',
                    help='skip the scripts that take minutes')
    ap.add_argument('--only', metavar='TEXT',
                    help='run only scripts whose name contains TEXT')
    ap.add_argument('--list', action='store_true',
                    help='list what would run, then stop')
    ap.add_argument('--deep', action='store_true',
                    help="also run the read-only scan modes that produce the "
                         "paper's tables; needed for audit_numbers.py to anchor "
                         'those table entries')
    ap.add_argument('--with-mutation', action='store_true',
                    help='also run the mutation harness (adds a long time)')
    ap.add_argument('-j', '--jobs', type=int, default=1, metavar='N',
                    help='run N scripts at a time (default 1; the work is '
                         'CPU-bound, so N up to the core count helps)')
    ap.add_argument('--capture', metavar='FILE',
                    help='append all script output to FILE, for '
                         'audit_numbers.py --outputs FILE')
    ap.add_argument('--timeout', type=int, default=900, metavar='SEC',
                    help='per-script timeout in seconds (default 900)')
    args = ap.parse_args()

    plan = [tuple(row) + (None,) * (4 - len(row)) for row in SUITE]
    if args.deep:
        plan += DEEP
    if args.with_mutation:
        plan += [tuple(row) + (None,) * (4 - len(row)) for row in MUTATION]
    if args.quick:
        plan = [r for r in plan if not r[2]]
    if args.only:
        plan = [r for r in plan if args.only.lower() in r[0].lower()]

    missing = [s for s, _, _, _ in plan if not os.path.exists(os.path.join(VDIR, s))]
    if missing:
        print('These scripts are listed in verify.py but not present: %s'
              % ', '.join(missing))
        print('Either they were moved and verify.py was not updated, or the '
              'checkout is incomplete.')
        return 2
    if not plan:
        print('Nothing selected.')
        return 2

    width = max(len(s) + (1 + len(' '.join(e)) if e else 0) for s, _, _, e in plan)
    if args.list:
        print('%d script(s) would run:\n' % len(plan))
        for s, what, slow, e in plan:
            src_tag = 'reads data/' if s in READS_DATA else 'live'
            print('  %-*s  [%-11s] %s%s' % (width, s + (' ' + ' '.join(e) if e else ''),
                                            src_tag, what, '   [slow]' if slow else ''))
        return 0

    print('Verification suite: %d script(s), %s, timeout %ds each.'
          % (len(plan), 'serial' if args.jobs <= 1 else '%d at a time' % args.jobs,
             args.timeout))
    print('Run from %s\n' % ROOT)

    def snapshot_data() -> dict[str, bytes]:
        snap: dict[str, bytes] = {}
        ddir = os.path.join(ROOT, 'data')
        for dirpath, _, names in os.walk(ddir):
            for n in sorted(names):
                fp = os.path.join(dirpath, n)
                rel = os.path.relpath(fp, ROOT)
                snap[rel] = hashlib.sha256(open(fp, 'rb').read()).digest()
        return snap

    data_before = snapshot_data()
    results = []
    if args.jobs <= 1:
        for s, what, _, e in plan:
            src_tag = 'reads data/' if s in READS_DATA else 'live'
            print('  %-*s [%-11s] ... ' % (width, s + (' ' + ' '.join(e) if e else ''), src_tag),
                  end='', flush=True)
            name, ok, secs, out = run_one(s, args.timeout, e)
            print('%-6s %6.1fs' % ('PASS' if ok else 'FAIL', secs))
            results.append((name, ok, secs, out, what))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(run_one, s, args.timeout, e): (s, what)
                    for s, what, _, e in plan}
            for fut, (s, what) in futs.items():
                name, ok, secs, out = fut.result()
                src_tag = 'reads data/' if s in READS_DATA else 'live'
                print('  %-*s [%-11s] %-6s %6.1fs' % (width, name, src_tag, 'PASS' if ok else 'FAIL', secs))
                results.append((name, ok, secs, out, what))

    # documentation consistency, unless a filter excluded everything else
    if not args.only:
        script, flag, what = DOCS
        aux_path = os.path.join(ROOT, 'paper', 'companion.aux')
        if not os.path.exists(aux_path):
            print('  %-*s references only (no paper/companion.aux; build the paper for the claim map)'
                  % (width, script))
            flag = '--refs'
        print('  %-*s ... ' % (width, script), end='', flush=True)
        t0 = time.time()
        pr = subprocess.run([sys.executable, os.path.join(ROOT, script), flag],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ok = pr.returncode == 0
        print('%-6s %6.1fs' % ('PASS' if ok else 'FAIL', time.time() - t0))
        results.append((script, ok, time.time() - t0,
                        pr.stdout.decode('utf-8', 'replace'), what))

        # a rewrite of a script must not leave a hand-written mutant without a target
        t0 = time.time()
        pr = subprocess.run([sys.executable, os.path.join(VDIR, 'mutation_test.py'), '--check'],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ok = pr.returncode == 0
        print('  %-*s %-6s %6.1fs' % (width, 'mutation_test.py --check', 'PASS' if ok else 'FAIL',
                                      time.time() - t0))
        results.append(('mutation_test.py --check', ok, time.time() - t0,
                        pr.stdout.decode('utf-8', 'replace'), 'every mutant has a unique target'))

    if args.capture:
        with open(args.capture, 'w', encoding='utf-8') as fh:
            for name, ok, secs, out, what in results:
                fh.write('\n===== %s  (%s, %.1fs)  %s =====\n'
                         % (name, 'PASS' if ok else 'FAIL', secs, what))
                fh.write(out)
        print('\nOutput of every script written to %s' % args.capture)

    # A checker must not modify what it checks.
    if not args.only:
        data_after = snapshot_data()
        changed = sorted(set(data_before) ^ set(data_after) |
                         {k for k in data_before if k in data_after and data_before[k] != data_after[k]})
        ok = not changed
        print('  %-*s %-6s' % (width, 'data/ left unmodified', 'PASS' if ok else 'FAIL'))
        results.append(('data/ left unmodified', ok, 0.0,
                        'The suite modified files under data/:\n  ' + '\n  '.join(changed)
                        if changed else '',
                        'the suite must not rewrite what it reads'))

    failed = [r for r in results if not r[1]]
    total = sum(r[2] for r in results)

    if failed:
        print('\n' + '=' * 74)
        print('FAILURES')
        print('=' * 74)
        for name, _, _, out, what in failed:
            print('\n--- %s   (%s)' % (name, what))
            tail = [ln for ln in out.rstrip().split('\n') if ln.strip()][-18:]
            for ln in tail:
                print('    %s' % ln)

    print('\n' + '=' * 74)
    print('%d passed, %d failed, %.0fs total%s'
          % (len(results) - len(failed), len(failed), total,
             ' of wall clock' if args.jobs <= 1 else ' of script time'))
    print('=' * 74)
    if failed:
        print('A failure means a claim in the paper is not supported by the '
              'repository, not that\nthe tree is broken. The claim-to-test map '
              'in README.md says which claim each\nscript guards.')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
