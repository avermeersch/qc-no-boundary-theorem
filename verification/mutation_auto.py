#!/usr/bin/env python3
"""Automatic AST-level mutation testing for the verification suite.

WHY THIS EXISTS, ALONGSIDE mutation_test.py
-------------------------------------------
mutation_test.py applies ten hand-written mutants.  That is weak evidence on
its own: the mutants were chosen by the same person who wrote the assertions,
knowing which errors the assertions were built to catch.  It also operates on
raw text, which once mutated a comment instead of the assertion it was aiming
at and reported a false negative.

This script mutates the ABSTRACT SYNTAX TREE instead.  Comments are not part
of the AST, so the collision failure cannot occur, and the mutants are
generated mechanically rather than chosen -- including kinds nobody thought
of.  The two scripts answer different questions and should be reported as
different claims:

    mutation_test.py : "caught N/N hand-written mutants"
    mutation_auto.py : "caught N/M automatically generated mutants"

MUTATION OPERATORS
------------------
  comparisons   <  <->  >     <= <->  >=     == <->  !=
  arithmetic    +  <->  -     *  <->  /
  unary minus   -x <->  x
  numeric       c  ->   c + 1,  c * 1.1,  -c

A mutant is KILLED if the owning script exits non-zero or stops printing
"ASSERTIONS PASSED".  A mutant that SURVIVES marks a line whose value no
assertion constrains.  Survivors are not automatically bugs: a mutated
numeric literal inside a print() is cosmetic and will survive legitimately.
The script therefore reports survivors with their source line so they can be
read, rather than reducing everything to a single score.

A control is run first: the file is parsed and unparsed WITHOUT mutation and
must still pass.  If that fails, the tool is broken and no result is
meaningful.

Results accumulate in data/mutation_auto_summary.json, so the figure quoted in
the paper is read off a real run rather than transcribed by hand.  --report
prints that aggregate and refuses to call it complete while any target file is
missing or only partly covered.

The mutant set for a file depends only on (SEED, filename), so a slow file can
be covered across several invocations with --offset without changing which
mutants are tested, and per-file runs compose into a suite total.

Usage:
    python3 verification/mutation_auto.py                 # whole suite
    python3 verification/mutation_auto.py covariant_bc.py # one script
    python3 verification/mutation_auto.py --max 12        # cap per file
    python3 verification/mutation_auto.py x.py --offset 5 # resume after 5
    python3 verification/mutation_auto.py --report        # stored aggregate
"""
import argparse
import hashlib
import json
import ast
import copy
import os
import re
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260219          # fixed so the mutant set is reproducible

TARGETS = ['lambda_ensemble.py', 'pert_derive.py', 'indep_check.py',
           'limits_check.py', 'bc_scheme_check.py', 'final_battery.py',
           'series_audit.py', 'pert_eq26_final.py', 'covariant_bc.py',
           'dtl_normalization.py',
           'amn_shift_dictionary.py',
           'two_param_scan.py',
           # added once the drift below was noticed
           'amn_convention_map.py', 'claims_check.py', 'external_sources.py',
           'dtls_window_check.py', 'pl_flow_general.py', 'general_alpha.py',
           'two_sided_robin.py', 'unique_crossing.py']

# Mutation testing re-runs the whole script once per mutant, so a script that
# takes two minutes costs twenty.  These are excluded on that ground alone, with
# the measured single-run time, and the exclusion is recorded here rather than
# left as a silent gap.  TARGETS drifted away from the suite exactly once
# already: ten scripts were added to verification/ over time and none of them to
# this list, so the ledger kept printing COMPLETE while covering half the suite.
# check_coverage() below makes that impossible to repeat.
EXCLUDED = {
    'endpoint_regime.py':         '135 s per run',
    'interference_window.py':     '121 s per run',
    'thimble_zero_defence.py':    '116 s per run',
    'scalar_sector.py':            '94 s per run',
    'determinant_in_lapse.py':     '82 s per run',
    'determinant_zero_census.py':  '77 s per run',
    'large_l_asymptotics.py':      '62 s per run',
    'interference_quadrature.py':  '75 s per run',
    'exact_wavefunction.py':      '119 s per run',
    # Added 2026-11-14 with the rebuilt paper. Short, but not yet mutation-tested:
    # listed here so that the coverage check stays honest about it.
    'weight_normalization.py':     'not yet mutation-tested',
    'lambda_dependence.py':        'not yet mutation-tested',
    'perturbation_data_general_a.py': 'not yet mutation-tested',
    'full_line_amplitude.py':      'not yet mutation-tested',
    'vacuum_state_modes.py':       'not yet mutation-tested',
    'initial_state_criterion.py':  'not yet mutation-tested',
    'swept_zeros.py':              'not yet mutation-tested',
    'direct_one_loop.py':          'not yet mutation-tested',
    'mode_determinant_scan.py':    'not yet mutation-tested',
    'stable_side_scan.py':         'not yet mutation-tested',
    'closed_form_modes.py':        'hand-written mutants only (mutation_test.py)',
}


def suite_scripts():
    """The assertion scripts verify.py runs, read from verify.py itself."""
    src = open(os.path.join(os.path.dirname(HERE), 'verify.py'),
               encoding='utf-8').read()
    body = src[src.index('SUITE'):src.index('# Not a claim about physics')]
    return [m.group(1) for m in re.finditer(r"\('([A-Za-z0-9_]+\.py)'", body)]


def check_coverage():
    """Every suite script must be either a target or an explicit exclusion.

    Without this the ledger is only as current as whoever last remembered to
    edit TARGETS, which is how it came to cover 14 of 29 scripts while
    reporting itself complete.
    """
    suite = set(suite_scripts())
    known = set(TARGETS) | set(EXCLUDED)
    unknown = sorted(suite - known)
    phantom = sorted(known - suite)
    return unknown, phantom


CMP_SWAP = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE,
            ast.GtE: ast.LtE, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add,
            ast.Mult: ast.Div, ast.Div: ast.Mult}



def diagnostic_node_ids(tree):
    """ids of nodes inside a print(...) call.

    A mutated literal inside a diagnostic print changes no computed quantity,
    so no assertion can catch it.  Such mutants are EQUIVALENT: they must be
    excluded from the denominator rather than counted as test failures.  What
    matters is coverage of the claims, not coverage of the diagnostics.
    """
    marked = set()

    class _Mark(ast.NodeVisitor):
        def visit_Call(self, node):
            f = node.func
            if isinstance(f, ast.Name) and f.id == 'print':
                for sub in ast.walk(node):
                    marked.add(id(sub))
            self.generic_visit(node)

    _Mark().visit(tree)
    return marked


class SiteFinder(ast.NodeVisitor):
    """Collect (node_id, kind, lineno) for every mutable site."""

    def __init__(self):
        self.sites = []

    def visit_Compare(self, node):
        for i, op in enumerate(node.ops):
            if type(op) in CMP_SWAP:
                self.sites.append((id(node), 'cmp%d' % i, node.lineno))
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if type(node.op) in BIN_SWAP:
            self.sites.append((id(node), 'bin', node.lineno))
        self.generic_visit(node)

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.USub):
            self.sites.append((id(node), 'neg', node.lineno))
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            self.sites.append((id(node), 'num', node.lineno))
        self.generic_visit(node)


class Mutator(ast.NodeTransformer):
    def __init__(self, target_id, kind, variant):
        self.target_id, self.kind, self.variant = target_id, kind, variant
        self.applied = False
        self.desc = ''

    def visit_Compare(self, node):
        self.generic_visit(node)
        if id(node) == self.target_id and self.kind.startswith('cmp'):
            i = int(self.kind[3:])
            old = type(node.ops[i])
            node.ops[i] = CMP_SWAP[old]()
            self.applied = True
            self.desc = '%s -> %s' % (old.__name__, CMP_SWAP[old].__name__)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if id(node) == self.target_id and self.kind == 'bin':
            old = type(node.op)
            node.op = BIN_SWAP[old]()
            self.applied = True
            self.desc = '%s -> %s' % (old.__name__, BIN_SWAP[old].__name__)
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if id(node) == self.target_id and self.kind == 'neg':
            self.applied = True
            self.desc = 'drop unary minus'
            return node.operand
        return node

    def visit_Constant(self, node):
        if id(node) == self.target_id and self.kind == 'num':
            v = node.value
            new = {0: v + 1, 1: v * 1.1, 2: -v}[self.variant]
            if new == v:
                new = v + 1
            self.applied = True
            self.desc = '%r -> %r' % (v, new)
            return ast.copy_location(ast.Constant(value=new), node)
        return node


DEFAULT_MAX = 10         # mutants per file; --max below this tests a REDUCED set
MUTANT_TIMEOUT = 60      # seconds per mutant; see --mutant-timeout


LAST_STDERR = ''


def run_source(src, timeout=None):
    """Run a mutated source file.

    A mutant that makes the script HANG rather than fail (mutating a precision
    parameter or a loop bound can do this) is still a killed mutant: it did not
    complete and print its success marker.  But the timeout has to be short
    enough that one such mutant does not consume the whole run -- it was
    formerly 180s, long enough for a single hang to stall an entire file.
    """
    if timeout is None:
        timeout = MUTANT_TIMEOUT
    fd, path = tempfile.mkstemp(suffix='.py', dir=HERE)
    try:
        with os.fdopen(fd, 'w') as fh:
            fh.write(src)
        p = subprocess.run([sys.executable, path], capture_output=True,
                           text=True, timeout=timeout, cwd=HERE)
        global LAST_STDERR
        LAST_STDERR = p.stderr or ''
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        LAST_STDERR = '(timed out after %ss)' % timeout
        return -9, ''
    finally:
        os.unlink(path)


# Scripts use different success markers ("ASSERTIONS PASSED", "ALL CHECKS
# PASSED").  Hardcoding one of them made the control run of lambda_ensemble.py
# look like a failure.  The marker is therefore taken from the control run of
# each file, and a non-zero exit (what an AssertionError produces) is the
# primary criterion.
def killed(code, out, marker=None):
    if code != 0:
        return True
    if marker and marker not in out:
        return True
    return False


def find_marker(out):
    for m in ('ASSERTIONS PASSED', 'ALL CHECKS PASSED'):
        if m in out:
            return m
    return None


CONTROL_CACHE_PATH = os.path.join(HERE, os.pardir, 'data',
                                  'mutation_control_cache.json')


def load_control_cache():
    try:
        with open(CONTROL_CACHE_PATH) as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_control_cache():
    try:
        os.makedirs(os.path.dirname(CONTROL_CACHE_PATH), exist_ok=True)
        with open(CONTROL_CACHE_PATH, 'w') as fh:
            json.dump(CONTROL_CACHE, fh, indent=2, sort_keys=True)
    except Exception:
        pass            # a cache that cannot be written is not an error


CONTROL_CACHE = load_control_cache()


def file_rng(fname):
    """Deterministic per-file RNG so each file's mutant set is independent of run order.
    DIFFERENT mutants of covariant_bc.py, and neither total was reproducible
    from the other.  Seeding per file makes each file's mutant set depend only
    on (SEED, filename), so per-file runs are stable and compose into a suite
    total -- which is what makes --offset and the JSON ledger below meaningful.
    """
    return random.Random('%d:%s' % (SEED, fname))


def mutate_file(fname, max_mutants, rng, offset=0, count=0):
    path = os.path.join(HERE, fname)
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)

    # ---- control: unparse round-trip without mutation must still pass ----
    # The control is known-good; its only job is to emit the success marker, so
    # it gets a longer allowance than the mutants.  Sharing the mutant timeout
    # made a slow-but-passing file (two_param_scan.py, ~50-58s depending on
    # machine load) report CONTROL FAILED intermittently, which would silently
    # drop a whole file from the ledger.
    # Covering one slow file across several invocations (--offset/--count) used
    # to re-pay the control run every time, which on a loaded machine cost more
    # than the mutant did.  Cache it against a hash of the UNPARSED source: any
    # edit to the file, however small, invalidates the cache, so the safeguard
    # is not weakened -- only repeated.
    unparsed = ast.unparse(tree)
    # The control's validity depends on the interpreter too (it is the unparsed
    # source that runs), so the cache key carries the Python version; the
    # LEDGER's hash deliberately does not -- see source_hash().
    chash = hashlib.sha256(
        (unparsed + '\n#' + sys.version.split()[0]).encode('utf-8')
    ).hexdigest()[:16]
    cached = CONTROL_CACHE.get(fname)
    if cached and cached.get('hash') == chash:
        marker = cached.get('marker')
    else:
        code, out = run_source(unparsed, timeout=3*MUTANT_TIMEOUT)
        marker = find_marker(out)
        if killed(code, out, marker):
            why = (LAST_STDERR or out or '').strip().splitlines()
            tail = why[-1] if why else '(no output)'
            print("  %-22s CONTROL FAILED (exit %s) -- unmutated round-trip"
                  " does not pass; results would be meaningless"
                  % (fname, code))
            print("  %-22s   reason: %s" % ('', tail[:160]))
            if 'ModuleNotFoundError' in (LAST_STDERR or ''):
                print("  %-22s   this interpreter (%s) is missing a package the"
                      % ('', sys.executable))
                print("  %-22s   script needs; try:  %s -m pip install numpy"
                      " sympy mpmath" % ('', sys.executable))
            CONTROL_CACHE.pop(fname, None)
            save_control_cache()
            return None
        CONTROL_CACHE[fname] = {'hash': chash, 'marker': marker}
        save_control_cache()

    diag = diagnostic_node_ids(tree)
    finder = SiteFinder()
    finder.visit(tree)
    sites = [(nid, kind, ln, nid in diag) for (nid, kind, ln) in finder.sites]
    rng.shuffle(sites)
    # The full ordered mutant list for this file is fixed by (SEED, fname).
    # --offset takes a slice of it so one file can be covered across several
    # invocations under a wall-clock limit, without changing which mutants are
    # tested.  n_total records the full list length so partial runs can report
    # their denominator honestly.
    # --max REDEFINES the mutant set for a file; --count takes a slice of it.
    # To cover one file across several invocations use --offset with --count and
    # leave --max alone, so that n_total is the same on each chunk and the merge
    # in main() composes them. Chunking with --max instead records the cap as
    # the file's total, which both reports a partial run as complete and stops
    # the chunks merging.
    full = sites[:max_mutants] if max_mutants is not None else sites
    chosen = full[offset:offset + count] if count else full[offset:]

    lines = src.splitlines()
    n_killed, survivors = 0, []
    for node_id, kind, lineno, is_diag in chosen:
        variant = rng.randrange(3) if kind == 'num' else 0
        t2 = ast.parse(src)
        # re-find the matching site in the fresh tree by position in the list
        f2 = SiteFinder()
        f2.visit(t2)
        match = [s for s in f2.sites if s[1] == kind and s[2] == lineno]
        if not match:
            continue
        m = Mutator(match[0][0], kind, variant)
        t2 = m.visit(t2)
        if not m.applied:
            continue
        ast.fix_missing_locations(t2)
        code, out = run_source(ast.unparse(t2))
        if killed(code, out, marker):
            n_killed += 1
        else:
            text = lines[lineno - 1].strip() if lineno <= len(lines) else '?'
            survivors.append((lineno, m.desc, text[:66], is_diag))
    return n_killed, len(chosen), survivors, len(full)


LEDGER = os.path.join(HERE, os.pardir, 'data', 'mutation_auto_summary.json')


def load_ledger():
    try:
        with open(LEDGER, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_ledger(led):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, 'w', encoding='utf-8') as fh:
        json.dump(led, fh, indent=2, sort_keys=True)


HASHVER = 2        # 1 = hash of the unparsed AST (interpreter-dependent)
                   # 2 = hash of the file's bytes


def source_hash(fname):
    """Hash of the file's CONTENT.

    Not of ast.unparse(ast.parse(src)): that output differs between Python
    versions, so a ledger written on 3.14 read back on 3.10 marked every
    untouched file STALE -- the check accused the files when the difference
    was the interpreter.  Content is what provenance is about, and it is the
    same on every machine.
    """
    try:
        with open(os.path.join(HERE, fname), 'rb') as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except Exception:
        return None


def report_ledger(led):
    """Print the aggregate from the stored ledger, flagging incompleteness."""
    print("Aggregate from %s" % os.path.normpath(LEDGER))
    print("=" * 78)
    tot_k = tot_n = tot_full = 0
    incomplete = []
    stale = []
    unattributed = []
    for f in sorted(led):
        e = led[f]
        tot_k += e['killed']
        tot_n += e['tested']
        tot_full += e['n_total']
        flag = '' if e['tested'] == e['n_total'] else \
            '   << PARTIAL (%d of %d)' % (e['tested'], e['n_total'])
        if flag:
            incomplete.append(f)
        # --max redefines the mutant set, so the cap is recorded with each entry
        # and checked here before reporting completeness.
        if e.get('cap', DEFAULT_MAX) < DEFAULT_MAX:
            flag += '   << REDUCED SET (--max %d, default %d)' % (e['cap'], DEFAULT_MAX)
            if f not in incomplete:
                incomplete.append(f)
        # A count is only evidence about the file that produced it.  Without
        # this check the ledger kept reporting COMPLETE after a script was
        # edited, which is exactly how a stale number reaches the paper.
        if not e.get('hash'):
            # Written before the ledger recorded provenance: the count cannot
            # be attributed to a version of the file, so it is not quotable.
            flag += '   << NO PROVENANCE (re-run)'
            unattributed.append(f)
        elif e.get('hashver', 1) < HASHVER:
            # Hashed by an older scheme (the unparsed AST, which varied by
            # Python version).  Cannot be compared; saying 'edited' would be an
            # accusation the ledger cannot support.
            flag += '   << OLD HASH FORMAT (re-run)'
            unattributed.append(f)
        elif e['hash'] != source_hash(f):
            flag += '   << STALE (file changed since this run)'
            stale.append(f)
        print("  %-24s killed %2d/%-3d%s" % (f, e['killed'], e['tested'], flag))
    missing = [f for f in TARGETS if f not in led]
    cosmetic = sum(len([s for s in led[f]['survivors'] if s[3]]) for f in led)
    print("-" * 78)
    print("RAW      : killed %d / %d tested" % (tot_k, tot_n))
    if cosmetic:
        print("ADJUSTED : killed %d / %d after excluding %d equivalent mutants"
              " inside diagnostic prints" % (tot_k, tot_n - cosmetic, cosmetic))
    if missing or incomplete or stale or unattributed:
        print()
        print("INCOMPLETE -- do not quote this aggregate:")
        for f in missing:
            print("    not run : %s" % f)
        for f in incomplete:
            print("    partial : %s" % f)
        for f in stale:
            print("    stale      : %s  (file edited since its run)" % f)
        for f in unattributed:
            print("    unattributed: %s  (no comparable hash; re-run)" % f)
    else:
        print("COMPLETE : all %d target files fully covered (%d mutants)"
              % (len(TARGETS), tot_full))

    # Scope. The aggregate above is evidence about the files it names and about
    # nothing else, so the report states what it does not cover rather than
    # leaving a reader to infer suite-wide coverage from a single percentage.
    unknown, phantom = check_coverage()
    suite = suite_scripts()
    print()
    print("SCOPE : %d of the %d assertion scripts verify.py runs."
          % (len(TARGETS), len(suite)))
    print("        The other %d are excluded because mutation testing re-runs"
          % len(EXCLUDED))
    print("        the whole script once per mutant:")
    for f in sorted(EXCLUDED):
        print("          %-28s %s" % (f, EXCLUDED[f]))
    print("        Their claims are guarded by assertions like everyone else's;")
    print("        what is missing is the mutation evidence about those")
    print("        assertions, not the assertions.")
    if unknown or phantom:
        print()
        print("COVERAGE BOOKKEEPING IS BROKEN -- fix before quoting anything:")
        for f in unknown:
            print("    in the suite but neither a target nor an exclusion: %s" % f)
        for f in phantom:
            print("    listed here but not in the suite: %s" % f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*', default=None)
    ap.add_argument('--max', type=int, default=DEFAULT_MAX,
                    help='mutants per file (default 10)')
    ap.add_argument('--count', type=int, default=0,
                    help='run only this many mutants in THIS invocation'
                         ' (0 = to the end); unlike --max it does not change'
                         ' the size of the mutant set, so partial runs still'
                         ' report an honest denominator')
    ap.add_argument('--offset', type=int, default=0,
                    help='skip the first N mutants of each file; lets one file'
                         ' be covered across several invocations under a'
                         ' wall-clock limit, without changing the mutant set')
    ap.add_argument('--report', action='store_true',
                    help='print the aggregate from the stored ledger and exit')
    ap.add_argument('--mutant-timeout', type=int, default=MUTANT_TIMEOUT,
                    help='seconds allowed per mutant (default %d); a mutant'
                         ' that hangs counts as killed, but the cap must be'
                         ' short enough that one hang does not stall the run'
                         % MUTANT_TIMEOUT)
    args = ap.parse_args()
    globals()['MUTANT_TIMEOUT'] = args.mutant_timeout

    if args.report:
        report_ledger(load_ledger())
        return 0

    targets = args.files if args.files else TARGETS

    print("Automatic AST mutation test  (seed=%d, max %d mutants/file%s)"
          % (SEED, args.max,
             ', offset %d' % args.offset if args.offset else ''))
    print("=" * 78)
    led = load_ledger()
    tot_k = tot_n = 0
    all_surv = []
    for f in targets:
        t0 = time.time()
        # Per-file RNG: the mutant set depends only on (SEED, filename), never
        # on which other files ran first.  See file_rng().
        res = mutate_file(f, args.max, file_rng(f), args.offset, args.count)
        if res is None:
            continue
        k, n, surv, n_full = res
        tot_k += k
        tot_n += n
        all_surv += [(f,) + x for x in surv]
        # Merge into the ledger rather than overwrite, so slices accumulate.
        prev = led.get(f) if args.offset else None
        if prev and prev.get('n_total') != n_full:
            prev = None          # mutant set changed; do not merge across sets
        _h = source_hash(f)
        if prev and prev.get('hash') not in (None, _h):
            prev = None          # slices from different versions never merge
        led[f] = {
            'killed': k + (prev['killed'] if prev else 0),
            'tested': n + (prev['tested'] if prev else 0),
            'n_total': n_full,
            'cap': args.max,
            'hash': _h,
            'hashver': HASHVER,
            'survivors': (prev['survivors'] if prev else []) + [list(s) for s in surv],
        }
        print("  %-22s killed %2d/%-3d  (%4.0fs)" % (f, k, n, time.time() - t0))
    save_ledger(led)
    print("-" * 78)
    cosmetic = [x for x in all_surv if x[4]]
    genuine  = [x for x in all_surv if not x[4]]
    raw = (100.0 * tot_k / tot_n) if tot_n else 0.0
    # Equivalent mutants (inside diagnostic prints) cannot be caught by any
    # assertion, so they belong out of the denominator, not in the failures.
    eff_n = tot_n - len(cosmetic)
    eff = (100.0 * tot_k / eff_n) if eff_n else 0.0
    print("RAW      : killed %d / %d automatically generated mutants (%.0f%%)"
          % (tot_k, tot_n, raw))
    print("ADJUSTED : killed %d / %d after excluding %d equivalent mutants"
          " inside diagnostic prints (%.0f%%)"
          % (tot_k, eff_n, len(cosmetic), eff))
    if genuine:
        print("\nGENUINE GAPS -- survivors that change a computed quantity:")
        for f, lineno, desc, text, _ in genuine:
            print("  %-22s L%-5d %-26s %s" % (f, lineno, desc, text))
        print("\nTriage these against the paper's claims. A survivor that")
        print("affects no claim needs no test; one that touches a headline")
        print("result needs one.")
    if cosmetic:
        print("\nEQUIVALENT (diagnostic prints; uncatchable, excluded above):")
        for f, lineno, desc, text, _ in cosmetic:
            print("  %-22s L%-5d %-26s %s" % (f, lineno, desc, text))
    return 0


if __name__ == '__main__':
    sys.exit(main())
