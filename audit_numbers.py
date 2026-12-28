#!/usr/bin/env python3
"""Find numbers in the paper that have no anchor anywhere in the repository.

The failure mode this is built for: a figure quoted in the manuscript that came
from a one-off interactive run and was never written into a script or committed
as data. Such a number looks exactly like a verified one, and nothing catches
it, because the scripts all pass and say nothing about it.

So this does not check that the paper's numbers are RIGHT. It checks that each
one is TRACEABLE: that the same value appears, as a literal in a script, or as a
value in data/*.json, somewhere in the repository. A number with no anchor is
not necessarily wrong, but it is unverified, and it should either be computed by
a script or dropped from the paper.

    python3 audit_numbers.py              # the summary and the unanchored list
    python3 audit_numbers.py --all        # every literal with its anchors
    python3 audit_numbers.py --context    # add the sentence each one sits in

Numbers excluded by design: anything in the bibliography (years, volumes, arXiv
identifiers), LaTeX comments, cite/ref/label arguments, and literals with fewer
than three significant digits, which are structural rather than measured
(q_f = 10, r = 1.2, exponents, multiplicities).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(ROOT, 'paper', 'companion.tex')
REL_TOL = 5e-3          # the paper rounds; 2.679 should match 2.6785714


def paper_body() -> str:
    s = open(TEX, encoding='utf-8').read()
    for marker in ('\\begin{thebibliography}', '\\bibitem'):
        if marker in s:
            s = s[:s.index(marker)]
            break
    s = re.sub(r'(?m)^%.*$', '', s)
    s = re.sub(r'\\cite[^{]*\{[^}]*\}', '', s)
    s = re.sub(r'\\(ref|eqref|label|texorpdfstring|verb)\|?\{?[^}|]*\}?', ' ', s)
    # lengths and column specifications are typesetting, not claims
    s = re.sub(r'p\{\s*[\d.]+\s*(cm|mm|in|pt|em|ex)\s*\}', ' ', s)
    s = re.sub(r'\\(setlength|tabcolsep|hspace|vspace|width|textwidth|includegraphics)'
               r'[^\n]*', ' ', s)
    s = re.sub(r'[\d.]+\s*(cm|mm|pt|em|ex)\b', ' ', s)
    return s


def literals(body: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in re.finditer(r'(?<![0-9A-Za-z.\\])(\d+\.\d{2,})', body):
        out[m.group(1)] = float(m.group(1))
    for m in re.finditer(r'(\d(?:\.\d+)?)\s*\\times\s*10\^\{(-?\d+)\}', body):
        key = '%se%s' % m.groups()
        out[key] = float(m.group(1)) * 10.0 ** int(m.group(2))
    # bare negative powers of ten (e.g. 10^{-38}), excluding small structural exponents
    for m in re.finditer(r'(?<![0-9A-Za-z.\\])10\^\{(-\d+)\}', body):
        exp = int(m.group(1))
        if exp <= -3:
            key = '1e%d' % exp
            out[key] = 10.0 ** exp
    return out


def corpus() -> tuple[str, list[float]]:
    text_parts, nums = [], []
    for sub in ['verification'] + ['results/' + d for d in
                                   sorted(os.listdir(os.path.join(ROOT, 'results')))]:
        p = os.path.join(ROOT, sub)
        if not os.path.isdir(p):
            continue
        for f in sorted(os.listdir(p)):
            if f.endswith('.py'):
                text_parts.append(open(os.path.join(p, f), encoding='utf-8').read())
    for f in ('verify.py', 'claimmap.py'):
        q = os.path.join(ROOT, f)
        if os.path.exists(q):
            text_parts.append(open(q, encoding='utf-8').read())

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)):
            nums.append(float(o))
        elif isinstance(o, str):
            try:
                nums.append(float(o))
            except ValueError:
                pass
    ddir = os.path.join(ROOT, 'data')
    for f in sorted(os.listdir(ddir)):
        if f.endswith('.json'):
            try:
                walk(json.load(open(os.path.join(ddir, f), encoding='utf-8')))
            except Exception:
                pass
    return '\n'.join(text_parts), nums


def anchors(lit: str, val: float, src: str, nums: list[float]) -> list[str]:
    found = []
    if 'e' in lit:
        mant, exp = lit.split('e', 1)
        if mant == '1':
            if re.search(r'(?:1e|10\s*\*\*\s*)' + re.escape(exp) + r'(?![0-9])', src):
                found.append('power-of-ten in script/output')
        else:
            digits = mant.rstrip('0').rstrip('.')
            pat = r'(?<![0-9.])' + re.escape(digits) + r'0*e' + re.escape(exp) + r'(?![0-9])'
            if re.search(pat, src, re.IGNORECASE):
                found.append('scientific literal or printed value')
    else:
        digits = lit.rstrip('0').rstrip('.')
        if digits and re.search(r'(?<![0-9.])' + re.escape(digits) + r'(?![0-9])', src):
            found.append('literal or printed value')
    if val != 0:
        for n in nums:
            if n != 0 and abs(n - val) <= REL_TOL * abs(val):
                found.append('value in data/')
                break
    # for long literals (>=4 sig figs), also allow a rounded form with token boundaries
    if not found and 'e' not in lit:
        digits = lit.rstrip('0').rstrip('.')
        if len(digits.replace('.', '')) >= 4:
            short = digits[:-1]
            if short and re.search(r'(?<![0-9.])' + re.escape(short) + r'(?![0-9])', src):
                found.append('rounded form in a script')
    return found


def sentence(body: str, lit: str) -> str:
    i = body.find(lit)
    if i < 0:
        return ''
    a = max(body.rfind('.', 0, i - 1), body.rfind('\n\n', 0, i))
    b = body.find('.', i)
    frag = body[a + 1:b + 1 if b > 0 else i + 40]
    return ' '.join(frag.split())[:200]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--all', action='store_true', help='list every literal')
    ap.add_argument('--context', action='store_true', help='show the sentence')
    ap.add_argument('--outputs', metavar='FILE', action='append', default=[],
                    help='also search captured script output, from '
                         'verify.py --capture FILE. Computed values that are '
                         'printed rather than hard-coded only become traceable '
                         'this way. Repeatable, and comma-separated lists are '
                         'accepted: the corpora ADD, so passing one file alone '
                         'does not undo what another anchored.')
    args = ap.parse_args()

    body = paper_body()
    lits = literals(body)
    src, nums = corpus()
    files = [f for spec in args.outputs for f in spec.split(',') if f]
    if files:
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            sys.exit('No such file: %s. Produce one with '
                     'python3 verify.py --deep -j 4 --capture FILE'
                     % ', '.join(missing))
        for f in files:
            src += '\n' + open(f, encoding='utf-8', errors='replace').read()
        print('Including captured output from %s\n' % ', '.join(files))

    rows = []
    for lit, val in sorted(lits.items(), key=lambda kv: kv[1]):
        rows.append((lit, val, anchors(lit, val, src, nums)))
    un = [r for r in rows if not r[2]]

    print('Paper literals with >=3 significant digits : %d' % len(rows))
    print('Anchored in a script or in data/           : %d' % (len(rows) - len(un)))
    print('UNANCHORED                                 : %d' % len(un))
    print()

    show = rows if args.all else un
    if show:
        print('%-12s %s' % ('literal', 'anchor' if args.all else 'context'))
        print('-' * 78)
        for lit, val, anc in show:
            if args.all:
                print('%-12s %s' % (lit, ', '.join(anc) or 'NONE'))
            else:
                print('%-12s %s' % (lit, sentence(body, lit) if args.context else ''))
    if un and not args.context:
        print('\nRe-run with --context to see where each one is used.')
    print('\nAn unanchored number is not necessarily wrong. It is untraceable:')
    print('either compute it in a script, or take it out of the paper.')
    return 1 if un else 0


if __name__ == '__main__':
    sys.exit(main())
