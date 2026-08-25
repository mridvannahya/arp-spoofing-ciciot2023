#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert a chunk of the paper's markdown PROSE to LaTeX-safe text.
Does NOT touch $...$ / $$...$$ math (left as-is, since paper.md already
uses valid LaTeX math syntax inline). Handles bold/italic/code spans and
typographic Unicode punctuation outside math.
"""
import re
import sys
import io
sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def protect_math(text):
    """Split into (is_math, chunk) pieces so we don't touch math content."""
    parts = []
    i = 0
    pattern = re.compile(r'\$\$.*?\$\$|\$[^$]+\$', re.S)
    last = 0
    for m in pattern.finditer(text):
        if m.start() > last:
            parts.append((False, text[last:m.start()]))
        parts.append((True, m.group(0)))
        last = m.end()
    if last < len(text):
        parts.append((False, text[last:]))
    return parts

REPL = [
    (r'—', r'---'),
    (r'–', r'--'),
    (r'−', r'$-$'),
    (r'≈', r'$\\approx$'),
    (r'≥', r'$\\geq$'),
    (r'≤', r'$\\leq$'),
    (r'×', r'$\\times$'),
    (r'→', r'$\\rightarrow$'),
    (r'±', r'$\\pm$'),
    (r'τ', r'$\\tau$'),
    (r'δ', r'$\\delta$'),
    (r'ρ', r'$\\rho$'),
    (r'φ', r'$\\phi$'),
    (r'σ', r'$\\sigma$'),
    (r'γ', r'$\\gamma$'),
    (r'χ', r'$\\chi$'),
    (r'μ', r'$\\mu$'),
    (r'λ', r'$\\lambda$'),
    (r'†', r'$\\dagger$'),
    (r'(?<!\\)%', r'\\%'),   # idempotent: skip already-escaped \%
    (r'(?<!\\)&', r'\\&'),
    (r'(?<!\\)#', r'\\#'),
]

def convert_nonmath(t):
    # escape underscores in plain prose first (rare outside code spans, but
    # code spans are handled after) -- do underscore-escape only for stray
    # % & # not already escaped, and literal chars
    for pat, rep in REPL:
        t = re.sub(pat, rep, t)
    return t

def convert_code_spans(t):
    # Matches ONLY a lone backtick pair (markdown `code`). A backtick that
    # is itself doubled (LaTeX's `` opening-quote convention, already
    # hand-written directly in the source prose) is left untouched, since
    # it is not preceded/followed by another backtick at either delimiter.
    def repl(m):
        inner = m.group(1)
        inner = inner.replace('\\', r'\textbackslash{}')
        inner = inner.replace('_', r'\_')
        inner = inner.replace('%', r'\%')
        inner = inner.replace('&', r'\&')
        inner = inner.replace('#', r'\#')
        return r'\texttt{' + inner + '}'
    return re.sub(r'(?<!`)`(?!`)([^`\n]+?)(?<!`)`(?!`)', repl, t)

def convert_bold_italic(t):
    # bold **text**
    t = re.sub(r'\*\*(.+?)\*\*', lambda m: r'\textbf{' + m.group(1) + '}', t)
    # italic *text* (single asterisk, not already consumed)
    t = re.sub(r'(?<!\*)\*([^*]+?)\*(?!\*)', lambda m: r'\textit{' + m.group(1) + '}', t)
    return t

def convert_prose(text):
    pieces = protect_math(text)
    out = []
    for is_math, chunk in pieces:
        if is_math:
            out.append(chunk)
        else:
            c = chunk
            c = convert_code_spans(c)
            c = convert_bold_italic(c)
            c = convert_nonmath(c)
            out.append(c)
    return ''.join(out)

if __name__ == '__main__':
    data = sys.stdin.read()
    sys.stdout.write(convert_prose(data))
