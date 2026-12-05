"""Dependency-free helpers for Java sources: method extraction and metrics."""
from __future__ import annotations

import difflib
import re
import subprocess
from pathlib import Path

from ..types import MethodInfo

_NAME_PAREN = re.compile(r"\b([A-Za-z_$][\w$]*)\s*\(")
_THROWS = re.compile(r"\s*(?:throws\s+[\w.$,\s<>]+?)?\s*\{")
_KEYWORDS = {"if", "for", "while", "switch", "catch", "synchronized", "return", "new", "else", "try", "do"}
_DECISION = re.compile(r"\b(if|for|while|case|catch)\b|&&|\|\||\?")


def mask_java(src: str) -> str:
    """Replace comments, strings and char literals by spaces (newlines kept)."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        two = src[i:i + 2]
        if two == "//":
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i)); i = j
        elif two == "/*":
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j])); i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            j = min(n, j + 1)
            out.append(c + " " * max(0, j - i - 2) + (c if j - i >= 2 else "")); i = j
        else:
            out.append(c); i += 1
    return "".join(out)


def _find_signatures(masked: str):
    """Yield (name, params, sig_start, body_open_index) in linear time.

    A candidate `name(` is a method declaration when (1) its parentheses are
    balanced, (2) it is followed by an optional throws clause and `{`, and
    (3) the text since the previous statement boundary contains a return type
    (at least one identifier before the name) and no `=`, `.`, `new` or `return`.
    """
    for m in _NAME_PAREN.finditer(masked):
        name = m.group(1)
        if name in _KEYWORDS:
            continue
        depth, j = 0, m.end() - 1
        while j < len(masked):
            if masked[j] == "(":
                depth += 1
            elif masked[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            elif masked[j] in ";{}":
                j = -1
                break
            j += 1
        if j < 0 or j >= len(masked):
            continue
        th = _THROWS.match(masked, j + 1)
        if not th:
            continue
        b = max(masked.rfind(c, 0, m.start()) for c in ";{}")
        head = masked[b + 1:m.start()]
        head_nc = re.sub(r"@\w+(\([^)]*\))?", " ", head)
        if re.search(r"[=.]\s*$|\bnew\b|\breturn\b|[=+\-*/!&|?:]", head_nc):
            continue
        if not re.search(r"[\w$\]>]\s+$", head_nc):     # needs a return type before the name
            continue
        yield name, masked[m.end():j], b + 1, th.end() - 1


_TYPE_DECL = re.compile(r"\b(?:class|interface|enum)\s+([A-Za-z_$][\w$]*)")
_ANON_NEW = re.compile(r"\bnew\s+[A-Za-z_$][\w$.]*\s*(?:<[^;{}()]*>)?\s*\(")


def _anon_bodies(masked: str):
    """Opening-brace offsets of anonymous class bodies: `new T(...) {`."""
    for m in _ANON_NEW.finditer(masked):
        depth, j = 0, m.end() - 1
        while j < len(masked):
            if masked[j] == "(":
                depth += 1
            elif masked[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        k = j + 1
        while k < len(masked) and masked[k].isspace():
            k += 1
        if k < len(masked) and masked[k] == "{":
            yield k


def _type_spans(masked: str):
    """(body_open, body_close, name) of every named type declaration and every
    anonymous class body (named 1, 2, ... in order of appearance, as javac does)."""
    opens = [(masked.find("{", m.end()), m.group(1)) for m in _TYPE_DECL.finditer(masked)]
    opens += [(k, str(i + 1)) for i, k in enumerate(_anon_bodies(masked))]
    out = []
    for k, name in opens:
        if k < 0:
            continue
        depth, j = 0, k
        while j < len(masked):
            if masked[j] == "{":
                depth += 1
            elif masked[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append((k, j, name))
    return out


def extract_methods(src: str, class_name: str, file: str) -> list[MethodInfo]:
    masked = mask_java(src)
    newlines = [i for i, ch in enumerate(masked) if ch == "\n"]
    import bisect
    line_of = lambda off: bisect.bisect_left(newlines, off) + 1  # noqa: E731
    type_spans = _type_spans(masked)
    simple = class_name.rsplit(".", 1)[-1].split("$")[0]
    methods, spans = [], []
    for name, params_s, start, open_i in _find_signatures(masked):
        if any(s0 < open_i < s1 for s0, s1 in spans):      # nested (local/anonymous class)
            continue
        depth, j = 0, open_i
        while j < len(masked):
            if masked[j] == "{":
                depth += 1
            elif masked[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        spans.append((open_i, j))
        body_m = masked[open_i + 1:j]
        l0 = line_of(open_i + 1)
        exec_lines = {l0 + k for k, ln in enumerate(body_m.split("\n"))
                      if ln.strip() and ln.strip() not in {"{", "}", "};"}}
        params = [p for p in re.split(r",(?![^<]*>)", params_s) if p.strip()]
        types = []
        for p in params:
            toks = re.sub(r"@\w+|\bfinal\b", " ", p).split()
            types.append(re.sub(r"\s+", "", " ".join(toks[:-1])) if len(toks) > 1 else p.strip())
        depth_max, d = 0, 0
        for ch in body_m:
            d += ch == "{"
            d -= ch == "}"
            depth_max = max(depth_max, d)
        # inner/nested named types get their own id segment (Outer$Inner#m) so that
        # same-signature methods in different nested classes do not collide
        encl = [n for k0, k1, n in sorted(type_spans) if k0 < open_i < k1]
        if encl and encl[0] == simple:
            encl = encl[1:]
        owner = class_name + "".join("$" + n for n in encl)
        methods.append(MethodInfo(
            id=f"{owner}#{name}({','.join(types)})", file=file, lines=exec_lines or {l0},
            source=src[start:j + 1].strip(), class_name=class_name,
            metrics=[float(len(exec_lines)), 1.0 + len(_DECISION.findall(body_m)),
                     float(len(params)), float(depth_max)]))
    methods.sort(key=lambda x: min(x.lines))
    return methods


def changed_lines(buggy_src: str, fixed_src: str) -> set[int]:
    """Line numbers in the buggy file that the fix deletes or modifies."""
    a, b = buggy_src.splitlines(), fixed_src.splitlines()
    out = set()
    for tag, i1, i2, _j1, _j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            out.update(range(i1 + 1, i2 + 1))
        elif tag == "insert":          # insertion: blame the surrounding line
            out.add(max(1, i1))
    return out


def file_history(repo: str | Path, file: str, n: int = 20) -> list[list[float]]:
    """Per-commit (added, deleted, days since previous commit), oldest first."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "log", "--numstat", "--format=__C__%ct",
                              f"-n{n}", "--", file], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return []
    commits, cur = [], None
    for line in out.splitlines():
        if line.startswith("__C__"):
            cur = [int(line[5:]), 0, 0]
            commits.append(cur)
        elif cur and line.strip():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0].isdigit():
                cur[1] += int(parts[0]); cur[2] += int(parts[1])
    commits.reverse()
    seq, prev = [], None
    for ts, add, dele in commits:
        seq.append([float(add), float(dele), 0.0 if prev is None else (ts - prev) / 86400.0])
        prev = ts
    return seq
