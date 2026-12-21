"""Reproduce the two sufficient conditions for separation from the audited collection.
Only arithmetic expressions and the Python standard library are used.
"""

import csv
import io
import re
from collections import Counter, defaultdict
from fractions import Fraction

PRIMES = (
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
    101,
)
POINTS = ((2,) * 26, (17,) * 26, PRIMES)
NAMES = ("gold", "proof", "point", "demonstration", "evaluation")
SHAPE = dict(zip(NAMES, [2158, 1128, 1128, 2, 157]))
PREAMBLE = """import Separation
open RCheck RCheck.E RCheck.Separation
set_option maxHeartbeats 32000000
set_option maxRecDepth 8192
set_option warningAsError true
"""
CHECK = """
run_cmd do
  let bad := (← Lean.collectAxioms `certificate).filter fun a =>
    !([`propext, `Quot.sound, `Classical.choice].contains a)
  unless bad.isEmpty do
    throwError "Unexpected axioms {bad}"
"""


def analyze(program, points=POINTS):
    stack = []
    for token in program.split():
        if token in ["+", "-", "*", "/"]:
            g, y = stack.pop()
            f, x = stack.pop()
            op = {"+": "a", "-": "s", "*": "m", "/": "q"}[token]

            def step(a, b, op=op):
                if a is None or b is None:
                    return None
                if op == "a":
                    return a + b
                if op == "s":
                    return a - b
                if op == "m":
                    return a * b
                return a / b if b else None

            stack.append(
                (
                    f"({op} {f} {g})",
                    tuple(step(a, b) for a, b in zip(x, y, strict=True)),
                )
            )
        elif re.fullmatch("[A-Z]", token):
            i = ord(token) - 65
            stack.append(
                (
                    f"(x {i})",
                    tuple(Fraction(v[i]) if i < len(v) else None for v in points),
                )
            )
        else:
            assert re.fullmatch(r"-?(0|[1-9][0-9]*)", token)
            stack.append((f"(k ({int(token)}))", (Fraction(int(token)),) * len(points)))
    ((tree, values),) = stack
    return tree, tuple(
        (0, 0) if z is None else (z.numerator, z.denominator) for z in values
    )


def seq(items):
    return "[" + ",\n".join(items) + "]"


def profile(key):
    return "⟨" + ",".join(f"({a},{b})" for a, b in key) + "⟩"


def values_batch(trees):
    by = defaultdict(list)
    for tree, key in sorted(trees):
        by[key].append(tree)
    rows = seq(
        "(" + profile(sig) + "," + seq(es) + ")" for sig, es in sorted(by.items())
    )
    return (
        PREAMBLE + "def batches : List (Sig × List E) := " + rows + "\n"
        "theorem certificate : ∀ a ∈ batches, ∀ e ∈ a.2, holds a.1 e :=\n"
        "  RCheck.Separation.checked batches (by decide +kernel)\n" + CHECK
    ).encode()


def transfer_batch(d, qs, ts):
    header = "def tests : List Sig := " + seq(map(profile, qs)) + "\n"
    header += "def training : List Sig := " + seq(map(profile, ts)) + "\n"
    label = "true" if d else "false"
    return (
        PREAMBLE
        + header
        + "theorem certificate : ∀ s ∈ tests, ∀ t ∈ training, ∀ p q : E,\n"
        f"    holds s p → holds t q → apart {label} p q :=\n"
        f"  RCheck.Separation.transfer {label} tests training (by decide +kernel)\n"
        + CHECK
    ).encode()


def plain(items):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerows(items)
    return f.getvalue().encode("ascii")


def classify(buf):
    rows = list(csv.DictReader(io.StringIO(buf.decode("ascii"))))
    assert Counter(row["source"] for row in rows) == SHAPE
    cache = {s: analyze(s) for s in sorted({r["rpn"] for r in rows})}
    assert len(set(cache.values())) == len(cache)
    keys = []
    pairs = set()
    signs = set()
    held = {}
    for row in rows:
        role, i = row["source"], int(row["row"])
        assert i > 0 and (role, i) not in pairs
        pairs.add((role, i))
        key = cache[row["rpn"]][1]
        keys.append([role, i, *["NA" if b == 0 else f"{a}/{b}" for a, b in key]])
        if role == "evaluation":
            held[i] = key
        else:
            signs.add(key)
    trained = sorted(signs)
    maps = [["row", "diagonal", "ordered"]]
    pos = [set(), set()]
    diagonal = {x[:2] for x in trained}
    for i, k in sorted(held.items()):
        a, b = k[:2] not in diagonal, k not in signs
        assert not a or b
        if a:
            pos[0].add(k)
        if b:
            pos[1].add(k)
        maps.append([i, int(a), int(b)])
    files = {
        "signatures.csv": plain([["source", "row", "at2", "at17", "ordered"], *keys]),
        "separated.csv": plain(maps),
    }
    expressions = list(cache.values())
    for i in range(0, len(expressions), 160):
        files[f"Values{i // 160:03d}.lean"] = values_batch(expressions[i : i + 160])
    for diagnostic, part in enumerate(pos):
        label = "Ordered" if diagnostic else "Diagonal"
        # Check every Cartesian block. Multiple rows can have the same signature.
        t = sorted(part)
        for j in range(0, len(t), 24):
            for i in range(0, len(trained), 400):
                key = f"{label}{j // 24:02d}_{i // 400:02d}.lean"
                files[key] = transfer_batch(
                    diagnostic == 0, t[j : j + 24], trained[i : i + 400]
                )
    summary = {
        "shape": SHAPE,
        "unique": len(expressions),
        "training_signatures": len(trained),
        "teaching_expressions": len(
            {x["rpn"] for x in rows if x["source"] != "evaluation"}
        ),
        "counts": [sum(r[k] for r in maps[1:]) for k in (1, 2)],
        "separation_keys": list(map(len, pos)),
    }
    return summary, files
