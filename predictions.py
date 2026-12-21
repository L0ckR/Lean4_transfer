"""Recheck functional scores for 157 references and 17 direct outputs per task."""

import csv
from collections import defaultdict

from separation import CHECK, PREAMBLE, seq


def certificates(data, analyze):
    """Match stored scores against conjectures for the Lean kernel to verify."""
    if not __debug__:
        raise SystemExit("Run Python without -O")

    def rows(name):
        with (data / name).open(encoding="ascii", newline="") as stream:
            yield from csv.DictReader(stream)

    def key(r):
        return int(r["row"]), r["model"], int(r["seed"])

    refs = {
        int(r["row"]): r["rpn"]
        for r in rows("expressions.csv")
        if r["source"] == "evaluation"
    }
    runs = [("base", 0)] + [
        (model, seed)
        for model in ("proof", "point")
        for seed in (31, 37, 41, 43, 47, 53, 59, 61)
    ]
    predictions = [r for r in rows("predictions.csv") if int(r["row"]) in refs]
    outputs = {key(r): r["rpn"] for r in predictions}
    assert len(refs) == 157 and len(outputs) == len(predictions) == 157 * 17
    scores = [
        r for r in rows("scores.csv") if r["view"] == "direct" and key(r) in outputs
    ]
    saved = {key(r): r["proof"] for r in scores}
    assert len(scores) == len(saved) == len(outputs)
    tasks = []
    accepted = missing = 0
    for i, ref in sorted(refs.items()):
        tree, signature = analyze(ref)
        yes, no = set(), defaultdict(set)
        for model, seed in runs:
            k = i, model, seed
            if not outputs[k]:  # no parseable output
                assert saved[k] == "0", k
                missing += 1
                continue
            candidate, values = analyze(outputs[k])
            index = next((j for j in range(3) if signature[j] != values[j]), None)
            assert saved[k] == str(int(index is None)), k
            if index is None:
                # A signature match is only a conjecture. Lean must prove universal equality.
                yes.add(candidate)
                accepted += 1
            else:
                no[index].add(candidate)
        # Repeated outputs share a proof, but each run is counted above.
        groups = [f"(probe{j},{seq(sorted(items))})" for j, items in sorted(no.items())]
        tasks.append(f"⟨{tree},{seq(sorted(yes))},{seq(groups)}⟩")
    assert accepted == 501 and missing == 13
    return {
        f"Predictions{start:03d}.lean": _batch(tasks[start : start + 16])
        for start in range(0, len(tasks), 16)
    }


def _batch(tasks):
    return (
        PREAMBLE + "def probe0 : Point := List.replicate 26 (2,1)\n"
        "def probe1 : Point := List.replicate 26 (17,1)\n"
        "def probe2 : Point := Separation.primes\n"
        "def panel : List Task := " + seq(tasks) + "\n"
        "theorem certificate : Done panel := natural panel (by decide +kernel)\n"
        + CHECK
    ).encode()
