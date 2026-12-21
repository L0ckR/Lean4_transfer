"""Reproduce the two tables, figure, split, and paired comparisons from frozen runs."""

import argparse
import csv
import io
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from statistics import mean

from predictions import certificates
from runner import check_lean
from separation import analyze, classify
from teachers import check_teachers

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEEDS = (31, 37, 41, 43, 47, 53, 59, 61)
RUNS = [("base", 0)] + [(model, seed) for model in ("point", "proof") for seed in SEEDS]


def rows(name):
    with (DATA / name).open(encoding="ascii", newline="") as f:
        yield from csv.DictReader(f)


def evaluate(program, values):
    if not program:
        return None
    _, ((n, d),) = analyze(program, [values])
    return Fraction(n, d) if d else None


def split(files):
    groups = list(csv.DictReader(io.StringIO(files["separated.csv"].decode())))
    all_refs = {int(r["row"]) for r in groups}
    ordered = {int(r["row"]) for r in groups if int(r["ordered"])}
    diagonal = {int(r["row"]) for r in groups if int(r["diagonal"])}
    assert diagonal < ordered < all_refs
    return all_refs, ordered, diagonal


def witnesses(files, ordered, diagonal, output):
    # Return to individual records after certifying unique signatures.
    train, test = {}, {}
    for r in csv.DictReader(io.StringIO(files["signatures.csv"].decode())):
        triple = tuple(r[k] for k in ("at2", "at17", "ordered"))
        i = int(r["row"])
        if r["source"] == "evaluation":
            test[i] = triple
        else:
            train[r["source"], i] = triple
    assert len(train) == 4416 and len(test) == 157
    counts = [0, 0, 0]
    with (
        output.open("x", encoding="ascii", newline="") if output else nullcontext()
    ) as f:
        if f:
            writer = csv.writer(f)
            writer.writerow(
                ["test_row", "source", "training_row", "probe", "reference", "training"]
            )
        for i in sorted(ordered):
            ref = test[i]
            for key, other in train.items():
                j = next(j for j in range(3) if ref[j] != other[j])
                if i in diagonal:
                    assert j < 2
                counts[j] += 1
                if f:
                    writer.writerow(
                        [i, *key, ("all_2", "all_17", "primes")[j], ref[j], other[j]]
                    )
    assert counts == [467299, 11261, 7200]
    print("Witnesses:", sum(counts), "by first distinguishing input:", counts)
    assert test[464] == train["gold", 1310] == ("4/1", "289/1", "10/1")
    examples = {(r["source"], int(r["row"])): r["rpn"] for r in rows("expressions.csv")}
    assert [
        evaluate(examples[k], [2, 3, 5, 11])
        for k in [("evaluation", 464), ("gold", 1310)]
    ] == [10, 6]


def load_scores():
    family, scores = {}, {}
    for r in rows("scores.csv"):
        i = int(r["row"])
        assert family.setdefault(i, int(r["family"])) == int(r["family"])
        key = i, r["view"], r["model"], int(r["seed"])
        assert (
            key not in scores
            and r["point"] in ("0", "1")
            and r["proof"] in ("0", "1", "")
        )
        scores[key] = r
    assert len(family) == 501 and len(scores) == 501 * (57 + 9 + 9)
    return family, scores


def numeric(scores):
    values = {
        int(r["row"]): (list(map(Fraction, r["values"].split())), Fraction(r["answer"]))
        for r in rows("values.csv")
    }
    prediction = {}
    for r in rows("predictions.csv"):
        i, arm, seed = int(r["row"]), r["model"], int(r["seed"])
        key = i, arm, seed
        assert key not in prediction
        prediction[key] = r["rpn"]
        xs, y = values[i]
        assert int(scores[i, "direct", arm, seed]["point"]) == (
            evaluate(r["rpn"], xs) == y
        ), key
    assert set(prediction) == {(i, m, s) for i in values for m, s in RUNS}
    assert len(prediction) == 8517
    xs, y = values[474]
    before = evaluate(prediction[474, "base", 0], xs)
    after = {evaluate(prediction[474, "proof", s], xs) for s in SEEDS}
    assert before == -104 and after == {y} == {72}
    assert all(
        prediction[474, "proof", s] == "A B * 1 C 100 / + * 1 D 100 / - *"
        for s in SEEDS
    )
    print(f"Table 1: {before} -> {y} in all eight runs")


def report(scores, family, refs, ordered, diagonal):
    print("Table 2 (%)                  base   point   proof")
    for ids, metric in [
        (family, "point"),
        (refs, "proof"),
        (ordered, "proof"),
        (diagonal, "proof"),
    ]:
        percentages = []
        for arm in ("base", "point", "proof"):
            totals = [
                sum(int(scores[i, "direct", arm, s][metric]) for i in ids)
                for s in ([0] if arm == "base" else SEEDS)
            ]
            percentages.append(100 * mean(totals) / len(ids))
        print(
            f"{metric:10} n={len(ids):3}         "
            + "".join(f"{x:8.2f}" for x in percentages)
        )

    def total(ids, metric, seed):
        return sum(int(scores[i, "direct", "proof", seed][metric]) for i in ids)

    figure = [total(ordered, "proof", s) for s in SEEDS]
    assert figure == [17, 11, 10, 16, 13, 14, 12, 19]
    print("Figure 1:", figure)
    correct = sum(total(ordered, "point", s) for s in SEEDS)
    other = sum(total(refs - ordered, "proof", s) for s in SEEDS)
    assert (correct, sum(figure), other) == (145, 112, 148)
    print(f"Correct number but incorrect function: {correct - sum(figure)}/{correct}")
    print(
        f"Separated: {sum(figure)}/880. Remaining: {other}/376 ({100 * other / 376:.2f}%)."
    )


def main():
    if not __debug__:
        raise SystemExit("Run without -O to keep checks enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, help="write every witness to a new CSV")
    parser.add_argument(
        "--stats", action="store_true", help="bootstrap and exact tests (NumPy)"
    )
    parser.add_argument(
        "--lean",
        nargs="?",
        const="lean",
        help="check certificates with Lean 4.24.0, optionally specify its path",
    )
    args = parser.parse_args()
    summary, files = classify((DATA / "expressions.csv").read_bytes())
    refs, ordered, diagonal = split(files)
    assert summary["teaching_expressions"] == 2034 and summary["counts"] == [36, 110]
    print(
        "Transfer test:",
        len(ordered),
        "of",
        len(refs),
        "including",
        len(diagonal),
        "under renaming",
    )
    witnesses(files, ordered, diagonal, args.pairs)
    family, scores = load_scores()
    check_teachers(rows)
    numeric(scores)
    files.update(certificates(DATA, analyze))
    files["Examples.lean"] = (HERE / "lean/Examples.lean").read_bytes()
    report(scores, family, refs, ordered, diagonal)
    if args.stats:
        from intervals import infer

        results = infer(family, scores, ordered)
        for r in results:
            lo, hi = r["ci"]
            print(
                f"{r['view']} {r['first']}-{r['second']} n={r['n']}  {r['delta_pp']:+.2f} pp  95% CI [{lo:.2f}, {hi:.2f}]  Holm p={r['holm']:.5g}"
            )
        assert [round(f, 2) for f in results[-1]["ci"]] == [6.88, 17.41]
    if args.lean:
        check_lean(files, args.lean)
        print("Kernel verification passed for all certificates.")
    else:
        print("Functional labels from stored runs. Use --lean to check the proofs.")


if __name__ == "__main__":
    main()
