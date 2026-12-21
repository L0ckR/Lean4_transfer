"""Recount training coverage from frozen per-attempt verdicts, including repeats."""


def check_teachers(rows):
    tasks = list(rows("teachers.csv"))
    assert [int(r["row"]) for r in tasks] == list(range(1, 2159))
    assert all(
        len(r[m]) == 5 and set(r[m]) <= set("-xnf")
        for r in tasks
        for m in ("qwen", "giga")
    )
    qwen = {int(r["row"]) for r in tasks if "f" in r["qwen"]}
    giga = {int(r["row"]) for r in tasks if "f" in r["giga"]}
    assert (len(qwen), len(giga), len(qwen & giga), len(giga - qwen)) == (
        856,
        826,
        554,
        272,
    )
    # Qwen's five proposals precede GigaChat's. Keep the first numerical match.
    first, ranks = {}, {}
    for r in tasks:
        i = int(r["row"])
        attempts = r["qwen"] + r["giga"]
        j = next((j for j, verdict in enumerate(attempts) if verdict in "nf"), None)
        assert bool(r["rank"]) == (j is not None)
        if j is not None:
            ranks[i] = int(r["rank"])
            first[i] = (j, attempts[j])
    assert sorted(ranks.values()) == list(range(1, 1311))
    point = {i for i in ranks if ranks[i] <= 1128}
    proof = qwen | giga
    assert len(proof) == 1128 and len(proof & point) == 970
    assert sum(first[i][0] < 5 for i in point) == 827
    rejected = sum(first[i][1] == "n" for i in point)
    assert rejected == 168
    programs = {(r["source"], int(r["row"])): r["rpn"] for r in rows("expressions.csv")}
    for label, ids in [
        ("gold", set(range(1, 2159))),
        ("point", point),
        ("proof", proof),
    ]:
        assert {i for source, i in programs if source == label} == ids
    for i in point:
        same = programs["point", i] == programs.get(("proof", i))
        assert same == (first[i][1] == "f")
    print(
        f"Teacher coverage: Qwen {len(qwen)}, GigaChat {len(giga)}, "
        f"both {len(qwen & giga)}, GigaChat only {len(giga - qwen)}"
    )
    print(
        f"Numeric matches: {len(first)} tasks, selected {len(point)}, "
        f"shared with Proof {len(proof & point)}, incorrect functions {rejected}"
    )
