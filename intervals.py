"""Independent exact tests and paired two-way bootstrap for the APSDA paper."""

import numpy as np

SEEDS = (31, 37, 41, 43, 47, 53, 59, 61)


def infer(family, value, ordered):
    included = sorted(ordered)
    specs = [
        ("direct", a, b)
        for a, b in [
            ("proof", "base"),
            ("proof", "point"),
            ("canonical", "reference"),
            ("canonical", "sample"),
            ("clean", "numeric"),
        ]
    ] + [(v, "proof", "base") for v in ("plain", "changed", "direct")]
    out = []
    for j, (view, a, b) in enumerate(specs):
        metric = "proof" if j == 7 else "point"
        ix = included if j == 7 else sorted(family)

        def matrix(m, view=view, metric=metric, ix=ix):
            return np.array(
                [
                    [
                        int(value[i, view, m, 0 if m == "base" else s][metric])
                        for s in SEEDS
                    ]
                    for i in ix
                ]
            )

        pair = matrix(a) - matrix(b)
        group = np.unique([family[i] for i in ix], return_inverse=True)[1]
        sizes = np.bincount(group)
        totals = np.zeros((len(sizes), 8), dtype=np.int64)
        np.add.at(totals, group, pair)
        family_effects = totals.sum(axis=1).tolist()
        magnitudes = [abs(k) for k in family_effects if k]
        observed = abs(sum(family_effects))
        # Count assignments by the sum of magnitudes carrying the minus sign.
        freq = [1] + [0] * sum(magnitudes)
        end = 0
        for k in magnitudes:
            for u in range(end, -1, -1):
                freq[u + k] += freq[u]
            end += k
        tails = sum(c for u, c in enumerate(freq) if abs(end - 2 * u) >= observed)
        signs = 1 << len(magnitudes)
        assert sum(freq) == signs
        rng1, rng2 = np.random.default_rng(20261219), np.random.default_rng(20261220)
        values = []
        for _ in range(100):
            block = rng1.integers(len(sizes), size=(100, len(sizes)))
            seeds = rng2.integers(8, size=(100, 8))
            tmp = totals[block].sum(axis=1)
            effects = np.take_along_axis(tmp, seeds, axis=1).mean(axis=1)
            values.extend(100 * effects / sizes[block].sum(axis=1))
        lo, hi = np.percentile(values, [2.5, 97.5])
        diff = 100 * pair.mean()
        out.append(
            {
                "first": a,
                "second": b,
                "view": view,
                "n": len(ix),
                "families": len(sizes),
                "positive": sum(t > 0 for t in family_effects),
                "negative": sum(t < 0 for t in family_effects),
                "endpoint": metric,
                "delta_pp": float(diff),
                "ci": [float(lo), float(hi)],
                "tails": tails,
                "signs": signs,
                "p": tails / signs,
            }
        )
    current = 0
    for pos, index in enumerate(sorted(range(8), key=lambda j: out[j]["p"])):
        current = min(1.0, max(current, out[index]["p"] * (8 - pos)))
        out[index]["holm"] = current
    match = out[-1]
    assert (match["positive"], match["negative"], match["tails"], match["signs"]) == (
        28,
        1,
        16,
        536870912,
    )
    return out
