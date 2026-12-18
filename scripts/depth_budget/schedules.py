"""Depth schedules for the glimpse x depth budget study.

A schedule is a tuple of per-glimpse depths K_t, e.g. (8, 8, 16, 16): glimpse t runs K_t
blocks. Its cost is ``sum(K)`` block evaluations (inference time is close to proportional
to it, see the README). Families:

* ``uniform``  every K in 4..16, 1..10 glimpses (all glimpses the same K)
* ``pos4``     every 4-glimpse schedule over K in {4, 8, 12, 16} (256), read out after 2, 3, 4
* ``shape``    n in {3, 4, 5, 6, 8} glimpses, budget in {32, 48, 64} blocks, spread over the
               glimpses as flat / up / down / ends / middle / first / last
"""

from __future__ import annotations

import itertools

KMIN, KMAX, NMAX = 4, 16, 10
BUDGETS = (32, 48, 64)
SHAPES = ("flat", "up", "down", "ends", "middle", "first", "last")


def uniform() -> list[tuple[int, ...]]:
    return [(k,) * n for k in range(KMIN, KMAX + 1) for n in range(1, NMAX + 1)]


def pos4() -> list[tuple[int, ...]]:
    ks = (4, 8, 12, 16)
    return [s for n in (2, 3, 4) for s in itertools.product(ks, repeat=n)]


def _weights(shape: str, n: int) -> list[float]:
    xs = [t / (n - 1) for t in range(n)]
    return {
        "flat": [1.0] * n,
        "up": xs,
        "down": [1 - x for x in xs],
        "ends": [abs(2 * x - 1) for x in xs],
        "middle": [1 - abs(2 * x - 1) for x in xs],
        "first": [1.0] + [0.0] * (n - 1),
        "last": [0.0] * (n - 1) + [1.0],
    }[shape]


def shaped(shape: str, n: int, budget: int) -> tuple[int, ...] | None:
    """``budget`` blocks over ``n`` glimpses: every glimpse gets KMIN, the rest is spread by
    the shape's weights, capped at KMAX (overflow goes to the others, by weight, then evenly).
    Rounded so the total is exact. None if the budget does not fit n glimpses."""
    if not n * KMIN <= budget <= n * KMAX:
        return None
    w = _weights(shape, n)
    alloc = [float(KMIN)] * n
    extra = float(budget - n * KMIN)
    open_ = set(range(n))
    while extra > 1e-9 and open_:
        ws = {i: w[i] for i in open_}
        tot = sum(ws.values())
        if tot <= 0:
            ws, tot = {i: 1.0 for i in open_}, float(len(open_))
        give = {i: extra * ws[i] / tot for i in open_}
        extra = 0.0
        for i, g in give.items():
            room = KMAX - alloc[i]
            alloc[i] += min(g, room)
            if g >= room:
                extra += g - room
                open_.discard(i)
    fl = [int(a) for a in alloc]
    rest = budget - sum(fl)
    for i in sorted(range(n), key=lambda i: (alloc[i] - fl[i], -i), reverse=True)[:rest]:
        fl[i] += 1
    assert sum(fl) == budget and all(KMIN <= k <= KMAX for k in fl), (shape, n, budget, fl)
    return tuple(fl)


def shape_table() -> dict[tuple[str, int, int], tuple[int, ...]]:
    out = {}
    for shape in SHAPES:
        for n in (3, 4, 5, 6, 8):
            for b in BUDGETS:
                s = shaped(shape, n, b)
                if s is not None:
                    out[(shape, n, b)] = s
    return out


def family(name: str) -> list[tuple[int, ...]]:
    if name == "uniform":
        return uniform()
    if name == "pos4":
        return pos4()
    if name == "shape":
        return sorted(set(shape_table().values()))
    raise ValueError(name)


def trie_cost(schedules: list[tuple[int, ...]]) -> int:
    """Blocks per image to read out every schedule, sharing common prefixes."""
    prefixes = {s[:i] for s in schedules for i in range(1, len(s) + 1)}
    return sum(p[-1] for p in prefixes)


def key(s: tuple[int, ...]) -> str:
    return "-".join(map(str, s))
