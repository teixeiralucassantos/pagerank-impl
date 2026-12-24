"""PageRank - built from scratch - ranks the nodes of a directed
graph by solving, via power iteration, for the stationary
distribution of a "random surfer" who mostly follows outgoing
links and occasionally jumps to a uniformly random page.

## The update rule, read as a random surfer

Each node's new rank is `(1-damping)/N + damping * (incoming_sum +
dangling_sum/N)`: with probability `1-damping` the surfer jumps to
a uniformly random page (`(1-damping)/N` to each); otherwise, with
probability `damping`, they follow a link - either an actual
incoming link from some page `m` (contributing `rank[m] /
out_degree[m]`, since `m` splits its rank equally among its own
outgoing links), or, if they happened to land on a dangling page
with no outgoing links at all, a uniformly random page instead
(`dangling_sum/N` to each, where `dangling_sum` is the total rank
currently held by dangling pages). Repeating this update converges
to the same stationary distribution regardless of the starting
ranks, because the process it describes is a well-behaved Markov
chain.

## Handling dangling nodes explicitly

A page with no outgoing links would otherwise just absorb rank
forever without passing any of it on, which is not what a random
surfer actually does - they don't get stuck, they jump elsewhere.
Tracking `dangling_sum` and redistributing it uniformly on every
iteration is what keeps the total rank conserved at 1.0 instead of
slowly leaking away into dangling pages.
"""

from __future__ import annotations

__all__ = ["pagerank"]


def pagerank(graph: dict, damping: float = 0.85, iterations: int = 200, tolerance: float = 1e-12) -> dict:
    """`graph` maps each node to a list of nodes it links to.
    Returns `{node: rank}` with ranks summing to (approximately) 1."""
    nodes = set(graph.keys())
    for targets in graph.values():
        nodes.update(targets)
    nodes = list(nodes)
    n = len(nodes)
    if n == 0:
        return {}

    out_degree = {node: len(graph.get(node, [])) for node in nodes}
    predecessors = {node: [] for node in nodes}
    for source, targets in graph.items():
        for target in targets:
            predecessors[target].append(source)

    rank = {node: 1.0 / n for node in nodes}

    for _iteration in range(iterations):
        dangling_sum = sum(rank[node] for node in nodes if out_degree[node] == 0)
        new_rank = {}
        for node in nodes:
            incoming_sum = sum(rank[m] / out_degree[m] for m in predecessors[node])
            new_rank[node] = (1 - damping) / n + damping * (incoming_sum + dangling_sum / n)

        diff = sum(abs(new_rank[node] - rank[node]) for node in nodes)
        rank = new_rank
        if diff < tolerance:
            break

    return rank
