import random

import pytest

from pagerank_impl import pagerank


class TestKnownSymmetricCases:
    def test_a_mutual_link_splits_rank_evenly(self):
        ranks = pagerank({"A": ["B"], "B": ["A"]})
        assert ranks["A"] == pytest.approx(0.5, abs=1e-6)
        assert ranks["B"] == pytest.approx(0.5, abs=1e-6)

    def test_a_three_node_cycle_splits_rank_evenly(self):
        ranks = pagerank({"A": ["B"], "B": ["C"], "C": ["A"]})
        assert all(r == pytest.approx(1 / 3, abs=1e-6) for r in ranks.values())


class TestHubRanking:
    def test_a_commonly_linked_hub_outranks_its_linkers(self):
        graph = {"A": ["D"], "B": ["D"], "C": ["D"], "D": ["A"]}
        ranks = pagerank(graph)
        assert ranks["D"] > ranks["A"] > ranks["B"]
        assert ranks["B"] == pytest.approx(ranks["C"], abs=1e-6)

    def test_ranks_sum_to_one(self):
        graph = {"A": ["D"], "B": ["D"], "C": ["D"], "D": ["A"]}
        ranks = pagerank(graph)
        assert sum(ranks.values()) == pytest.approx(1.0, abs=1e-6)


class TestDanglingNodesAndEdgeCases:
    def test_a_dangling_node_still_conserves_total_rank(self):
        ranks = pagerank({"A": ["B"]})
        assert sum(ranks.values()) == pytest.approx(1.0, abs=1e-6)

    def test_an_empty_graph_returns_an_empty_dict(self):
        assert pagerank({}) == {}


class TestFixedPointSelfConsistency:
    def test_the_converged_ranks_are_a_fixed_point_of_the_update_rule(self):
        """The core correctness property: applying the exact same
        update rule one more time to the converged ranks should
        barely change them at all, confirming the power iteration
        actually reached the rule's fixed point rather than just
        running out of iterations mid-drift."""
        graph = {"A": ["B", "C"], "B": ["C"], "C": ["A"]}
        ranks = pagerank(graph, iterations=500)
        n = len(ranks)
        out_degree = {node: len(graph.get(node, [])) for node in ranks}
        predecessors = {node: [] for node in ranks}
        for source, targets in graph.items():
            for target in targets:
                predecessors[target].append(source)

        dangling_sum = sum(ranks[node] for node in ranks if out_degree[node] == 0)
        new_ranks = {}
        for node in ranks:
            incoming = sum(ranks[m] / out_degree[m] for m in predecessors[node])
            new_ranks[node] = (1 - 0.85) / n + 0.85 * (incoming + dangling_sum / n)

        diff = sum(abs(new_ranks[node] - ranks[node]) for node in ranks)
        assert diff < 1e-6


class TestRandomStressInvariants:
    def test_ranks_always_sum_to_one_and_stay_non_negative(self):
        rng = random.Random(0)
        for _trial in range(20):
            n_nodes = rng.randint(3, 10)
            nodes = [f"n{i}" for i in range(n_nodes)]
            graph = {}
            for node in nodes:
                n_links = rng.randint(0, 3)
                graph[node] = rng.sample(nodes, min(n_links, n_nodes))

            ranks = pagerank(graph)
            assert sum(ranks.values()) == pytest.approx(1.0, abs=1e-6)
            assert all(r >= 0 for r in ranks.values())
