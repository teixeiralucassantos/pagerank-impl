# pagerank-impl

PageRank - built entirely from scratch - ranks the nodes of a
directed graph by power iteration, converging to the stationary
distribution of a "random surfer" who mostly follows outgoing
links and occasionally jumps to a uniformly random page.

## Decisions worth knowing

- **The update rule, read as a random surfer**: each node's new
  rank is `(1-damping)/N + damping*(incoming_sum +
  dangling_sum/N)` - a random jump with probability `1-damping`,
  otherwise a followed link, either a real incoming one
  (`rank[m]/out_degree[m]` from each linking page `m`) or, from a
  dangling page with no outgoing links, a random jump too.
- **Handling dangling nodes explicitly**: a page with no outgoing
  links would otherwise just absorb rank forever without passing
  any on. Tracking `dangling_sum` and redistributing it uniformly
  every iteration keeps the total rank conserved at 1.0 instead of
  leaking away.

## Usage

```python
from pagerank_impl import pagerank

ranks = pagerank({
    "home": ["about", "blog"],
    "about": ["home"],
    "blog": ["home"],
})
# ranks == {"home": ..., "about": ..., "blog": ...}, summing to ~1
```

## Tests

`pytest` (8 tests, including known symmetric cases with exact
expected values) plus an end-to-end demo: a small-website
link-ranking scenario, a dangling-page scenario, and a 25-trial
randomized cross-check of the sum-to-one and non-negativity
invariants.

- `test_the_converged_ranks_are_a_fixed_point_of_the_update_rule`
  is the strongest available correctness check - applying the
  exact same update rule once more to the converged ranks must
  barely change them, confirming power iteration actually reached
  the rule's fixed point rather than just running out of
  iterations mid-drift.

## Known limitations

- Power iteration only - no closed-form linear-algebra solve, so
  very slowly converging graphs (ones with eigenvalue gaps close
  to zero) may need more iterations than the default to reach the
  requested tolerance.
- A disconnected or near-disconnected graph (with the damping
  factor doing all the work of connecting otherwise-unreachable
  components) can converge more slowly or distribute rank less
  intuitively than a well-connected one.
