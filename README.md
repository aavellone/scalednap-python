# scalednap (Python)

Community detection by persistence maximisation (Milano algorithm).
Python bindings for the same C++20 core used by the command-line tool and
by the R package `scalednap`: given the same master seed, the three
interfaces find the same partition. Communities are numbered from 0 in Python
and from 1 in R.

## Measures (parameter `H0`)

| `H0`        | measure                                            |
|-------------|----------------------------------------------------|
| `None`      | persistence probability                            |
| `0` (default) | null-adjusted persistence (NAP)                  |
| `(0, 1]`    | scaled null-adjusted persistence (Scaled-NAP, sNAP_alpha), alpha = `H0` |

## Install

```bash
pip install scalednap
```

No runtime dependencies. Where no binary wheel is available, `pip` builds the
package from source, which requires a recent C++20 compiler and standard
library (for example GCC 13, Visual Studio 2022, or Xcode 14.3 on macOS 11 or
later).

## Usage

```python
import scalednap

vertex = [1, 2, 3, 4, 5, 6, 7]
edges = [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 7)]

res = scalednap.cluster_milano(vertex, edge_list=edges, seed=42, n_restarts=10)
res["membership"]       # community of each vertex, numbered from 0
res["score"]            # objective value
res["seed"]             # master seed (reproduces the whole experiment)
res["seed_winning"]     # exact 64-bit seed of the winning restart (str)

# Reproduce the single winning restart directly:
again = scalednap.cluster_milano(vertex, edge_list=edges, seed=res["seed_winning"])
assert again["membership"] == res["membership"]

# Score an existing partition:
scalednap.global_persistence(vertex, edge_list=edges,
                               membership=[0, 0, 0, 0, 1, 1, 1])
# Score a single cluster (binary incidence vector):
scalednap.local_persistence(vertex, edge_list=edges,
                              cluster=[1, 1, 1, 1, 0, 0, 0])
```

`networkx` and `igraph` graph objects are accepted directly in place of the
vertex/edge lists (no dependency: duck-typed). The weights are the edge
attribute `weight`, if present; the argument `weights` prevails over it. The
graph must be undirected, with no repeated edge; self-loops are ignored. The
labels follow the order of the vertices of the graph:

```python
import networkx as nx

G = nx.karate_club_graph()
res = scalednap.cluster_milano(G, H0=0.9, seed=42)
community = dict(zip(G, res["membership"]))   # vertex -> community
```

## Seeds and reproducibility

- `seed=<int>` is the **master seed**; restart seeds are derived in C++ via
  SplitMix64, identically to the CLI and to the R package. `None` or `0`
  draws a random master, reported in the result.
- `seed="<digits>"` is an **exact 64-bit seed** (e.g. `seed_winning` from a
  previous run), used as-is; requires `n_restarts=1`.
- `num_threads > 1` enables lock-free parallel local search (Hogwild!),
  which is *not* deterministic even at a fixed seed.

## Changes in version 2.0.0

- `cluster_milano` returns connected communities: at every level, a community
  that is no longer connected is split before the graph is aggregated.
- The algorithm is repeated from its own result until the partition no longer
  changes, so the partition returned is a local optimum with respect to moving
  a single vertex into a neighbouring community.
- **Communities are numbered from 0**, in the results and in the argument
  `membership` (from 1 in version 1), so that `clusters_value[k]` is the value
  of community `k`. `winning_restart` is numbered from 0 too.
- Vertices can be any hashable objects and are compared by equality: `1` and
  `"1"` are different vertices (they were the same in version 1).
- `edge_list` can be a pandas DataFrame with two columns.
- The package has type annotations.
- The result has a new key, `levels_per_iteration`.
- Results change with respect to version 1, also for the same `seed`: the
  algorithm and the random number generator are different.
- `tol` defaults to 0: a vertex moves only if the score strictly increases.
- `max_level` is the maximum number of sweeps of each move-node phase (version
  1 wrongly documented it as the number of aggregation levels).
- Edge weights must be finite and positive, with a sum between 1e-300 and
  1e300; any other weight is an error.
- Cluster labels and incidence vectors with non-integer values are an error
  (they were truncated); numpy scalars are accepted for every numeric argument.

## Tests

```bash
python -m unittest discover tests -v
```

## Authors

- Alessandro Avellone (University of Milano-Bicocca)
- Paolo Bartesaghi (University of Milan)
- Stefano Benati (University of Trento)
- Rosanna Grassi (University of Milano-Bicocca)
