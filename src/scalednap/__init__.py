"""scalednap: community detection by persistence maximisation.

Python bindings for the Milano algorithm C++20 core. The same core powers the
R package `scalednap`: with one thread, the same master seed gives the same
partition in the two packages. Communities are numbered from 0 here and from 1
in R.

Quality measures (selected by ``H0``). For a cluster C, let w(C) be the total
weight of the edges with both endpoints in C, s(C) the sum of the strengths
(weighted degrees) of its vertices and S the sum of the strengths of all the
vertices. The value of C is:

* ``H0=None``: persistence probability, 2 w(C) / s(C);
* ``H0=0``: null-adjusted persistence (NAP), 2 w(C) / s(C) - s(C) / S;
* ``H0`` in (0, 1]: scaled null-adjusted persistence (Scaled-NAP, sNAP_alpha)
  with scaling exponent alpha equal to ``H0``,
  (2 w(C) / s(C) - s(C) / S) (s(C) / S)^alpha.

The value of a cluster with s(C) = 0 (empty, or made of isolated vertices) is
0. The value of a partition is the sum of the values of its clusters; with
``H0=1`` it is the modularity.

The graph is undirected and simple: each edge is listed once, in either
direction, and a repeated edge is an error. Self-loops are ignored. The sum of
the edge weights must be between 1e-300 and 1e300.

Public functions: :func:`cluster_milano`, :func:`global_persistence`,
:func:`local_persistence`.
"""

from __future__ import annotations

import math
import numbers
import operator
import re
from typing import Any, Iterable, List, Optional, TypedDict, Union

from . import _core

__all__ = ["cluster_milano", "global_persistence", "local_persistence"]
__version__ = "2.0.0"


class MilanoResult(TypedDict):
    """Dictionary returned by :func:`cluster_milano`."""

    membership: List[int]
    score: float
    clusters_value: Optional[List[float]]
    iterations: List[int]
    seed: Optional[int]
    winning_restart: int
    seed_winning: str
    levels_per_iteration: List[int]


class PersistenceResult(TypedDict):
    """Dictionary returned by :func:`global_persistence`."""

    score: float
    clusters_value: List[float]


# ---------------------------------------------------------------------------
# Input normalisation helpers
# ---------------------------------------------------------------------------

def _is_graph_object(x):
    """True if x looks like a networkx or igraph graph (duck typing)."""
    return (hasattr(x, "nodes") and hasattr(x, "edges")) or \
           (hasattr(x, "vs") and hasattr(x, "get_edgelist"))


def _extract_from_graph(x):
    """Extract (vertex, edge_list, weights) from a networkx/igraph object.

    No hard dependency: the graph libraries are only touched through their
    public attributes.
    """
    if hasattr(x, "is_directed") and callable(x.is_directed) and x.is_directed():
        raise ValueError("The graph 'x' must be undirected.")

    if hasattr(x, "nodes") and hasattr(x, "edges"):           # networkx
        vertex = list(x.nodes())
        edge_list = []
        weights = []
        has_weight = False
        for u, v, data in x.edges(data=True):
            edge_list.append((u, v))
            w = data.get("weight") if isinstance(data, dict) else None
            if w is not None:
                has_weight = True
            weights.append(w)
        if has_weight:
            if any(w is None for w in weights):
                raise ValueError("all edges must have a 'weight' attribute, or none.")
        else:
            weights = None
        return vertex, edge_list, weights

    if hasattr(x, "vs") and hasattr(x, "get_edgelist"):        # igraph
        names = x.vs["name"] if "name" in x.vs.attributes() else None
        if names is None:
            vertex = list(range(x.vcount()))
            edge_list = x.get_edgelist()
        else:
            vertex = list(names)
            edge_list = [(vertex[u], vertex[v]) for u, v in x.get_edgelist()]
        weights = x.es["weight"] if "weight" in x.es.attributes() else None
        return vertex, edge_list, weights

    raise ValueError("'x' must be a vertex sequence, a networkx graph or an igraph graph.")


def _vertex_index(vertex):
    """Position of each vertex. Identifiers are compared as dictionary keys."""
    try:
        vertex = list(vertex)
    except TypeError:
        raise ValueError("vertex must be a sequence.") from None
    try:
        index = {v: i for i, v in enumerate(vertex)}
    except TypeError:
        raise ValueError("vertex identifiers must be hashable.") from None
    if len(index) != len(vertex):
        raise ValueError("vertex contains duplicated values.")
    return vertex, index


def _edge_positions(edge_list, index):
    """Positions of the endpoints of the edges, as two lists."""
    if hasattr(edge_list, "columns") and hasattr(edge_list, "iloc"):   # pandas
        if len(edge_list.columns) != 2:
            raise ValueError("edge_list must be a sequence of (u, v) pairs.")
        edge_list = zip(edge_list.iloc[:, 0], edge_list.iloc[:, 1])
    src, dst = [], []
    try:
        pairs = iter(edge_list)
    except TypeError:
        raise ValueError("edge_list must be a sequence of (u, v) pairs.") from None
    for pair in pairs:
        try:
            u, v = pair
        except (TypeError, ValueError):
            raise ValueError("edge_list must be a sequence of (u, v) pairs.") from None
        try:
            src.append(index[u])
            dst.append(index[v])
        except (KeyError, TypeError):
            raise ValueError("edge_list contains values not belonging to vertex.") from None
    return src, dst


def _normalize_weights(weights, n_edges):
    if weights is None:
        return [1.0] * n_edges
    try:
        out = [float(w) for w in weights]
    except (TypeError, ValueError):
        raise ValueError("weights must be a vector.") from None
    if len(out) != n_edges:
        raise ValueError(f"weights must have length {n_edges}.")
    if any(w != w or w in (float("inf"), float("-inf")) or w <= 0 for w in out):
        raise ValueError("weights must be positive finite values.")
    # Beyond these bounds the strengths, their sum or its inverse leave the
    # range of double precision.
    if out and not 1e-300 <= sum(out) <= 1e300:
        raise ValueError("the sum of the weights must be between 1e-300 and 1e300: "
                         "rescale them.")
    return out


def _as_int(value):
    """Integer argument (int or numpy integer, not bool), or None if it is not."""
    if isinstance(value, bool):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def _as_label(value):
    """Cluster label: an integer, or a real number with an integer value."""
    if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        value = float(value)
        if not value.is_integer():
            raise ValueError("not an integer")
        return int(value)
    return operator.index(value)


def _validate_h0(H0):
    """NULL/None -> persistence probability; 0 -> NAP; (0,1] -> Scaled-NAP."""
    if H0 is None:
        return None
    if isinstance(H0, bool) or not isinstance(H0, numbers.Real):
        raise ValueError("H0 must be None (persistence probability) or a single "
                         "numeric value between 0 and 1.")
    H0 = float(H0)
    if H0 != H0 or H0 < 0 or H0 > 1:
        raise ValueError("H0 must be None (persistence probability) or a single "
                         "numeric value between 0 and 1.")
    return H0


def _validate_labels(membership, n):
    """Integer cluster labels >= 0, one per vertex."""
    try:
        out = [_as_label(m) for m in membership]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("membership must contain non-negative integer cluster "
                         "labels.") from None
    if len(out) != n:
        raise ValueError("membership and vertex must agree on length.")
    if any(m < 0 for m in out):
        raise ValueError("membership must contain non-negative integer cluster "
                         "labels.")
    return out


def _validate_cluster(cluster, n):
    """0/1 (or boolean) incidence vector, one entry per vertex."""
    try:
        values = list(cluster)
    except TypeError:
        raise ValueError("cluster must be a binary (0/1) vector.") from None
    if len(values) != n:
        raise ValueError(f"cluster must have length {n}.")
    out = []
    for c in values:
        if c == 1:
            out.append(1)
        elif c == 0:
            out.append(0)
        else:
            raise ValueError("cluster must contain only 0 and 1.")
    return out


def _prepare_graph(x, edge_list, weights):
    """Vertices and the (names, sources, targets, weights) of the C++ module.

    The C++ module identifies the vertices by strings: it receives their
    positions, so that any hashable identifier can be used.
    """
    if _is_graph_object(x):
        if edge_list is not None:
            raise ValueError("edge_list must be None when 'x' is a graph object.")
        x, edge_list, g_weights = _extract_from_graph(x)
        if weights is None:
            weights = g_weights
    elif edge_list is None:
        raise ValueError("edge_list is required when 'x' is a vertex sequence.")
    vertex, index = _vertex_index(x)
    src, dst = _edge_positions(edge_list, index)
    w = _normalize_weights(weights, len(src))
    names = [str(i) for i in range(len(vertex))]
    return vertex, (names, [names[i] for i in src], [names[i] for i in dst], w)


def _run_core(function, vertex, *args):
    """Calls the C++ module, reporting its errors in terms of the input."""
    try:
        return function(*args)
    except ValueError as error:
        message = re.sub(r"^\S*\.(cpp|h):\d+: ", "", str(error))
        found = re.search(r"parallel edge at vertex (\d+)", message)
        if found:
            message = (f"edge_list contains a repeated edge at vertex "
                       f"{vertex[int(found.group(1))]!r}: the graph must be simple.")
        raise ValueError(message) from None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def cluster_milano(x: Any,
                   edge_list: Optional[Iterable[Any]] = None,
                   weights: Optional[Iterable[float]] = None,
                   membership: Optional[Iterable[int]] = None,
                   H0: Optional[float] = 0,
                   seed: Union[int, str, None] = None,
                   n_restarts: int = 1,
                   tol: Optional[float] = None,
                   max_level: Optional[int] = 0,
                   num_threads: int = 1,
                   collect_stats: bool = False) -> MilanoResult:
    """Community detection by persistence maximisation.

    Finds a vertex partition of an undirected graph that maximises a
    persistence-based quality measure, with the Milano local-search
    algorithm: the persistence probability, the null-adjusted persistence
    (NAP) or the scaled null-adjusted persistence (Scaled-NAP), as selected by
    ``H0``. The algorithm is a heuristic: the partition returned is a local
    optimum whose communities are connected, not necessarily the global
    optimum.

    The move-node phase moves single vertices into neighbouring communities
    while the gain exceeds the threshold (``tol``); then every community
    that is no longer connected is split into its connected components (this
    never lowers the measure), and the two steps are repeated until a check
    splits nothing. Only then is the graph coarsened, and the same procedure is
    repeated on the aggregated graph until no level changes the partition:
    every level is aggregated as a local optimum whose communities are
    connected in the original graph.

    This multi-level pass is repeated, starting each time from the partition
    it returned, until the partition no longer changes (fixed point). In the
    last iteration a full move-node sweep of the original graph moved no
    vertex and nothing had to be split, so the returned partition is a local
    optimum with respect to moving a single vertex into a neighbouring
    community (up to ``tol`` and to the rounding of floating-point
    arithmetic) and all its communities are connected, whatever
    ``num_threads``. The iterations after the first one re-examine only the
    vertices near the last moves after an initial full sweep. Every restart
    is run to its fixed point before the best one is selected.

    Parameters
    ----------
    x : sequence or graph
        Vertex identifiers (int, str or any hashable object), without
        repetitions, or an undirected networkx / igraph graph.
    edge_list : sequence of (u, v) pairs, or DataFrame with two columns
        Graph edges; each endpoint must be equal to an element of ``x``. It
        must be None when ``x`` is a graph object.
    weights : sequence of float, optional
        Edge weights, finite and > 0 (zero, negative, infinite or NaN
        weights are an error), in the order of the edges. Defaults to the edge
        attribute ``weight`` of the graph object, if present, and to 1
        otherwise.
    membership : sequence of int, optional
        Starting partition: ``membership[i] = k`` if vertex ``i`` belongs to
        cluster ``k``, with ``k`` between 0 and the number of vertices minus
        1. Defaults to singletons.
    H0 : None or float in [0, 1], default 0
        Quality measure: None = persistence probability; 0 = null-adjusted
        persistence (NAP); a value in (0, 1] = scaled null-adjusted
        persistence (Scaled-NAP, sNAP_alpha) with scaling exponent alpha
        equal to ``H0``. The formulas are in the documentation of the module.
    seed : None, int or str, default None
        Two forms are accepted. An ``int`` is the *master seed*. If it is
        positive and ``num_threads=1``, the run is fully reproducible: the
        seeds of the individual restarts are derived deterministically from
        the master (SplitMix64 mixing, as in the R package). None or 0 draws
        a random master, reported in the result. A digit ``str`` (e.g. the
        ``seed_winning`` field of a previous result) is an *exact 64-bit
        seed* used as it is, with no derivation: it reproduces that single
        restart and requires ``n_restarts=1``.
    n_restarts : int, default 1
        Number of independent restarts; the best partition is returned.
    tol : float, optional
        Minimum gain of a move (>= 0). None (default) means 0: a vertex moves
        only if the score strictly increases.
    max_level : int, default 0
        Maximum number of move-node sweeps performed in each move-node phase
        (at each coarsening level of each iteration). It does not limit the
        number of levels. 0 (or None) = sweeps are repeated until no vertex
        moves. The fixed point is still reached (it only stops after a full
        sweep that moves no vertex).
    num_threads : int, default 1
        1 = deterministic sequential mode; > 1 enables the lock-free
        parallel mode (Hogwild!), which is NOT deterministic even for a
        fixed seed. At most the number of hardware threads is used.
    collect_stats : bool, default False
        If True, per-cluster scores are returned in ``clusters_value``.

    Returns
    -------
    dict with keys
        ``membership`` (list of int, the community of each vertex, numbered
        from 0, in the order of ``x``; for a graph object, in the order of
        its vertices: ``x.nodes()`` or ``x.vs``),
        ``score`` (float, the value of the measure for this partition),
        ``clusters_value`` (list of float, the value of each community, or None
        unless ``collect_stats``),
        ``iterations`` (list of int, move-node sweeps of each move-node
        phase, one per coarsening level, in order over all the iterations of
        the fixed point),
        ``seed`` (int master seed, or None when an exact seed string was used),
        ``winning_restart`` (int, index of the winning restart, from 0),
        ``seed_winning`` (str, exact 64-bit seed of the winning restart;
        pass it back as ``seed`` to reproduce that single run),
        ``levels_per_iteration`` (list of int, move-node phases of each
        iteration of the fixed point of the winning restart; its length is
        the number of iterations and its sum the length of ``iterations``).
    """
    vertex, graph = _prepare_graph(x, edge_list, weights)
    n = len(vertex)
    if membership is None:
        mem = list(range(n))
    else:
        mem = _validate_labels(membership, n)
        if any(m >= n for m in mem):
            raise ValueError(f"membership values must be between 0 and {n - 1}.")
    h0 = _validate_h0(H0)

    # Two forms: int (master seed) or digit string (exact 64-bit seed).
    if seed is not None:
        if isinstance(seed, str):
            if not (seed.isascii() and seed.isdigit()):
                raise ValueError("character seed must be a single digit string "
                                 "(e.g. the seed_winning field of a previous run).")
        else:
            seed = _as_int(seed)
            if seed is None or seed < 0:
                raise ValueError("seed must be a single non-negative integer "
                                 "(master seed) or a digit string (exact 64-bit seed).")
            if seed >= 2**64:
                raise ValueError("numeric seed exceeds 64 bits.")

    n_restarts = _as_int(n_restarts)
    if n_restarts is None or n_restarts < 1:
        raise ValueError("n_restarts must be a single positive integer.")
    if isinstance(seed, str) and n_restarts != 1:
        raise ValueError("a character seed identifies a single exact restart: "
                         "n_restarts must be 1 (use a numeric master seed for "
                         "multi-restart).")

    if tol is not None:
        try:
            tol = float(tol)
        except (TypeError, ValueError):
            raise ValueError("tol must be a single finite number >= 0, or None.") from None
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("tol must be a single finite number >= 0, or None.")

    if max_level is None:
        max_level = 0
    max_level = _as_int(max_level)
    if max_level is None or max_level < 0:
        raise ValueError("max_level must be a single non-negative integer.")

    num_threads = _as_int(num_threads)
    if num_threads is None or num_threads < 1:
        raise ValueError("num_threads must be a single positive integer.")

    if not isinstance(collect_stats, bool):
        raise ValueError("collect_stats must be a single logical value (True or False).")

    # The C++ module numbers communities and restarts from 1.
    result = _run_core(_core.cluster_milano, vertex, *graph, [m + 1 for m in mem],
                       h0, seed, n_restarts, tol, max_level, num_threads,
                       collect_stats)
    result["membership"] = [m - 1 for m in result["membership"]]
    result["winning_restart"] -= 1
    return result


def global_persistence(x: Any,
                       edge_list: Optional[Iterable[Any]] = None,
                       weights: Optional[Iterable[float]] = None,
                       membership: Optional[Iterable[int]] = None,
                       H0: Optional[float] = 0) -> PersistenceResult:
    """Value of a partition: the sum of the values of its clusters.

    Parameters
    ----------
    x : sequence or graph
        Vertex identifiers (int, str or any hashable object), without
        repetitions, or an undirected networkx / igraph graph.
    edge_list : sequence of (u, v) pairs, or DataFrame with two columns
        Graph edges; each endpoint must be equal to an element of ``x``. It
        must be None when ``x`` is a graph object.
    weights : sequence of float, optional
        Edge weights, finite and > 0 (zero, negative, infinite or NaN
        weights are an error), in the order of the edges. Defaults to the edge
        attribute ``weight`` of the graph object, if present, and to 1
        otherwise.
    membership : sequence of int
        Cluster of each vertex, in the order of ``x``: ``membership[i] = k`` if
        vertex ``i`` belongs to cluster ``k``, with ``k >= 0``. Required.
    H0 : None or float in [0, 1], default 0
        Quality measure: None = persistence probability; 0 = null-adjusted
        persistence (NAP); a value in (0, 1] = scaled null-adjusted
        persistence (Scaled-NAP, sNAP_alpha) with scaling exponent alpha
        equal to ``H0``. The formulas are in the documentation of the module.

    Returns
    -------
    dict with keys
        ``score`` (float, the value of the partition),
        ``clusters_value`` (list of float: element ``k`` is the value of
        cluster ``k``, up to the largest label in ``membership``; it is 0 for
        a label that no vertex has).
    """
    vertex, graph = _prepare_graph(x, edge_list, weights)
    n = len(vertex)
    h0 = _validate_h0(H0)

    if membership is None:
        raise ValueError("membership is required.")
    mem = _validate_labels(membership, n)
    return _run_core(_core.global_persistence, vertex, *graph,
                     [m + 1 for m in mem], h0)


def local_persistence(x: Any,
                      edge_list: Optional[Iterable[Any]] = None,
                      weights: Optional[Iterable[float]] = None,
                      cluster: Optional[Iterable[int]] = None,
                      H0: Optional[float] = 0) -> float:
    """Value of a single cluster, given its incidence vector.

    Parameters
    ----------
    x : sequence or graph
        Vertex identifiers (int, str or any hashable object), without
        repetitions, or an undirected networkx / igraph graph.
    edge_list : sequence of (u, v) pairs, or DataFrame with two columns
        Graph edges; each endpoint must be equal to an element of ``x``. It
        must be None when ``x`` is a graph object.
    weights : sequence of float, optional
        Edge weights, finite and > 0 (zero, negative, infinite or NaN
        weights are an error), in the order of the edges. Defaults to the edge
        attribute ``weight`` of the graph object, if present, and to 1
        otherwise.
    cluster : sequence of 0/1 or bool
        Incidence vector, in the order of ``x``: ``cluster[i] = 1`` if vertex
        ``i`` belongs to the cluster, 0 otherwise. Required.
    H0 : None or float in [0, 1], default 0
        Quality measure: None = persistence probability; 0 = null-adjusted
        persistence (NAP); a value in (0, 1] = scaled null-adjusted
        persistence (Scaled-NAP, sNAP_alpha) with scaling exponent alpha
        equal to ``H0``. The formulas are in the documentation of the module.

    Returns
    -------
    float: the persistence probability (``H0=None``), the null-adjusted
    persistence NAP (``H0=0``) or the scaled null-adjusted persistence
    Scaled-NAP (sNAP_alpha, ``H0`` in (0, 1], alpha = ``H0``).
    """
    vertex, graph = _prepare_graph(x, edge_list, weights)
    n = len(vertex)
    h0 = _validate_h0(H0)

    if cluster is None:
        raise ValueError("cluster is required.")
    clu = _validate_cluster(cluster, n)
    return _run_core(_core.local_persistence, vertex, *graph, clu, h0)
