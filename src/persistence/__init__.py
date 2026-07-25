"""persistence — community detection by persistence maximisation.

Python bindings for the Milano algorithm C++20 core. The same core powers
the command-line tool and the R package `persistence`: given the same
master seed, the three interfaces produce bit-identical results.

Quality measures (selected by ``H0``):

* ``H0=None`` — persistence probability of a cluster;
* ``H0=0``    — null-adjusted persistence (NAP);
* ``H0`` in (0, 1] — scaled null-adjusted persistence (Scaled-NAP,
  sNAP_alpha) with scaling exponent alpha equal to ``H0``.

Public functions: :func:`cluster_milano`, :func:`global_persistence`,
:func:`local_persistence`.
"""

from persistence import _core

__all__ = ["cluster_milano", "global_persistence", "local_persistence"]
__version__ = "0.1.0"


# ---------------------------------------------------------------------------
# Input normalisation helpers
# ---------------------------------------------------------------------------

def _is_graph_object(x):
    """True if x looks like a networkx or igraph graph (duck typing)."""
    return (hasattr(x, "nodes") and hasattr(x, "edges")) or \
           (hasattr(x, "vs") and hasattr(x, "get_edgelist"))


def _extract_from_graph(x):
    """Extract (vertex, edge_list, weights) from a networkx/igraph object.

    Mirrors .extract_from_igraph in the R package. No hard dependency:
    the graph libraries are only touched through their public attributes.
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
            vertex = [str(i + 1) for i in range(x.vcount())]
            edge_list = [(str(u + 1), str(v + 1)) for u, v in x.get_edgelist()]
        else:
            vertex = list(names)
            edge_list = [(vertex[u], vertex[v]) for u, v in x.get_edgelist()]
        weights = x.es["weight"] if "weight" in x.es.attributes() else None
        return vertex, edge_list, weights

    raise ValueError("'x' must be a vertex sequence, a networkx graph or an igraph graph.")


def _normalize_vertex(vertex):
    """Coerce vertices to str (as the R package does) and check duplicates."""
    try:
        out = [v if isinstance(v, str) else str(v) for v in vertex]
    except TypeError:
        raise ValueError("vertex must be a sequence.") from None
    if len(set(out)) != len(out):
        raise ValueError("vertex contains duplicated values.")
    return out


def _normalize_edges(edge_list, vertex_set):
    """Split an iterable of (u, v) pairs into two str lists, validating."""
    src, dst = [], []
    try:
        pairs = list(edge_list)
    except TypeError:
        raise ValueError("edge_list must be a sequence of (u, v) pairs.") from None
    for pair in pairs:
        try:
            u, v = pair
        except (TypeError, ValueError):
            raise ValueError("edge_list must be a sequence of (u, v) pairs.") from None
        u = u if isinstance(u, str) else str(u)
        v = v if isinstance(v, str) else str(v)
        if u not in vertex_set or v not in vertex_set:
            raise ValueError("edge_list contains values not belonging to vertex.")
        src.append(u)
        dst.append(v)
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
    return out


def _validate_h0(H0):
    """NULL/None -> persistence probability; 0 -> NAP; (0,1] -> Scaled-NAP."""
    if H0 is None:
        return None
    if isinstance(H0, bool) or not isinstance(H0, (int, float)):
        raise ValueError("H0 must be None (persistence probability) or a single "
                         "numeric value between 0 and 1.")
    H0 = float(H0)
    if H0 != H0 or H0 < 0 or H0 > 1:
        raise ValueError("H0 must be None (persistence probability) or a single "
                         "numeric value between 0 and 1.")
    return H0


def _validate_membership(membership, n):
    if membership is None:
        return list(range(1, n + 1))
    try:
        out = [int(m) for m in membership]
    except (TypeError, ValueError):
        raise ValueError("membership must be a sequence of positive integers.") from None
    if len(out) != n:
        raise ValueError("membership and vertex must agree on length.")
    if any(m != v for m, v in zip(out, membership) if isinstance(v, float)):
        raise ValueError("membership must contain integer cluster labels.")
    if min(out) < 1 or max(out) > n:
        raise ValueError(f"membership values must be between 1 and {n}.")
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def cluster_milano(x, edge_list=None, weights=None, membership=None, H0=0,
                   seed=None, n_restarts=1, tol=None, max_level=0,
                   num_threads=1, collect_stats=False):
    """Vertex partition with maximum global scaled null-adjusted persistence.

    Polymorphic input: ``x`` is either a sequence of vertex identifiers
    (accompanied by ``edge_list``) or a networkx / igraph graph object.

    Parameters
    ----------
    x : sequence or graph
        Vertex identifiers (int or str), or an undirected graph object.
    edge_list : sequence of (u, v) pairs
        Graph edges; each endpoint must appear in ``x``. Ignored (must be
        None) when ``x`` is a graph object.
    weights : sequence of float, optional
        Positive edge weights. Defaults to 1 for every edge.
    membership : sequence of int, optional
        Starting partition, 1-based labels: ``membership[i] = k`` if vertex
        ``i`` belongs to cluster ``C_k``. Defaults to singletons.
    H0 : None or float in [0, 1], default 0
        Quality measure: None = persistence probability; 0 = null-adjusted
        persistence (NAP); a value in (0, 1] = scaled null-adjusted
        persistence (Scaled-NAP, sNAP_alpha) with scaling exponent alpha equal to ``H0``.
    seed : None, int or str, default None
        Two forms are accepted. An ``int`` is the *master seed*: None or 0
        draws a random master (reported in the result); a positive value
        makes the run fully reproducible — the seeds of the individual
        restarts are derived deterministically in C++ (SplitMix64 mixing,
        identical to the command-line tool and the R package). A digit
        ``str`` (e.g. the ``seed_winning`` field of a previous result) is an
        *exact 64-bit seed* used as-is, with no derivation: it reproduces
        that single restart and requires ``n_restarts=1``.
    n_restarts : int, default 1
        Number of independent restarts; the best partition is returned.
    tol : float, optional
        Stopping tolerance. None (default) selects an adaptive threshold.
    max_level : int, default 0
        Maximum number of coarsening levels; 0 = run until convergence.
    num_threads : int, default 1
        1 = deterministic sequential mode; > 1 enables the lock-free
        parallel mode (Hogwild!), which is NOT deterministic even for a
        fixed seed.
    collect_stats : bool, default False
        If True, per-cluster scores are returned in ``clusters_value``.

    Returns
    -------
    dict with keys
        ``membership`` (list of int, 1-based cluster labels),
        ``score`` (float),
        ``clusters_value`` (list of float, or None unless ``collect_stats``),
        ``iterations`` (list of int, move-node sweeps per coarsening level),
        ``seed`` (int master seed, or None when an exact seed string was used),
        ``winning_restart`` (int, 1-based index of the winning restart),
        ``seed_winning`` (str, exact 64-bit seed of the winning restart;
        pass it back as ``seed`` to reproduce that single run).
    """
    if _is_graph_object(x):
        if edge_list is not None:
            raise ValueError("edge_list must be None when 'x' is a graph object.")
        x, edge_list, g_weights = _extract_from_graph(x)
        if weights is None:
            weights = g_weights

    vertex = _normalize_vertex(x)
    n = len(vertex)
    if edge_list is None:
        raise ValueError("edge_list is required when 'x' is a vertex sequence.")
    src, dst = _normalize_edges(edge_list, set(vertex))
    w = _normalize_weights(weights, len(src))
    mem = _validate_membership(membership, n)
    h0 = _validate_h0(H0)

    # Seed: due forme (int master / str seed esatto), come nel package R.
    if seed is not None:
        if isinstance(seed, str):
            if not seed.isdigit():
                raise ValueError("character seed must be a single digit string "
                                 "(e.g. the seed_winning field of a previous run).")
        elif isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be a single non-negative integer "
                             "(master seed) or a digit string (exact 64-bit seed).")
        elif seed < 0:
            raise ValueError("seed must be a single non-negative integer "
                             "(master seed) or a digit string (exact 64-bit seed).")
        elif seed >= 2**64:
            raise ValueError("numeric seed exceeds 64 bits.")

    if isinstance(n_restarts, bool) or not isinstance(n_restarts, int) or n_restarts < 1:
        raise ValueError("n_restarts must be a single positive integer.")
    if isinstance(seed, str) and n_restarts != 1:
        raise ValueError("a character seed identifies a single exact restart: "
                         "n_restarts must be 1 (use a numeric master seed for "
                         "multi-restart).")

    if tol is not None:
        try:
            tol = float(tol)
        except (TypeError, ValueError):
            raise ValueError("tol must be a single positive numeric value, or None.") from None
        if tol != tol or tol <= 0:
            raise ValueError("tol must be a single positive numeric value, or None.")

    if max_level is None:
        max_level = 0
    if isinstance(max_level, bool) or not isinstance(max_level, int) or max_level < 0:
        raise ValueError("max_level must be a single non-negative integer.")

    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise ValueError("num_threads must be a single positive integer.")

    if not isinstance(collect_stats, bool):
        raise ValueError("collect_stats must be a single logical value (True or False).")

    return _core.cluster_milano(vertex, src, dst, w, mem, h0, seed,
                                n_restarts, tol, max_level, num_threads,
                                collect_stats)


def global_persistence(x, edge_list=None, weights=None, membership=None, H0=0):
    """Global persistence of a partition (sum of per-cluster local scores).

    Parameters mirror :func:`cluster_milano`; ``membership`` is required.

    Returns
    -------
    dict with keys ``score`` (float) and ``clusters_value`` (list of float;
    a NaN entry means cluster ``C_k`` is empty in the input membership).
    """
    if _is_graph_object(x):
        if edge_list is not None:
            raise ValueError("edge_list must be None when 'x' is a graph object.")
        x, edge_list, g_weights = _extract_from_graph(x)
        if weights is None:
            weights = g_weights

    vertex = _normalize_vertex(x)
    if edge_list is None:
        raise ValueError("edge_list is required when 'x' is a vertex sequence.")
    src, dst = _normalize_edges(edge_list, set(vertex))
    w = _normalize_weights(weights, len(src))
    h0 = _validate_h0(H0)

    if membership is None:
        raise ValueError("membership is required.")
    try:
        mem = [int(m) for m in membership]
    except (TypeError, ValueError):
        raise ValueError("membership must contain positive integer cluster "
                         "labels (>= 1).") from None
    if len(mem) != len(vertex):
        raise ValueError("membership and vertex must agree on length.")
    if any(m < 1 for m in mem):
        raise ValueError("membership must contain positive integer cluster labels (>= 1).")

    return _core.global_persistence(vertex, src, dst, w, mem, h0)


def local_persistence(x, edge_list=None, weights=None, cluster=None, H0=0):
    """Persistence of a single cluster, given its binary incidence vector.

    Parameters mirror :func:`cluster_milano`; ``cluster`` is the 0/1
    incidence vector of the cluster (``cluster[i] = 1`` iff vertex ``i``
    belongs to it).

    Returns
    -------
    float: the persistence probability (``H0=None``), the null-adjusted
    persistence NAP (``H0=0``) or the scaled null-adjusted persistence
    Scaled-NAP (sNAP_alpha, ``H0`` in (0, 1], alpha = ``H0``).
    """
    if _is_graph_object(x):
        if edge_list is not None:
            raise ValueError("edge_list must be None when 'x' is a graph object.")
        x, edge_list, g_weights = _extract_from_graph(x)
        if weights is None:
            weights = g_weights

    vertex = _normalize_vertex(x)
    if edge_list is None:
        raise ValueError("edge_list is required when 'x' is a vertex sequence.")
    src, dst = _normalize_edges(edge_list, set(vertex))
    w = _normalize_weights(weights, len(src))
    h0 = _validate_h0(H0)

    if cluster is None:
        raise ValueError("cluster is required.")
    try:
        clu = [int(bool(c)) if isinstance(c, bool) else int(c) for c in cluster]
    except (TypeError, ValueError):
        raise ValueError("cluster must be a binary (0/1) vector.") from None
    if len(clu) != len(vertex):
        raise ValueError(f"cluster must have length {len(vertex)}.")
    if any(c not in (0, 1) for c in clu):
        raise ValueError("cluster must contain only 0 and 1.")

    return _core.local_persistence(vertex, src, dst, w, clu, h0)
