"""Test suite for the scalednap Python package.

Mirrors the R test suite. The reference values in TestRParity were
generated with the R package `scalednap` (same C++ core): the two
bindings must agree bit-for-bit at equal master seed.
"""

import math
import random
import unittest

import scalednap

VERTEX = [1, 2, 3, 4, 5, 6, 7]
EDGES = [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 7)]


class TestMeasures(unittest.TestCase):
    """global_persistence / local_persistence sulle tre misure."""

    def test_global_persistence_nap(self):
        r = scalednap.global_persistence(VERTEX, edge_list=EDGES,
                                           membership=[0, 0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(r["score"], 0.7662337662337663, places=12)
        self.assertEqual(len(r["clusters_value"]), 2)
        self.assertAlmostEqual(sum(r["clusters_value"]), r["score"], places=12)

    def test_global_persistence_pp(self):
        r = scalednap.global_persistence(VERTEX, edge_list=EDGES,
                                           membership=[0, 0, 0, 0, 1, 1, 1],
                                           H0=None)
        # Persistence probability: ogni cluster in [0, 1].
        for s in r["clusters_value"]:
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 1.0)

    def test_global_persistence_whole_graph_pp_is_one(self):
        r = scalednap.global_persistence(VERTEX, edge_list=EDGES,
                                           membership=[0] * 7, H0=None)
        self.assertAlmostEqual(r["score"], 1.0, places=12)

    def test_local_persistence_consistency(self):
        gp = scalednap.global_persistence(VERTEX, edge_list=EDGES,
                                            membership=[0, 0, 0, 0, 1, 1, 1])
        lp1 = scalednap.local_persistence(VERTEX, edge_list=EDGES,
                                            cluster=[1, 1, 1, 1, 0, 0, 0])
        lp2 = scalednap.local_persistence(VERTEX, edge_list=EDGES,
                                            cluster=[0, 0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(lp1, gp["clusters_value"][0], places=12)
        self.assertAlmostEqual(lp2, gp["clusters_value"][1], places=12)

    def test_alpha_nap_between(self):
        # alpha-NAP con alpha in (0,1] scala NAP per (s_tot/S)^alpha < 1.
        nap = scalednap.local_persistence(VERTEX, edge_list=EDGES,
                                            cluster=[1, 1, 1, 1, 0, 0, 0], H0=0)
        anap = scalednap.local_persistence(VERTEX, edge_list=EDGES,
                                             cluster=[1, 1, 1, 1, 0, 0, 0], H0=0.5)
        self.assertLess(anap, nap)
        self.assertGreater(anap, 0.0)

    def test_weights_change_score(self):
        r1 = scalednap.global_persistence(VERTEX, edge_list=EDGES,
                                            membership=[0, 0, 0, 0, 1, 1, 1])
        r2 = scalednap.global_persistence(VERTEX, edge_list=EDGES,
                                            weights=[10, 1, 1, 1, 1, 1, 1, 1, 1],
                                            membership=[0, 0, 0, 0, 1, 1, 1])
        self.assertNotAlmostEqual(r1["score"], r2["score"], places=6)


class TestClusterMilano(unittest.TestCase):

    def test_basic_result_structure(self):
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       collect_stats=True)
        self.assertEqual(sorted(r.keys()),
                         ["clusters_value", "iterations",
                          "levels_per_iteration", "membership", "score", "seed",
                          "seed_winning", "winning_restart"])
        self.assertEqual(sum(r["levels_per_iteration"]), len(r["iterations"]))
        self.assertEqual(len(r["membership"]), len(VERTEX))
        self.assertTrue(min(r["membership"]) == 0)
        self.assertAlmostEqual(sum(r["clusters_value"]), r["score"], places=12)
        self.assertGreaterEqual(len(r["iterations"]), 1)

    def test_score_matches_global_persistence(self):
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42)
        gp = scalednap.global_persistence(VERTEX, edge_list=EDGES,
                                            membership=r["membership"])
        self.assertAlmostEqual(r["score"], gp["score"], places=12)

    def test_reproducibility_fixed_seed(self):
        r1 = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=123,
                                        n_restarts=4)
        r2 = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=123,
                                        n_restarts=4)
        self.assertEqual(r1["membership"], r2["membership"])
        self.assertEqual(r1["score"], r2["score"])
        self.assertEqual(r1["seed_winning"], r2["seed_winning"])

    def test_random_seed_reported_and_reproducible(self):
        r1 = scalednap.cluster_milano(VERTEX, edge_list=EDGES)  # seed casuale
        self.assertIsInstance(r1["seed"], int)
        self.assertGreater(r1["seed"], 0)
        r2 = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=r1["seed"])
        self.assertEqual(r1["membership"], r2["membership"])

    def test_multi_restart_monotone(self):
        # Piu' restart non possono peggiorare lo score (stesso master).
        r1 = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                        n_restarts=1)
        r5 = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                        n_restarts=5)
        self.assertGreaterEqual(r5["score"], r1["score"] - 1e-12)
        self.assertGreaterEqual(r5["winning_restart"], 0)
        self.assertLess(r5["winning_restart"], 5)

    def test_seed_winning_roundtrip(self):
        # Il seed vincente (str) ripassato come seed riproduce il vincitore.
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       n_restarts=5)
        self.assertIsInstance(r["seed_winning"], str)
        self.assertTrue(r["seed_winning"].isdigit())
        direct = scalednap.cluster_milano(VERTEX, edge_list=EDGES,
                                            seed=r["seed_winning"])
        self.assertEqual(direct["membership"], r["membership"])
        self.assertEqual(direct["score"], r["score"])
        self.assertEqual(direct["seed_winning"], r["seed_winning"])
        self.assertIsNone(direct["seed"])  # nessun master con seed diretto

    def test_membership_start_partition(self):
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES,
                                       membership=[0, 0, 0, 0, 1, 1, 1], seed=42)
        self.assertEqual(len(r["membership"]), 7)

    def test_hogwild_parallel_runs(self):
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       num_threads=2, collect_stats=True)
        self.assertEqual(len(r["membership"]), 7)
        self.assertTrue(math.isfinite(r["score"]))

    def test_h0_sweep_runs(self):
        for h0 in [None, 0, 0.1, 0.5, 1.0]:
            r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, H0=h0, seed=42)
            self.assertTrue(math.isfinite(r["score"]), f"H0={h0}")


class TestRParity(unittest.TestCase):
    """Parita' bit-a-bit con il package R (stesso core C++, stesso master).

    Valori di riferimento generati con:
      R: cluster_milano(c(1:7), edge_list=el, seed=42L, n_restarts=5L, ...)
    sul grafo VERTEX/EDGES di questo file. In R le comunita' e i restart sono
    numerati da 1, in Python da 0.
    """

    def test_nap_seed42(self):
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       n_restarts=5)
        self.assertEqual(r["membership"], [0, 0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(r["score"], 0.766233766233766, places=14)
        self.assertEqual(r["winning_restart"], 0)
        self.assertEqual(r["seed_winning"], "13679457532755275413")

    def test_alpha_nap_seed99(self):
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, H0=0.5,
                                       seed=99, n_restarts=3)
        self.assertEqual(r["membership"], [0, 0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(r["score"], 0.524949176626186, places=14)
        self.assertEqual(r["seed_winning"], "4824385676517010403")

    def test_pp_seed7(self):
        r = scalednap.cluster_milano(VERTEX, edge_list=EDGES, H0=None, seed=7)
        self.assertAlmostEqual(r["score"], 1.766233766233766, places=14)
        self.assertEqual(r["seed_winning"], "7191089600892374487")


class TestErrors(unittest.TestCase):

    def assertRaisesMessage(self, fragment, fn, *args, **kwargs):
        with self.assertRaises(ValueError) as ctx:
            fn(*args, **kwargs)
        self.assertIn(fragment, str(ctx.exception))

    def test_duplicated_vertex(self):
        self.assertRaisesMessage("duplicated",
                                 scalednap.cluster_milano,
                                 [1, 1, 2], edge_list=[(1, 2)])

    def test_edge_not_in_vertex(self):
        self.assertRaisesMessage("not belonging",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=[(1, 99)])

    def test_bad_edge_shape(self):
        self.assertRaisesMessage("pairs",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=[(1, 2, 3)])

    def test_negative_weight(self):
        self.assertRaisesMessage("positive finite",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES,
                                 weights=[-1] + [1] * 8)

    def test_invalid_weights_rejected(self):
        # zero, negative, infinite and NaN weights are errors, in every function
        bad_values = [0.0, -1.0, float("inf"), float("nan")]
        for bad in bad_values:
            w = [bad] + [1] * 8
            self.assertRaisesMessage("positive finite", scalednap.cluster_milano,
                                     VERTEX, edge_list=EDGES, weights=w)
            self.assertRaisesMessage("positive finite", scalednap.global_persistence,
                                     VERTEX, edge_list=EDGES, weights=w,
                                     membership=[1] * 7)
            self.assertRaisesMessage("positive finite", scalednap.local_persistence,
                                     VERTEX, edge_list=EDGES, weights=w,
                                     cluster=[1, 1, 1, 0, 0, 0, 0])

    def test_non_integer_labels_rejected(self):
        bad = [0.7, 0, 0, 0, 1, 1, 1]
        self.assertRaisesMessage("integer", scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, membership=bad)
        self.assertRaisesMessage("integer", scalednap.global_persistence,
                                 VERTEX, edge_list=EDGES, membership=bad)
        self.assertRaisesMessage("only 0 and 1", scalednap.local_persistence,
                                 VERTEX, edge_list=EDGES,
                                 cluster=[1, 1, 1, 1, 0.5, 0, 0])

    def test_weights_out_of_range_rejected(self):
        mem = [0, 0, 0, 0, 1, 1, 1]
        for x in (1e308, 1e300, 1e-310, 1e-302):
            w = [x] * len(EDGES)
            for call in (lambda: scalednap.cluster_milano(VERTEX, EDGES, w, seed=1),
                         lambda: scalednap.global_persistence(VERTEX, EDGES, w, mem),
                         lambda: scalednap.local_persistence(VERTEX, EDGES, w, mem)):
                with self.assertRaisesRegex(ValueError, "between 1e-300 and 1e300"):
                    call()

    def test_scale_of_the_weights(self):
        for h0 in (None, 0, 0.5, 1):
            ref = scalednap.cluster_milano(VERTEX, EDGES, H0=h0, seed=1)
            for scale in (2.0**-990, 2.0**990):
                res = scalednap.cluster_milano(VERTEX, EDGES, [scale] * len(EDGES),
                                               H0=h0, seed=1)
                self.assertEqual(res["membership"], ref["membership"])
                self.assertAlmostEqual(res["score"], ref["score"], places=12)

    def test_invalid_weights_rejected_by_the_engine(self):
        # the C++ layer checks the weights too, whatever the caller
        from scalednap import _core, _prepare_graph
        _, (vertex, src, dst, _) = _prepare_graph(VERTEX, EDGES, None)
        for bad in [0.0, -1.0, float("inf"), float("nan")]:
            with self.assertRaises(ValueError) as ctx:
                _core.global_persistence(vertex, src, dst, [bad] + [1.0] * 8,
                                         [1] * 7, 0.0)
            self.assertIn("finite numbers > 0", str(ctx.exception))

    def test_wrong_weights_length(self):
        self.assertRaisesMessage("length",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, weights=[1, 2])

    def test_membership_wrong_length(self):
        self.assertRaisesMessage("agree on length",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, membership=[1, 2])

    def test_h0_out_of_range(self):
        self.assertRaisesMessage("H0",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, H0=1.5)
        self.assertRaisesMessage("H0",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, H0=True)

    def test_negative_seed(self):
        self.assertRaisesMessage("non-negative",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, seed=-1)

    def test_non_digit_string_seed(self):
        self.assertRaisesMessage("digit string",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, seed="abc123")

    def test_direct_seed_with_restarts(self):
        self.assertRaisesMessage("n_restarts must be 1",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, seed="12345",
                                 n_restarts=3)

    def test_bad_n_restarts(self):
        self.assertRaisesMessage("positive integer",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, n_restarts=0)

    def test_bad_tol(self):
        self.assertRaisesMessage("tol",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, tol=-0.1)

    def test_bad_num_threads(self):
        self.assertRaisesMessage("num_threads",
                                 scalednap.cluster_milano,
                                 VERTEX, edge_list=EDGES, num_threads=0)

    def test_bad_cluster_values(self):
        self.assertRaisesMessage("only 0 and 1",
                                 scalednap.local_persistence,
                                 VERTEX, edge_list=EDGES,
                                 cluster=[2, 0, 0, 0, 0, 0, 0])

    def test_cluster_wrong_length(self):
        self.assertRaisesMessage("length",
                                 scalednap.local_persistence,
                                 VERTEX, edge_list=EDGES, cluster=[1, 0])

    def test_missing_membership(self):
        self.assertRaisesMessage("membership is required",
                                 scalednap.global_persistence,
                                 VERTEX, edge_list=EDGES)


class TestGraphObjects(unittest.TestCase):
    """Input networkx (se disponibile): duck-typing, nessuna dipendenza."""

    def test_networkx_roundtrip(self):
        try:
            import networkx as nx
        except ImportError:
            self.skipTest("networkx not installed")
        g = nx.Graph()
        g.add_edges_from(EDGES)
        r_g = scalednap.cluster_milano(g, seed=42)
        r_l = scalednap.cluster_milano(VERTEX, edge_list=EDGES, seed=42)
        self.assertEqual(r_g["score"], r_l["score"])

    def test_directed_graph_rejected(self):
        try:
            import networkx as nx
        except ImportError:
            self.skipTest("networkx not installed")
        g = nx.DiGraph()
        g.add_edge(1, 2)
        with self.assertRaises(ValueError):
            scalednap.cluster_milano(g)


class TestDocumentedBehaviour(unittest.TestCase):
    """What the documentation states about the measures and the input."""

    MEM = [0, 0, 0, 0, 1, 1, 1]

    def test_formulas(self):
        total = 2.0 * len(EDGES)
        for h0 in (None, 0, 0.5, 1):
            expected = []
            for c in (0, 1):
                inside = {v for v, m in zip(VERTEX, self.MEM) if m == c}
                w = sum(u in inside and v in inside for u, v in EDGES)
                s = sum((u in inside) + (v in inside) for u, v in EDGES)
                value = 2 * w / s
                if h0 is not None:
                    value = (value - s / total) * (s / total) ** h0
                expected.append(value)
            r = scalednap.global_persistence(VERTEX, EDGES, membership=self.MEM, H0=h0)
            for a, b in zip(r["clusters_value"], expected):
                self.assertAlmostEqual(a, b, places=12)
            self.assertAlmostEqual(r["score"], sum(expected), places=12)

    def test_empty_cluster_is_zero(self):
        for h0 in (None, 0, 0.5, 1):
            r = scalednap.global_persistence(VERTEX, EDGES, H0=h0,
                                             membership=[0, 0, 0, 0, 2, 2, 2])
            self.assertEqual(r["clusters_value"][1], 0.0)
            self.assertEqual(scalednap.local_persistence(
                VERTEX, EDGES, cluster=[0] * 7, H0=h0), 0.0)

    def test_self_loops_ignored_parallel_edges_rejected(self):
        a = scalednap.global_persistence(VERTEX, EDGES, membership=self.MEM)
        b = scalednap.global_persistence(VERTEX, EDGES + [(1, 1)], membership=self.MEM)
        self.assertEqual(a, b)
        names = "abcdefg"
        edges = [(names[u - 1], names[v - 1]) for u, v in EDGES]
        with self.assertRaises(ValueError) as ctx:
            scalednap.cluster_milano(names, edges + [("b", "a")])
        self.assertIn("repeated edge at vertex 'a'", str(ctx.exception))

    def test_numpy_scalars(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")
        a = scalednap.cluster_milano(VERTEX, EDGES, seed=3, n_restarts=2, H0=0.5,
                                     membership=self.MEM)
        b = scalednap.cluster_milano(np.array(VERTEX), np.array(EDGES),
                                     seed=np.int64(3), n_restarts=np.int32(2),
                                     H0=np.float32(0.5), max_level=np.int64(0),
                                     num_threads=np.int64(1),
                                     weights=np.ones(len(EDGES)),
                                     membership=np.array(self.MEM, dtype=float))
        self.assertEqual(a, b)
        for clu in (np.array(self.MEM) == 0, [m == 0 for m in self.MEM]):
            self.assertEqual(
                scalednap.local_persistence(VERTEX, EDGES, cluster=clu),
                scalednap.local_persistence(VERTEX, EDGES, cluster=[1, 1, 1, 1, 0, 0, 0]))

    def test_labels_index_the_cluster_values(self):
        V, E = _planted_graph()
        V = V + [1000]                                   # an isolated vertex
        for h0 in (None, 0, 0.5, 1):
            r = scalednap.cluster_milano(V, E, H0=h0, seed=4, collect_stats=True)
            mem, val = r["membership"], r["clusters_value"]
            self.assertEqual(sorted(set(mem)), list(range(len(val))))
            gp = scalednap.global_persistence(V, E, membership=mem, H0=h0)
            for k, value in enumerate(val):
                cluster = [m == k for m in mem]
                self.assertAlmostEqual(value, scalednap.local_persistence(
                    V, E, cluster=cluster, H0=h0), places=12)
                self.assertAlmostEqual(value, gp["clusters_value"][k], places=12)

    def test_result_is_a_valid_starting_partition(self):
        V, E = _planted_graph()
        r = scalednap.cluster_milano(V, E, H0=0.5, seed=4)
        again = scalednap.cluster_milano(V, E, H0=0.5, seed=9, membership=r["membership"])
        self.assertEqual(again["membership"], r["membership"])   # fixed point
        self.assertEqual(again["levels_per_iteration"], [1])
        singletons = scalednap.cluster_milano(V, E, H0=0.5, seed=4,
                                              membership=range(len(V)))
        self.assertEqual(singletons, r)

    def test_label_range(self):
        for bad in ([-1, 0, 0, 0, 1, 1, 1], [None] * 7, ["0"] * 7,
                    [float("nan")] * 7, [float("inf")] * 7):
            for f in (scalednap.cluster_milano, scalednap.global_persistence):
                with self.assertRaises(ValueError) as ctx:
                    f(VERTEX, EDGES, membership=bad)
                self.assertIn("non-negative integer", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            scalednap.cluster_milano(VERTEX, EDGES, membership=[7, 0, 0, 0, 1, 1, 1])
        self.assertIn("between 0 and 6", str(ctx.exception))

    def test_any_hashable_vertex(self):
        ref = scalednap.cluster_milano(VERTEX, EDGES, seed=1)
        for rename in (str, float, lambda v: ("node", v), lambda v: v * 10**15):
            vertex = [rename(v) for v in VERTEX]
            edges = [(rename(u), rename(v)) for u, v in EDGES]
            self.assertEqual(scalednap.cluster_milano(vertex, edges, seed=1), ref)
        # 1 and "1" are different vertices
        r = scalednap.cluster_milano(["1", "2", 1, 2], [("1", "2"), (1, 2)], seed=1)
        self.assertEqual(r["membership"], [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            scalednap.cluster_milano([[1], [2]], [([1], [2])])

    def test_iterators(self):
        ref = scalednap.cluster_milano(VERTEX, EDGES, seed=1)
        self.assertEqual(ref, scalednap.cluster_milano(
            iter(VERTEX), iter(EDGES), weights=(1 for _ in EDGES), seed=1))

    def test_empty_inputs(self):
        r = scalednap.cluster_milano([], [], seed=1)
        self.assertEqual((r["membership"], r["score"]), ([], 0.0))
        r = scalednap.cluster_milano(VERTEX, [], seed=1)
        self.assertEqual((r["membership"], r["score"]), (list(range(7)), 0.0))

    def test_type_information(self):
        import pathlib
        import typing
        self.assertTrue((pathlib.Path(scalednap.__file__).parent / "py.typed").exists())
        hints = typing.get_type_hints(scalednap.cluster_milano)["return"]
        r = scalednap.cluster_milano(VERTEX, EDGES, seed=1)
        self.assertEqual(set(typing.get_type_hints(hints)), set(r))


class TestGraphObjects(unittest.TestCase):
    """networkx, igraph and pandas inputs (skipped if not installed)."""

    W = [100] + [1] * 8

    def check(self, graph, weighted):
        w = self.W if weighted else None
        for h0 in (None, 0, 0.5):
            self.assertEqual(
                scalednap.cluster_milano(graph, H0=h0, seed=1),
                scalednap.cluster_milano(VERTEX, EDGES, weights=w, H0=h0, seed=1))
        mem = [0, 0, 0, 0, 1, 1, 1]
        self.assertEqual(scalednap.global_persistence(graph, membership=mem),
                         scalednap.global_persistence(VERTEX, EDGES, weights=w, membership=mem))
        self.assertEqual(scalednap.local_persistence(graph, cluster=mem),
                         scalednap.local_persistence(VERTEX, EDGES, weights=w, cluster=mem))
        self.assertEqual(                       # the argument prevails
            scalednap.local_persistence(graph, cluster=mem, weights=[2] * 9),
            scalednap.local_persistence(VERTEX, EDGES, cluster=mem, weights=[2] * 9))

    def test_networkx(self):
        try:
            import networkx as nx
        except ImportError:
            self.skipTest("networkx not available")
        g = nx.Graph()
        g.add_nodes_from(VERTEX)
        g.add_edges_from(EDGES)
        self.check(g, False)
        for (u, v), w in zip(EDGES, self.W):
            g[u][v]["weight"] = w
        self.check(g, True)
        for bad in (nx.DiGraph(EDGES), nx.MultiGraph(EDGES + [(1, 2)])):
            with self.assertRaises(ValueError):
                scalednap.cluster_milano(bad)

    def test_igraph(self):
        try:
            import igraph as ig
        except ImportError:
            self.skipTest("igraph not available")
        g = ig.Graph(n=7, edges=[(u - 1, v - 1) for u, v in EDGES])
        self.check(g, False)
        g.vs["name"] = list("abcdefg")
        g.es["weight"] = self.W
        self.check(g, True)
        with self.assertRaises(ValueError):
            scalednap.cluster_milano(ig.Graph(n=2, edges=[(0, 1)], directed=True))

    def test_pandas(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not available")
        ref = scalednap.cluster_milano(VERTEX, EDGES, weights=self.W, seed=1)
        d = pd.DataFrame(EDGES, columns=["from", "to"])
        d["w"] = self.W
        self.assertEqual(ref, scalednap.cluster_milano(
            pd.Series(VERTEX), d[["from", "to"]], weights=d["w"], seed=1))
        with self.assertRaises(ValueError):
            scalednap.cluster_milano(VERTEX, d)


def _planted_graph(seed=1, k=4, s=20, p_in=0.3, p_out=0.08):
    """Planted partition: k groups of s vertices (fixed RNG seed)."""
    rng = random.Random(seed)
    n = k * s
    edges = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)
             if rng.random() < (p_in if (i - 1) // s == (j - 1) // s else p_out)]
    return list(range(1, n + 1)), edges


def _improving_moves(vertex, edges, membership, h0, tol):
    """Single-vertex moves into a neighbouring community whose gain, computed
    with global_persistence (independent of the optimiser), exceeds tol."""
    def score(m):
        return scalednap.global_persistence(vertex, edge_list=edges,
                                            membership=m, H0=h0)["score"]
    pos = {v: i for i, v in enumerate(vertex)}
    nbrs = {v: set() for v in vertex}
    for u, v in edges:
        nbrs[u].add(v)
        nbrs[v].add(u)
    base = score(membership)
    count = 0
    for v in vertex:
        i = pos[v]
        for c in {membership[pos[w]] for w in nbrs[v]} - {membership[i]}:
            m2 = list(membership)
            m2[i] = c
            if score(m2) - base > tol:
                count += 1
    return count


def _communities_connected(vertex, edges, membership):
    pos = {v: i for i, v in enumerate(vertex)}
    nbrs = {v: set() for v in vertex}
    for u, v in edges:
        if membership[pos[u]] == membership[pos[v]]:
            nbrs[u].add(v)
            nbrs[v].add(u)
    for c in set(membership):
        members = [v for v in vertex if membership[pos[v]] == c]
        seen, stack = {members[0]}, [members[0]]
        while stack:
            for w in nbrs[stack.pop()]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        if len(seen) != len(members):
            return False
    return True


class TestFixedPoint(unittest.TestCase):
    """Milano ripetuto fino al punto fisso: ottimo locale per spostamenti di un
    vertice, comunita' connesse, contabilita' delle iterazioni coerente."""

    @classmethod
    def setUpClass(cls):
        cls.V, cls.E = _planted_graph()

    def run_milano(self, **kw):
        return scalednap.cluster_milano(self.V, edge_list=self.E, **kw)

    def test_connected_local_optimum(self):
        tol = 1e-6
        for h0 in (None, 0, 0.5, 0.9, 1):
            for ml in (0, 1):
                r = self.run_milano(H0=h0, seed=3, tol=tol, max_level=ml)
                self.assertEqual(_improving_moves(self.V, self.E, r["membership"], h0, tol), 0)
                self.assertTrue(_communities_connected(self.V, self.E, r["membership"]))
                gp = scalednap.global_persistence(self.V, edge_list=self.E,
                                                  membership=r["membership"], H0=h0)
                self.assertAlmostEqual(r["score"], gp["score"], places=9)
                lpi = r["levels_per_iteration"]
                self.assertGreaterEqual(len(lpi), 1)
                self.assertEqual(sum(lpi), len(r["iterations"]))
                # l'ultima iterazione certifica: un livello, uno sweep senza spostamenti
                self.assertEqual(lpi[-1], 1)
                self.assertEqual(r["iterations"][-1], 1)

    def test_ties(self):
        # Spostamenti alla pari a meno dell'arrotondamento (H0 = 1 e' la modularita'):
        # con questi semi un'iterazione finisce con lo score della precedente; deve
        # proseguire fino a uno sweep senza spostamenti, non fermarsi li'.
        edges = [(0, 2), (0, 5), (0, 9), (1, 2), (2, 6), (2, 10), (3, 6), (3, 10),
                 (4, 7), (4, 11), (5, 8), (5, 12), (6, 12), (9, 12), (10, 11)]
        for s in ("10", "12", "28", "38", "40"):
            r = scalednap.cluster_milano(list(range(13)), edge_list=edges, H0=1, seed=s)
            self.assertEqual(_improving_moves(list(range(13)), edges, r["membership"], 1, 1e-12), 0)
            self.assertEqual((r["levels_per_iteration"][-1], r["iterations"][-1]), (1, 1))

    def test_threads(self):
        for h0 in (None, 0, 0.5, 1):
            r = self.run_milano(H0=h0, seed=3, n_restarts=2, num_threads=2)
            self.assertEqual(_improving_moves(self.V, self.E, r["membership"], h0, 1e-12), 0)
            self.assertTrue(_communities_connected(self.V, self.E, r["membership"]))
            self.assertEqual((r["levels_per_iteration"][-1], r["iterations"][-1]), (1, 1))

    def test_not_vacuous(self):
        # qualche esecuzione richiede lavoro oltre la prima iterazione
        n_iter = [len(self.run_milano(H0=0.5, seed=s)["levels_per_iteration"])
                  for s in range(1, 11)]
        self.assertTrue(any(k >= 3 for k in n_iter))

    def test_every_restart(self):
        for h0 in (0, 0.5, 1):
            r = self.run_milano(H0=h0, seed=11, n_restarts=4, tol=1e-6)
            self.assertEqual(_improving_moves(self.V, self.E, r["membership"], h0, 1e-6), 0)
            self.assertTrue(_communities_connected(self.V, self.E, r["membership"]))

    def test_reproducible(self):
        r1 = self.run_milano(H0=0.9, seed=5, n_restarts=3)
        r2 = self.run_milano(H0=0.9, seed=5, n_restarts=3)
        self.assertEqual(r1, r2)
        r3 = self.run_milano(H0=0.9, seed=r1["seed_winning"])
        for key in ("membership", "score", "levels_per_iteration"):
            self.assertEqual(r3[key], r1[key])


if __name__ == "__main__":
    unittest.main(verbosity=2)
