"""Test suite for the persistence Python package.

Mirrors R/test_persistence.R. The reference values in TestRParity were
generated with the R package `persistence` (same C++ core): the two
bindings must agree bit-for-bit at equal master seed.
"""

import math
import unittest

import persistence

VERTEX = [1, 2, 3, 4, 5, 6, 7]
EDGES = [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 7)]


class TestMeasures(unittest.TestCase):
    """global_persistence / local_persistence sulle tre misure."""

    def test_global_persistence_nap(self):
        r = persistence.global_persistence(VERTEX, edge_list=EDGES,
                                           membership=[1, 1, 1, 1, 2, 2, 2])
        self.assertAlmostEqual(r["score"], 0.7662337662337663, places=12)
        self.assertEqual(len(r["clusters_value"]), 2)
        self.assertAlmostEqual(sum(r["clusters_value"]), r["score"], places=12)

    def test_global_persistence_pp(self):
        r = persistence.global_persistence(VERTEX, edge_list=EDGES,
                                           membership=[1, 1, 1, 1, 2, 2, 2],
                                           H0=None)
        # Persistence probability: ogni cluster in [0, 1].
        for s in r["clusters_value"]:
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 1.0)

    def test_global_persistence_whole_graph_pp_is_one(self):
        r = persistence.global_persistence(VERTEX, edge_list=EDGES,
                                           membership=[1] * 7, H0=None)
        self.assertAlmostEqual(r["score"], 1.0, places=12)

    def test_local_persistence_consistency(self):
        gp = persistence.global_persistence(VERTEX, edge_list=EDGES,
                                            membership=[1, 1, 1, 1, 2, 2, 2])
        lp1 = persistence.local_persistence(VERTEX, edge_list=EDGES,
                                            cluster=[1, 1, 1, 1, 0, 0, 0])
        lp2 = persistence.local_persistence(VERTEX, edge_list=EDGES,
                                            cluster=[0, 0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(lp1, gp["clusters_value"][0], places=12)
        self.assertAlmostEqual(lp2, gp["clusters_value"][1], places=12)

    def test_alpha_nap_between(self):
        # alpha-NAP con alpha in (0,1] scala NAP per (s_tot/S)^alpha < 1.
        nap = persistence.local_persistence(VERTEX, edge_list=EDGES,
                                            cluster=[1, 1, 1, 1, 0, 0, 0], H0=0)
        anap = persistence.local_persistence(VERTEX, edge_list=EDGES,
                                             cluster=[1, 1, 1, 1, 0, 0, 0], H0=0.5)
        self.assertLess(anap, nap)
        self.assertGreater(anap, 0.0)

    def test_weights_change_score(self):
        r1 = persistence.global_persistence(VERTEX, edge_list=EDGES,
                                            membership=[1, 1, 1, 1, 2, 2, 2])
        r2 = persistence.global_persistence(VERTEX, edge_list=EDGES,
                                            weights=[10, 1, 1, 1, 1, 1, 1, 1, 1],
                                            membership=[1, 1, 1, 1, 2, 2, 2])
        self.assertNotAlmostEqual(r1["score"], r2["score"], places=6)


class TestClusterMilano(unittest.TestCase):

    def test_basic_result_structure(self):
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       collect_stats=True)
        self.assertEqual(sorted(r.keys()),
                         ["clusters_value", "iterations", "membership",
                          "score", "seed", "seed_winning", "winning_restart"])
        self.assertEqual(len(r["membership"]), len(VERTEX))
        self.assertTrue(all(m >= 1 for m in r["membership"]))
        self.assertAlmostEqual(sum(r["clusters_value"]), r["score"], places=12)
        self.assertGreaterEqual(len(r["iterations"]), 1)

    def test_score_matches_global_persistence(self):
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42)
        gp = persistence.global_persistence(VERTEX, edge_list=EDGES,
                                            membership=r["membership"])
        self.assertAlmostEqual(r["score"], gp["score"], places=12)

    def test_reproducibility_fixed_seed(self):
        r1 = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=123,
                                        n_restarts=4)
        r2 = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=123,
                                        n_restarts=4)
        self.assertEqual(r1["membership"], r2["membership"])
        self.assertEqual(r1["score"], r2["score"])
        self.assertEqual(r1["seed_winning"], r2["seed_winning"])

    def test_random_seed_reported_and_reproducible(self):
        r1 = persistence.cluster_milano(VERTEX, edge_list=EDGES)  # seed casuale
        self.assertIsInstance(r1["seed"], int)
        self.assertGreater(r1["seed"], 0)
        r2 = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=r1["seed"])
        self.assertEqual(r1["membership"], r2["membership"])

    def test_multi_restart_monotone(self):
        # Piu' restart non possono peggiorare lo score (stesso master).
        r1 = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                        n_restarts=1)
        r5 = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                        n_restarts=5)
        self.assertGreaterEqual(r5["score"], r1["score"] - 1e-12)
        self.assertGreaterEqual(r5["winning_restart"], 1)
        self.assertLessEqual(r5["winning_restart"], 5)

    def test_seed_winning_roundtrip(self):
        # Il seed vincente (str) ripassato come seed riproduce il vincitore.
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       n_restarts=5)
        self.assertIsInstance(r["seed_winning"], str)
        self.assertTrue(r["seed_winning"].isdigit())
        direct = persistence.cluster_milano(VERTEX, edge_list=EDGES,
                                            seed=r["seed_winning"])
        self.assertEqual(direct["membership"], r["membership"])
        self.assertEqual(direct["score"], r["score"])
        self.assertEqual(direct["seed_winning"], r["seed_winning"])
        self.assertIsNone(direct["seed"])  # nessun master con seed diretto

    def test_membership_start_partition(self):
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES,
                                       membership=[1, 1, 1, 1, 2, 2, 2], seed=42)
        self.assertEqual(len(r["membership"]), 7)

    def test_hogwild_parallel_runs(self):
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       num_threads=2, collect_stats=True)
        self.assertEqual(len(r["membership"]), 7)
        self.assertTrue(math.isfinite(r["score"]))

    def test_h0_sweep_runs(self):
        for h0 in [None, 0, 0.1, 0.5, 1.0]:
            r = persistence.cluster_milano(VERTEX, edge_list=EDGES, H0=h0, seed=42)
            self.assertTrue(math.isfinite(r["score"]), f"H0={h0}")


class TestRParity(unittest.TestCase):
    """Parita' bit-a-bit con il package R (stesso core C++, stesso master).

    Valori di riferimento generati con:
      R: cluster_milano(c(1:7), edge_list=el, seed=42L, n_restarts=5L, ...)
    sul grafo VERTEX/EDGES di questo file.
    """

    def test_nap_seed42(self):
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42,
                                       n_restarts=5)
        self.assertEqual(r["membership"], [1, 1, 1, 1, 2, 2, 2])
        self.assertAlmostEqual(r["score"], 0.766233766233766, places=14)
        self.assertEqual(r["winning_restart"], 1)
        self.assertEqual(r["seed_winning"], "13679457532755275413")

    def test_alpha_nap_seed99(self):
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES, H0=0.5,
                                       seed=99, n_restarts=3)
        self.assertEqual(r["membership"], [1, 1, 1, 1, 2, 2, 2])
        self.assertAlmostEqual(r["score"], 0.524949176626186, places=14)
        self.assertEqual(r["seed_winning"], "4824385676517010403")

    def test_pp_seed7(self):
        r = persistence.cluster_milano(VERTEX, edge_list=EDGES, H0=None, seed=7)
        self.assertAlmostEqual(r["score"], 1.766233766233766, places=14)
        self.assertEqual(r["seed_winning"], "7191089600892374487")


class TestErrors(unittest.TestCase):

    def assertRaisesMessage(self, fragment, fn, *args, **kwargs):
        with self.assertRaises(ValueError) as ctx:
            fn(*args, **kwargs)
        self.assertIn(fragment, str(ctx.exception))

    def test_duplicated_vertex(self):
        self.assertRaisesMessage("duplicated",
                                 persistence.cluster_milano,
                                 [1, 1, 2], edge_list=[(1, 2)])

    def test_edge_not_in_vertex(self):
        self.assertRaisesMessage("not belonging",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=[(1, 99)])

    def test_bad_edge_shape(self):
        self.assertRaisesMessage("pairs",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=[(1, 2, 3)])

    def test_negative_weight(self):
        self.assertRaisesMessage("positive finite",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES,
                                 weights=[-1] + [1] * 8)

    def test_wrong_weights_length(self):
        self.assertRaisesMessage("length",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, weights=[1, 2])

    def test_membership_wrong_length(self):
        self.assertRaisesMessage("agree on length",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, membership=[1, 2])

    def test_membership_zero_label(self):
        self.assertRaisesMessage("between 1 and",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES,
                                 membership=[0, 1, 1, 1, 2, 2, 2])

    def test_h0_out_of_range(self):
        self.assertRaisesMessage("H0",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, H0=1.5)
        self.assertRaisesMessage("H0",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, H0=True)

    def test_negative_seed(self):
        self.assertRaisesMessage("non-negative",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, seed=-1)

    def test_non_digit_string_seed(self):
        self.assertRaisesMessage("digit string",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, seed="abc123")

    def test_direct_seed_with_restarts(self):
        self.assertRaisesMessage("n_restarts must be 1",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, seed="12345",
                                 n_restarts=3)

    def test_bad_n_restarts(self):
        self.assertRaisesMessage("positive integer",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, n_restarts=0)

    def test_bad_tol(self):
        self.assertRaisesMessage("tol",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, tol=-0.1)

    def test_bad_num_threads(self):
        self.assertRaisesMessage("num_threads",
                                 persistence.cluster_milano,
                                 VERTEX, edge_list=EDGES, num_threads=0)

    def test_bad_cluster_values(self):
        self.assertRaisesMessage("only 0 and 1",
                                 persistence.local_persistence,
                                 VERTEX, edge_list=EDGES,
                                 cluster=[2, 0, 0, 0, 0, 0, 0])

    def test_cluster_wrong_length(self):
        self.assertRaisesMessage("length",
                                 persistence.local_persistence,
                                 VERTEX, edge_list=EDGES, cluster=[1, 0])

    def test_missing_membership(self):
        self.assertRaisesMessage("membership is required",
                                 persistence.global_persistence,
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
        r_g = persistence.cluster_milano(g, seed=42)
        r_l = persistence.cluster_milano(VERTEX, edge_list=EDGES, seed=42)
        self.assertEqual(r_g["score"], r_l["score"])

    def test_directed_graph_rejected(self):
        try:
            import networkx as nx
        except ImportError:
            self.skipTest("networkx not installed")
        g = nx.DiGraph()
        g.add_edge(1, 2)
        with self.assertRaises(ValueError):
            persistence.cluster_milano(g)


if __name__ == "__main__":
    unittest.main(verbosity=2)
