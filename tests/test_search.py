import json
import math
import unittest

from app import page, settings, trace_svg
from experiments import benchmark, make_workload, percentile, recall, report
from hnsw import HNSW, squared_l2


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.index, self.queries, _ = make_workload(n=90, dim=4, queries=7)

    def test_distance_and_dimension(self):
        self.assertEqual(squared_l2([1, 2], [4, 6]), 25)
        with self.assertRaises(ValueError):
            squared_l2([1], [1, 2])

    def test_layers_are_nested_and_degree_bounded(self):
        index = self.index
        self.assertEqual(set(index.layers[0]), set(index.vectors))
        self.assertEqual(index.levels[index.entry], len(index.layers) - 1)
        for layer, graph in enumerate(index.layers):
            self.assertEqual(set(graph), {n for n, level in index.levels.items() if level >= layer})
            for node, links in graph.items():
                self.assertNotIn(node, links)
                self.assertTrue(links <= set(graph))
                self.assertLessEqual(len(links), index.m * (2 if layer == 0 else 1))

    def test_seed_repeats_graph_and_queries(self):
        another, queries, _ = make_workload(n=90, dim=4, queries=7)
        self.assertEqual(self.index.layers, another.layers)
        self.assertEqual(self.queries, queries)

    def test_wide_search_matches_exact_on_known_connected_fixture(self):
        for query in self.queries:
            self.assertEqual(self.index.search(query, 8, 100).neighbors, self.index.exact(query, 8).neighbors)

    def test_results_have_correct_actual_distances(self):
        query = self.queries[0]
        result = self.index.search(query, 5, 10, trace=True)
        self.assertEqual(result.neighbors, sorted(result.neighbors))
        self.assertTrue(result.trace)
        self.assertLessEqual(result.distance_evaluations, len(self.index.vectors))
        for distance, label in result.neighbors:
            self.assertEqual(distance, squared_l2(query, self.index.vectors[label]))

    def test_deleted_entry_can_still_bridge_search(self):
        self.index.mark_deleted(self.index.entry)
        result = self.index.search(self.queries[0], 5, 100)
        self.assertNotIn(self.index.entry, [n for _, n in result.neighbors])
        self.assertEqual(result.neighbors, self.index.exact(self.queries[0]).neighbors)

    def test_filter_uses_same_gold_eligibility(self):
        allow = lambda n: n % 11 == 0
        for node in range(0, 90, 9):
            self.index.mark_deleted(node)
        for query in self.queries:
            approximate = self.index.search(query, 5, 100, allow)
            exact = self.index.exact(query, 5, allow)
            self.assertEqual(approximate.neighbors, exact.neighbors)
            self.assertTrue(all(allow(n) and n not in self.index.deleted for _, n in approximate.neighbors))

    def test_post_filter_can_underfill_with_existing_matches(self):
        query = self.queries[0]
        nearest = {n for _, n in self.index.exact(query, 5).neighbors}
        allow = lambda n: n not in nearest
        self.assertEqual(self.index.search(query, 5, 100, allow, "post").neighbors, [])
        self.assertEqual(len(self.index.search(query, 5, 100, allow).neighbors), 5)

    def test_all_excluded_and_all_deleted(self):
        self.assertEqual(self.index.search(self.queries[0], allow=lambda _: False).neighbors, [])
        for node in self.index.vectors:
            self.index.mark_deleted(node)
        self.assertEqual(self.index.search(self.queries[0]).neighbors, [])
        self.assertEqual(self.index.exact(self.queries[0]).distance_evaluations, 0)

    def test_empty_and_fewer_than_k(self):
        index = HNSW(2)
        self.assertEqual(index.search([0, 0]).neighbors, [])
        index.add(1, [0, 0])
        self.assertEqual(index.search([0, 0], 5).neighbors, [(0, 1)])

    def test_duplicate_ties_use_label_order(self):
        index = HNSW(2)
        for node in [8, 3, 7, 1]:
            index.add(node, [1, 1])
        self.assertEqual(index.search([1,1], 3, 10).neighbors, [(0,1),(0,3),(0,7)])

    def test_invalid_input(self):
        for args in [(0,), (2, 1), (2, 4, 3)]:
            with self.assertRaises(ValueError):
                HNSW(*args)
        for vector in [[1,2], [math.nan]*4, [math.inf]*4]:
            with self.assertRaises(ValueError):
                self.index.search(vector)
        for k, ef in [(0, 10), (5, 4), (True, 10), (1, 1.2)]:
            with self.assertRaises(ValueError):
                self.index.search(self.queries[0], k, ef)
        with self.assertRaises(ValueError):
            self.index.add(0, [0]*4)
        with self.assertRaises(ValueError):
            self.index.search(self.queries[0], mode="hidden")
        with self.assertRaises(KeyError):
            self.index.mark_deleted(999)
        self.index.mark_deleted(0)
        with self.assertRaises(ValueError):
            self.index.mark_deleted(0)

    def test_capacity_retains_deleted_nodes(self):
        before = self.index.capacity()
        self.index.mark_deleted(0)
        after = self.index.capacity()
        self.assertEqual(before["directed_links"], after["directed_links"])
        self.assertEqual(before["float32_vector_bytes"], 90 * 4 * 4)
        self.assertEqual(after["live_nodes"], 89)

    def test_benchmark_serial_and_burst(self):
        for workers in (1, 4):
            rows = benchmark(self.index, self.queries, efs=(5,30), tenant=0, workers=workers)
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]["mean_distances"], 9)
            self.assertEqual(len({row["timing"] for row in rows}), 1)
            for row in rows:
                self.assertGreaterEqual(row["recall"], 0)
                self.assertLessEqual(row["recall"], 1)
                self.assertGreaterEqual(row["p99_ms"], row["p95_ms"])
        self.assertEqual(percentile([1,2,3,4], .95), 4)

    def test_preview_and_json_use_real_results(self):
        data = report(n=90, queries=7, tenant=0, deleted=True)
        self.assertEqual(json.loads(json.dumps(data))["settings"]["n"], 90)
        self.assertIn("Recall@5", page(data))
        self.assertIn("node", trace_svg(data))
        self.assertEqual(settings({}), (None,False,6,60,1))
        with self.assertRaises(ValueError):
            settings({"tenant":["99"]})
        with self.assertRaises(ValueError):
            settings({"m":["99999"]})


if __name__ == "__main__":
    unittest.main()
