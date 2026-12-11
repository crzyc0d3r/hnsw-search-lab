"""Seeded workloads and honest same-corpus approximate/exact measurements."""

from concurrent.futures import ThreadPoolExecutor
import math
import random
import statistics
import time

from hnsw import HNSW


def make_workload(n=600, dim=12, queries=36, seed=41, m=6, ef_construction=60):
    if min(n, dim, queries) < 1:
        raise ValueError("n, dim and queries must be positive")
    rng = random.Random(seed)
    centers = [[rng.uniform(-3, 3) for _ in range(dim)] for _ in range(6)]
    def vector(i):
        return [center + rng.gauss(0, 1.5) for center in centers[i % 6]]
    index = HNSW(dim, m=m, ef_construction=ef_construction, seed=seed)
    start = time.perf_counter()
    for i in range(n):
        index.add(i, vector(i))
    build_ms = (time.perf_counter() - start) * 1000
    return index, [vector(i) for i in range(queries)], build_ms


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)]


def recall(found, expected):
    gold = {n for _, n in expected.neighbors}
    return len(gold & {n for _, n in found.neighbors}) / len(gold) if gold else 1.0


def benchmark(index, queries, k=5, efs=(5, 10, 30, 80), tenant=None, workers=1):
    if not queries or type(workers) is not int or workers < 1:
        raise ValueError("queries must be nonempty and workers positive")
    allow = None if tenant is None else lambda n: n % 11 == tenant
    def measure(operation):
        def run(query, submitted):
            result = operation(query)
            return result, (time.perf_counter() - submitted) * 1000
        start = time.perf_counter()
        if workers == 1:
            results = [run(query, time.perf_counter()) for query in queries]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(run, query, time.perf_counter()) for query in queries]
                results = [future.result() for future in futures]
        return results, time.perf_counter() - start
    timing = "serial execution" if workers == 1 else f"{workers}-thread burst, queue-inclusive"
    exact_measured, exact_elapsed = measure(lambda query: index.exact(query, k, allow))
    exact_results = [result for result, _ in exact_measured]
    exact_ms = [elapsed for _, elapsed in exact_measured]
    rows = [{"method": "exact", "ef_search": None, "recall": 1.0,
             "mean_distances": statistics.mean(r.distance_evaluations for r in exact_results),
             "p95_ms": percentile(exact_ms, .95), "p99_ms": percentile(exact_ms, .99),
             "mean_returned": statistics.mean(len(r.neighbors) for r in exact_results),
             "batch_queries_per_second": len(queries) / exact_elapsed, "timing": timing}]
    for mode in ("allow", "post") if tenant is not None else ("allow",):
        for ef in efs:
            if ef < k:
                continue
            results, elapsed = measure(lambda query: index.search(query, k, ef, allow, mode))
            times = [item[1] for item in results]
            rows.append({"method": mode, "ef_search": ef,
                         "recall": statistics.mean(recall(found, gold) for (found, _), gold in zip(results, exact_results)),
                         "mean_distances": statistics.mean(found.distance_evaluations for found, _ in results),
                         "p95_ms": percentile(times, .95), "p99_ms": percentile(times, .99),
                         "mean_returned": statistics.mean(len(found.neighbors) for found, _ in results),
                         "batch_queries_per_second": len(queries) / elapsed,
                         "timing": timing})
    return rows


def report(tenant=None, deleted=False, n=600, queries=36, m=6, ef_construction=60, workers=1):
    index, workload, build_ms = make_workload(n=n, queries=queries, m=m, ef_construction=ef_construction)
    if deleted:
        for label in range(0, n, 9):
            index.mark_deleted(label)
    allow = None if tenant is None else lambda node: node % 11 == tenant
    sample = index.search(workload[0], 5, 30, allow, trace=True)
    exact = index.exact(workload[0], 5, allow)
    return {"settings": {"n": n, "dim": index.dim, "queries": queries, "k": 5, "m": m,
                         "ef_construction": ef_construction, "tenant": tenant, "deleted": deleted,
                         "workers": workers, "seed": 41},
            "build_ms": build_ms, "capacity": index.capacity(),
            "benchmark": benchmark(index, workload, tenant=tenant, workers=workers),
            "sample": {"query": workload[0], "approximate": sample.neighbors, "exact": exact.neighbors,
                       "distance_evaluations": sample.distance_evaluations, "trace": sample.trace}}
