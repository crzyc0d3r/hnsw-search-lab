# HNSW search lab

Build and inspect a small hierarchical navigable small-world graph, then measure its approximate nearest-neighbor results against an exact scan over the same live, eligible vectors. It exposes the work/recall tradeoff instead of assuming that a larger search budget is always worth its cost.

The implementation uses actual graph insertion and heap-based traversal. Random maximum levels form nested layers, upper-layer search moves greedily, and layer 0 retains up to `ef_search` candidates. Construction searches for neighbors with `ef_construction`, selects diverse connections, and prunes adjacency lists to a connection budget (`M` above the base layer, up to `2M` on layer 0). The new node initially selects at most `M` neighbors per layer. Pruning can leave directed connections; this educational graph does not promise that every node is reachable at every setting.

## Run

Python 3.10 or later is sufficient. No model, database, network call, or API key is needed.

```powershell
python -B app.py demo
python -B app.py demo --tenant 0 --deleted --workers 4 --m 3 --construction 24
python -B -m unittest discover -s tests -v
python -B app.py serve --port 8907
```

Open <http://127.0.0.1:8907/>. The server binds only to loopback. Change tenant, soft deletions, graph degree, construction breadth, or worker count using the form. The first request measures the selected experiment; later requests reuse that process's cached result. Restart to remeasure identical settings. `/results.json` exposes the measured report, `/trace.svg` displays the first query's actual expansion events, and `/health` reports availability. All routes are read-only; benchmark parameters are restricted to small supported choices.

## What to compare

- `k=5` is the requested result count; `ef_search` is the candidate budget. The report sweeps 5, 10, 30 and 80.
- Recall@5 is overlap with the exact nearest live eligible labels, divided by the exact result count (up to five). Empty ground truth is treated as recall 1. Ties are resolved by label.
- `allow` traverses through ineligible and deleted nodes, but only eligible live nodes enter the result heap. This prevents the filter itself from cutting traversal paths; graph pruning and finite search breadth can still miss results.
- `post` finds the first five live unfiltered candidates and then applies the tenant filter. It intentionally demonstrates underfilling even when more eligible documents exist.
- Soft deletion hides every ninth node from results but retains its vector and graph links. This project does not reclaim or reuse deleted slots.
- Every row uses identical vectors, squared Euclidean distance, queries, deletion state and eligibility predicate for its exact reference. Distance counts report unique query-to-node distance computations across all search layers.

Timings are real measurements on the current host. The default uses 36 serial queries over 600 synthetic 12-dimensional clustered vectors. With four workers, each method independently forms a thread-pool burst; measured latency includes queueing from submission to completion. Exact and approximate measurements use the same worker count and submission method. Python's GIL limits CPU scaling. These small p95/p99 samples illustrate measurement; they cannot establish production throughput, tail latency, tenant isolation or behavior at millions of vectors. This project uses precomputed synthetic vectors and does not evaluate an embedding model's semantic relevance.

## Capacity estimates and limits

The report separates hypothetical packed float32 values (`N * dimensions * 4`) and uint32 directed adjacency identifiers (`link_count * 4`). Its two-index figure doubles only those components to illustrate rebuild coexistence. These are logical lower bounds, not measured resident memory: Python objects, dictionaries, sets, identifiers, metadata, temporary heaps, allocator overhead and build work consume additional memory.

Int8 and one-bit figures describe raw values alone. No quantization or reranking runs here; those estimates do not imply the entire index shrinks by the same ratio. Persistence, updates, slot reuse, filter-aware construction, production database integration, SSD indexes, sharding, embedding generation and native vectorized kernels are outside this project. Use a production engine for those workloads, and remeasure the whole retrieval path under realistic changes and concurrency.

## Code map

| File | Responsibility and connections |
| --- | --- |
| `hnsw.py` | Core vector validation, squared-L2 distance, seeded levels, insertion/pruning, greedy descent, candidate exploration, exact scan, soft deletion and logical capacity accounting. |
| `experiments.py` | Generates deterministic synthetic workloads, builds the index, measures exact/approximate searches, computes recall and nearest-rank percentiles, and assembles reports. |
| `app.py` | CLI and loopback HTTP server; validates bounded experiment parameters, caches measurements, renders tables and actual traversal SVG. Calls `experiments.report`. |
| `tests/test_search.py` | Checks graph invariants, reproducibility, ties, validation, deletion/filter correctness, known-fixture exact agreement, benchmark modes and report rendering. |
| `requirements.txt` | Documents the standard-library-only runtime. |
| `.gitignore` | Excludes Python caches, local environments and generated data/reports. |

```mermaid
flowchart LR
    V[Seeded vectors] --> I[Layered graph insertion]
    Q[Identical query vectors] --> G[Greedy upper-layer descent]
    I --> G
    G --> H[Layer 0 candidate heap]
    F[Live eligible labels] --> H
    Q --> E[Exact eligible scan]
    F --> E
    H --> C[Recall and cost comparison]
    E --> C
    C --> P[CLI JSON and browser tables]
    H --> T[Actual traversal trace]
```

## References

- [hnswlib](https://github.com/nmslib/hnswlib) provides an optimized open-source implementation with native vector operations and broader lifecycle features.
- [HNSW algorithm paper](https://arxiv.org/abs/1603.09320) describes the layered graph, insertion and neighbor selection. This code is an independent educational implementation with explicit limits above.
