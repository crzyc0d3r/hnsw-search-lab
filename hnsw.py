"""A small, inspectable HNSW index using squared Euclidean distance."""

from dataclasses import dataclass, field
import heapq
import math
import random


def squared_l2(a, b):
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    return sum((x - y) ** 2 for x, y in zip(a, b))


@dataclass
class SearchResult:
    neighbors: list
    distance_evaluations: int
    trace: list = field(default_factory=list)


class HNSW:
    """Incremental layered graph; deleted nodes remain available for traversal."""

    def __init__(self, dim, m=6, ef_construction=60, seed=17):
        if type(dim) is not int or dim < 1:
            raise ValueError("dim must be a positive integer")
        if type(m) is not int or m < 2:
            raise ValueError("m must be an integer >= 2")
        if type(ef_construction) is not int or ef_construction < m:
            raise ValueError("ef_construction must be an integer >= m")
        self.dim, self.m, self.ef_construction = dim, m, ef_construction
        self.rng = random.Random(seed)
        self.vectors, self.levels, self.layers = {}, {}, []
        self.deleted = set()
        self.entry = None

    def _vector(self, vector):
        vector = tuple(float(value) for value in vector)
        if len(vector) != self.dim or not all(math.isfinite(v) for v in vector):
            raise ValueError("vector must have dim finite coordinates")
        return vector

    def _random_level(self):
        return min(16, int(-math.log(max(self.rng.random(), 1e-300)) / math.log(self.m)))

    def _greedy(self, entry, layer, distance, trace):
        current = (distance(entry), entry)
        while True:
            best = min([current] + [(distance(n), n) for n in self.layers[layer][current[1]]])
            trace.append({"phase": "greedy", "layer": layer, "node": current[1], "distance": current[0]})
            if best >= current:
                return current[1]
            current = best

    def _layer_search(self, entries, ef, layer, distance, eligible=lambda _: True, trace=None):
        """Best-first graph exploration; admission to results is separate from traversal."""
        visited = set(entries)
        candidates = [(distance(n), n) for n in visited]
        heapq.heapify(candidates)
        best = [(-distance(n), -n) for n in visited if eligible(n)]
        heapq.heapify(best)
        while candidates:
            dist, node = heapq.heappop(candidates)
            if len(best) >= ef and (dist, node) > (-best[0][0], -best[0][1]):
                break
            if trace is not None:
                trace.append({"phase": "expand", "layer": layer, "node": node, "distance": dist})
            for neighbor in sorted(self.layers[layer][node]):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                pair = (distance(neighbor), neighbor)
                if len(best) < ef or pair < (-best[0][0], -best[0][1]):
                    heapq.heappush(candidates, pair)
                    if eligible(neighbor):
                        heapq.heappush(best, (-pair[0], -pair[1]))
                        if len(best) > ef:
                            heapq.heappop(best)
        return sorted((-d, -n) for d, n in best)

    def _select(self, candidates, budget):
        """Prefer diverse connections, then fill remaining space by proximity."""
        selected, skipped = [], []
        for dist, node in candidates:
            if all(squared_l2(self.vectors[node], self.vectors[other]) >= dist for other in selected):
                selected.append(node)
            else:
                skipped.append(node)
            if len(selected) == budget:
                return selected
        return selected + skipped[:budget - len(selected)]

    def add(self, label, vector):
        if type(label) is not int or label in self.vectors:
            raise ValueError("label must be a unique integer")
        vector = self._vector(vector)
        level = self._random_level()
        self.vectors[label], self.levels[label] = vector, level
        while len(self.layers) <= level:
            self.layers.append({})
        for layer in range(level + 1):
            self.layers[layer][label] = set()
        if self.entry is None:
            self.entry = label
            return
        cache = {}
        def distance(n):
            if n not in cache:
                cache[n] = squared_l2(vector, self.vectors[n])
            return cache[n]
        entry = self.entry
        old_top = self.levels[entry]
        for layer in range(old_top, level, -1):
            entry = self._greedy(entry, layer, distance, [])
        for layer in range(min(level, old_top), -1, -1):
            candidates = self._layer_search([entry], self.ef_construction, layer, distance)
            chosen = self._select(candidates, self.m)
            self.layers[layer][label].update(chosen)
            for neighbor in chosen:
                links = self.layers[layer][neighbor]
                links.add(label)
                budget = self.m * (2 if layer == 0 else 1)
                if len(links) > budget:
                    ranked = sorted((squared_l2(self.vectors[neighbor], self.vectors[n]), n) for n in links)
                    self.layers[layer][neighbor] = set(self._select(ranked, budget))
            entry = candidates[0][1]
        if level > old_top:
            self.entry = label

    def mark_deleted(self, label):
        if label not in self.vectors:
            raise KeyError(label)
        if label in self.deleted:
            raise ValueError("label is already deleted")
        self.deleted.add(label)

    def search(self, query, k=5, ef_search=30, allow=None, mode="allow", trace=False):
        query = self._vector(query)
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if type(ef_search) is not int or ef_search < k:
            raise ValueError("ef_search must be an integer >= k")
        if mode not in {"allow", "post"}:
            raise ValueError("mode must be allow or post")
        if self.entry is None:
            return SearchResult([], 0)
        cache, events = {}, []
        def distance(n):
            if n not in cache:
                cache[n] = squared_l2(query, self.vectors[n])
            return cache[n]
        eligible = lambda n: n not in self.deleted and (allow is None or allow(n))
        entry = self.entry
        for layer in range(len(self.layers) - 1, 0, -1):
            entry = self._greedy(entry, layer, distance, events)
        admission = eligible if mode == "allow" else lambda n: n not in self.deleted
        candidates = self._layer_search([entry], ef_search, 0, distance, admission, events)
        if mode == "post":
            candidates = [pair for pair in candidates[:k] if eligible(pair[1])]
        else:
            candidates = candidates[:k]
        return SearchResult(candidates, len(cache), events if trace else [])

    def exact(self, query, k=5, allow=None):
        query = self._vector(query)
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        eligible = [n for n in self.vectors if n not in self.deleted and (allow is None or allow(n))]
        return SearchResult(sorted((squared_l2(query, self.vectors[n]), n) for n in eligible)[:k], len(eligible))

    def capacity(self):
        links = sum(len(edges) for layer in self.layers for edges in layer.values())
        vector_bytes = len(self.vectors) * self.dim * 4
        return {"nodes": len(self.vectors), "live_nodes": len(self.vectors) - len(self.deleted),
                "layers": [len(layer) for layer in self.layers], "directed_links": links,
                "float32_vector_bytes": vector_bytes, "uint32_link_bytes": links * 4,
                "int8_vector_bytes": len(self.vectors) * self.dim,
                "binary_vector_bytes": math.ceil(len(self.vectors) * self.dim / 8),
                "two_index_lower_bound_bytes": 2 * (vector_bytes + links * 4)}
