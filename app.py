"""Command line experiments and a loopback-only, read-only browser preview."""

import argparse
from functools import lru_cache
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlparse

from experiments import report


@lru_cache(maxsize=16)
def cached_report(tenant, deleted, m, construction, workers):
    return report(tenant=tenant, deleted=deleted, m=m, ef_construction=construction, workers=workers)


def settings(query):
    def value(name, default):
        return query.get(name, [default])[0]
    tenant_text = value("tenant", "all")
    tenant = None if tenant_text == "all" else int(tenant_text)
    if tenant is not None and tenant not in range(11):
        raise ValueError("tenant must be all or 0 through 10")
    m, construction, workers = int(value("m", "6")), int(value("construction", "60")), int(value("workers", "1"))
    if m not in (3, 6, 12) or construction not in (24, 60, 120) or workers not in (1, 4):
        raise ValueError("unsupported benchmark settings")
    deleted_text = value("deleted", "0")
    if deleted_text not in ("0", "1"):
        raise ValueError("deleted must be 0 or 1")
    return tenant, deleted_text == "1", m, construction, workers


def trace_svg(data):
    events = data["sample"]["trace"]
    width, height = 960, 120 + 34 * min(len(events), 30)
    layer_step = min(180, 300 / max(1, max((event["layer"] for event in events[:30]), default=0)))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Actual query traversal trace">',
             '<rect width="100%" height="100%" fill="#f1f5f9"/>',
             '<text x="24" y="32" font-size="20">Actual query traversal · first 30 expansion steps</text>']
    for i, event in enumerate(events[:30]):
        y = 70 + i * 34
        x = 75 + event["layer"] * layer_step
        if i:
            previous = events[i - 1]
            px = 75 + previous["layer"] * layer_step
            parts.append(f'<line x1="{px}" y1="{y-34}" x2="{x}" y2="{y}" stroke="#94a3b8"/>')
        parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#2563eb"/>')
        caption = f'layer {event["layer"]} · {event["phase"]} node {event["node"]} · squared distance {event["distance"]:.3f}'
        parts.append(f'<text x="{x+15}" y="{y+5}" font-size="15">{html.escape(caption)}</text>')
    return "".join(parts) + "</svg>"


def page(data, query_string=""):
    esc = html.escape
    setting = data["settings"]
    def select(name, values, selected):
        return f'<select name="{name}">' + "".join(f'<option value="{v}"'+(' selected' if str(v) == str(selected) else '')+f'>{v}</option>' for v in values) + '</select>'
    rows = "".join(f'<tr><td>{row["method"]}</td><td>{row["ef_search"] or "—"}</td><td>{row["recall"]:.1%}</td><td>{row["mean_distances"]:.1f}</td><td>{row["mean_returned"]:.2f}</td><td>{row["p95_ms"]:.3f}</td><td>{row["p99_ms"]:.3f}</td></tr>' for row in data["benchmark"])
    capacity = data["capacity"]
    layer_rows = "".join(f'<tr><td>{i}</td><td>{count}</td></tr>' for i, count in reversed(list(enumerate(capacity["layers"]))))
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HNSW search lab</title>
<style>body{{font:16px system-ui;max-width:1120px;margin:40px auto;padding:0 24px;color:#172033;background:#f8fafc}}h1{{font-size:40px}}a{{color:#1557b0}}table{{border-collapse:collapse;width:100%;background:white;margin:16px 0}}td,th{{padding:10px;border-bottom:1px solid #ccd5e0;text-align:left}}form{{padding:18px;background:#e2e8f0;display:flex;gap:14px;flex-wrap:wrap;align-items:center}}label{{display:grid;gap:5px}}select,button{{font:inherit;padding:7px}}small{{color:#475569}}pre{{background:#e2e8f0;padding:20px;overflow:auto}}img{{width:100%}}.stats{{display:flex;gap:24px;flex-wrap:wrap}}.stats p{{padding:20px;background:white;border:1px solid #cbd5e1}}code{{font-size:.95em}}</style>
<h1>HNSW search lab</h1><p>Explore a real layered graph, compare approximate results with an exact scan, and see what filters and soft deletions change.</p>
<form method="get"><label>Tenant{select('tenant', ['all']+list(range(11)), 'all' if setting['tenant'] is None else setting['tenant'])}</label><label>Soft deletions{select('deleted', [0,1], int(setting['deleted']))}</label><label>M{select('m',[3,6,12],setting['m'])}</label><label>Construction breadth{select('construction',[24,60,120],setting['ef_construction'])}</label><label>Workers{select('workers',[1,4],setting['workers'])}</label><button>Run experiment</button></form>
<div class="stats"><p><strong>{capacity['live_nodes']}/{capacity['nodes']}</strong><br>live vectors · {setting['dim']} dimensions</p><p><strong>{capacity['directed_links']}</strong><br>directed adjacency entries</p><p><strong>{data['build_ms']:.1f} ms</strong><br>measured graph build</p></div>
<h2>Recall and measured cost</h2><p>The same {setting['queries']} seeded query vectors, squared Euclidean distance and live eligible documents form every exact baseline. <code>allow</code> admits eligible results while traversing through all nodes. <code>post</code> filters only the first k unfiltered matches, which can underfill.</p>
<table><thead><tr><th>Method</th><th>ef_search</th><th>Recall@5</th><th>Distance evaluations</th><th>Returned</th><th>p95 ms</th><th>p99 ms</th></tr></thead><tbody>{rows}</tbody></table>
<small>Timings are host-specific measurements from {setting['queries']} queries. All methods use {esc(data['benchmark'][1]['timing'])}. Four workers are a Python-thread burst with queue-inclusive latency; the GIL limits CPU scaling. These are small demonstrations, not production latency guarantees. Refreshes reuse this process's cached measurement for each setting.</small>
<h2>Search through the layers</h2><table><tr><th>Layer</th><th>Nodes</th></tr>{layer_rows}</table><p>Upper layers greedily approach the query; layer 0 explores a candidate heap. Each node receives a seeded random maximum layer. The trace below is collected by the actual search.</p>
<img src="/trace.svg{esc(query_string)}" alt="Actual query traversal trace"><h3>First query's neighbors: (squared distance, label)</h3><pre>{esc(json.dumps(data['sample']['approximate'], indent=2))}</pre><p>Exact reference:</p><pre>{esc(json.dumps(data['sample']['exact'], indent=2))}</pre>
<h2>Capacity accounting</h2><p>Logical packed float32 values: <strong>{capacity['float32_vector_bytes']:,} bytes</strong>. Logical uint32 adjacency identifiers: <strong>{capacity['uint32_link_bytes']:,} bytes</strong>. Old and replacement copies together have a lower bound of <strong>{capacity['two_index_lower_bound_bytes']:,} bytes</strong>.</p>
<p>Int8 raw values alone would take {capacity['int8_vector_bytes']:,} bytes; tightly packed one-bit values alone would take {capacity['binary_vector_bytes']:,} bytes. This project stores Python floats and sets: the logical estimates exclude Python overhead, metadata, distances, build/search workspace, allocators and rerank copies. Quantization, reranking, slot reuse, sharding and persistence are not implemented. Soft deletion retains nodes and connections.</p>
<p><a href="/results.json{esc(query_string)}">Full measured JSON</a> · <a href="https://github.com/nmslib/hnswlib">Production implementation</a> · <a href="https://arxiv.org/abs/1603.09320">Algorithm paper</a></p></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            body, kind = b'{"status":"ok"}', "application/json"
        elif parsed.path in ("/", "/results.json", "/trace.svg"):
            try:
                data = cached_report(*settings(parse_qs(parsed.query)))
            except (ValueError, OverflowError) as error:
                self.send_error(400, str(error))
                return
            suffix = "?" + parsed.query if parsed.query else ""
            if parsed.path == "/results.json":
                body, kind = json.dumps(data, indent=2).encode(), "application/json"
            elif parsed.path == "/trace.svg":
                body, kind = trace_svg(data).encode(), "image/svg+xml"
            else:
                body, kind = page(data, suffix).encode(), "text/html; charset=utf-8"
        elif parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("demo", "serve"), nargs="?", default="demo")
    parser.add_argument("--port", type=int, default=8907)
    parser.add_argument("--tenant", type=int, choices=range(11))
    parser.add_argument("--deleted", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1,4), default=1)
    parser.add_argument("--m", type=int, choices=(3,6,12), default=6)
    parser.add_argument("--construction", type=int, choices=(24,60,120), default=60)
    args = parser.parse_args()
    if args.command == "demo":
        print(json.dumps(cached_report(args.tenant, args.deleted, args.m, args.construction, args.workers), indent=2))
    else:
        print(f"HNSW search lab: http://127.0.0.1:{args.port}/", flush=True)
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
