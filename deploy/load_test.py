"""Measure the deployed service: the same seeded 100-question sample as RESULTS §2b, sent
to the live Cloud Run URL with a Google identity token.

Reports client-observed latency (what a caller sees: network + Cloud Run + pipeline) next to
the server's own per-stage timings, so the gap between them is the platform overhead.
Usage: uv run python deploy/load_test.py --concurrency 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import httpx

from provenance.config import get_settings
from provenance.corpus import load_questions
from provenance.evals.metrics import latency_summary, recall_at_k
from provenance.evals.runner import RUNS, sample_questions


def gcloud(*args: str) -> str:
    return subprocess.run(["gcloud", *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="provenance-rag")
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()

    url = gcloud("run", "services", "describe", "provenance", f"--project={a.project}", f"--region={a.region}",
                 "--format=value(status.url)")
    headers = {"Authorization": f"Bearer {gcloud('auth', 'print-identity-token')}"}
    qs = sample_questions(load_questions(get_settings().dataset_dir), a.sample)

    def one(q):
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{url}/ask", json={"question": q.question}, headers=headers, timeout=90)
            ms = (time.perf_counter() - t0) * 1000
            if r.status_code != 200:
                return {"question_id": q.question_id, "status": r.status_code, "client_ms": ms}
            body = r.json()
            return {"question_id": q.question_id, "status": 200, "client_ms": ms, "server_ms": body["timings_ms"],
                    "abstained": body["abstained"], "n_citations": len(body["citations"]),
                    "recall@10": recall_at_k(q.expected_doc_ids, body["retrieved_doc_ids"]) if q.expected_doc_ids else None}
        except httpx.HTTPError as e:
            return {"question_id": q.question_id, "status": type(e).__name__, "client_ms": (time.perf_counter() - t0) * 1000}

    with ThreadPoolExecutor(a.concurrency) as pool:
        rows = list(pool.map(one, qs))

    ok = [r for r in rows if r["status"] == 200]
    stages = sorted({k for r in ok for k in r["server_ms"]})
    rec = [r["recall@10"] for r in ok if r["recall@10"] is not None]
    out = {
        "url_host": url.split("//")[-1].split(".")[0], "n": len(rows), "errors": len(rows) - len(ok),
        "concurrency": a.concurrency,
        "client_latency_ms": latency_summary([r["client_ms"] for r in ok]),
        "server_latency_ms": {s: latency_summary([r["server_ms"][s] for r in ok if s in r["server_ms"]]) for s in stages},
        "overhead_ms": latency_summary([r["client_ms"] - r["server_ms"]["total"] for r in ok]),
        "recall@10": sum(rec) / len(rec) if rec else None,
        "abstained": sum(r["abstained"] for r in ok) / max(1, len(ok)),
        "rows": rows,
    }
    RUNS.mkdir(exist_ok=True)
    path = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}-cloudrun-load.json"
    path.write_text(json.dumps(out, indent=2))
    for k in ("client_latency_ms", "overhead_ms"):
        v = out[k]
        print(f"{k:18s} p50={v['p50']:.0f} p95={v['p95']:.0f} p99={v['p99']:.0f}")
    for s, v in out["server_latency_ms"].items():
        print(f"  server {s:10s} p50={v['p50']:.0f} p95={v['p95']:.0f} p99={v['p99']:.0f}")
    print(f"errors={out['errors']} recall@10={out['recall@10']:.3f} abstained={out['abstained']:.2f}")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
