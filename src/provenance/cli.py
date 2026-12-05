"""Command line: `uv run provenance --help`.

Any Settings field can be overridden per run with --set, e.g.
  provenance eval-retrieval --mode hybrid --set chunk_tokens=256 --set collection=erb_dev_c256
"""

from __future__ import annotations

import json
from typing import Optional

import typer

from .config import Settings, get_settings
from .corpus import load_questions

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _settings(overrides: list[str] | None) -> Settings:
    kv = {}
    for item in overrides or []:
        k, _, v = item.partition("=")
        kv[k.strip()] = v.strip()
    return get_settings(**kv)


SetOpt = typer.Option(None, "--set", help="Override a setting: key=value (repeatable)")


@app.command("build-subset")
def build_subset(negatives: int = 50, random_docs: int = 25_000, set_: Optional[list[str]] = SetOpt):
    """Build the dev corpus: gold + BM25 hard negatives (from the full corpus) + random."""
    from .subset import build_dev_subset

    s = _settings(set_)
    typer.echo(json.dumps(build_dev_subset(s.dataset_dir, s.work_dir / "dev_subset.json", negatives, random_docs), indent=2))


@app.command()
def ingest(
    full: bool = typer.Option(False, help="Index all 512k docs instead of the dev corpus"),
    dense: bool = typer.Option(True, help="Compute dense embeddings (needs OPENAI_API_KEY)"),
    sparse: bool = typer.Option(True, help="Compute BM25 sparse vectors and upsert payloads"),
    recreate: bool = False,
    set_: Optional[list[str]] = SetOpt,
):
    """Chunk, embed and index documents into Qdrant."""
    from .corpus import Corpus
    from .index import ingest as run
    from .subset import load_dev_subset

    s = _settings(set_)
    ids = list(Corpus(s.dataset_dir).index) if full else load_dev_subset(s.work_dir / "dev_subset.json")
    typer.echo(json.dumps(run(s, ids, dense=dense, sparse=sparse, recreate=recreate), indent=2))


@app.command()
def ask(question: str, mode: Optional[str] = None, rerank: Optional[bool] = None, set_: Optional[list[str]] = SetOpt):
    """Ask one question and print the cited answer."""
    from .pipeline import QAPipeline

    r = QAPipeline(_settings(set_)).ask(question, mode=mode, rerank=rerank)
    typer.echo(r.answer.text + "\n")
    by_doc: dict[int, list] = {}
    for c in r.answer.citations:
        by_doc.setdefault(c.n, []).append(c)
    for n, cs in by_doc.items():
        typer.echo(f"[{n}] {cs[0].source} | {cs[0].title} | {cs[0].doc_id}")
        for c in dict.fromkeys(" ".join(c.cited_text.split())[:160] for c in cs):
            typer.echo(f"      “{c}”")
    typer.echo("\n" + json.dumps({k: round(v) for k, v in r.timings_ms.items()}))


@app.command("eval-retrieval")
def eval_retrieval(
    mode: str = "hybrid",
    rerank: bool = True,
    sample: Optional[int] = None,
    label: Optional[str] = None,
    concurrency: int = 4,
    set_: Optional[list[str]] = SetOpt,
):
    """Context recall / precision / MRR at k = 5, 10, 20 chunks, plus retrieval latency."""
    from .evals.runner import run_retrieval_eval, sample_questions

    s = _settings(set_)
    qs = sample_questions(load_questions(s.dataset_dir), sample)
    res, path = run_retrieval_eval(s, qs, mode, rerank, label=label, concurrency=concurrency)
    typer.echo(json.dumps({"metrics": res["metrics"]["overall"], "latency_ms": res["latency_ms"]["total"]}, indent=2))
    typer.echo(f"report: {path}")


@app.command("eval-e2e")
def eval_e2e(
    sample: Optional[int] = typer.Option(None, help="Stratified sample size (default: all 500)"),
    label: Optional[str] = None,
    concurrency: int = 4,
    judge: bool = True,
    question_type: Optional[str] = typer.Option(None, help="Only this question type, e.g. conflicting_info"),
    set_: Optional[list[str]] = SetOpt,
):
    """Full pipeline: factuality (LLM judge), retrieval, citation quality, P50/P95/P99 latency."""
    from .evals.runner import run_e2e_eval, sample_questions

    s = _settings(set_)
    qs = load_questions(s.dataset_dir)
    if question_type:
        qs = [q for q in qs if q.question_type == question_type]
    qs = sample_questions(qs, sample)
    res, path = run_e2e_eval(s, qs, label=label, concurrency=concurrency, judge=judge)
    typer.echo(json.dumps({"metrics": res["metrics"]["overall"], "latency_ms": res["latency_ms"].get("total"),
                           "errors": res["n_errors"]}, indent=2))
    typer.echo(f"report: {path}")


@app.command("eval-ann")
def eval_ann(k: int = 50, set_: Optional[list[str]] = SetOpt):
    """Index fidelity: ANN recall vs exact search across hnsw_ef, with and without int8 quantization."""
    from .evals.ann import run_ann_eval
    from .evals.runner import RUNS

    s = _settings(set_)
    res = run_ann_eval(s, load_questions(s.dataset_dir), k=k)
    RUNS.mkdir(exist_ok=True)
    from datetime import datetime

    path = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}-ann-{s.collection}.json"
    path.write_text(json.dumps({"settings": s.model_dump(mode="json"), **res}, indent=2, default=str))
    for c in res["configs"]:
        typer.echo(f"ef={c['hnsw_ef']:4d} int8={c['int8_quantization']!s:5s} ann_recall@{k}={c['ann_recall']:.4f} "
                   f"p50={c['latency_ms']['p50']:.1f}ms p95={c['latency_ms']['p95']:.1f}ms")
    typer.echo(f"report: {path}")


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8080):
    """Run the FastAPI service."""
    import uvicorn

    uvicorn.run("provenance.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
