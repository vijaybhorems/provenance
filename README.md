# Provenance

[![Provenance: every sentence cites its source; any it can't cite is deleted. Click to open the guides.](docs/assets/social-preview.png)](https://vijaybhorems.github.io/provenance/)

Question answering over a simulated company's Slack, email, Jira, Confluence, Drive,
Linear, GitHub, HubSpot and meeting transcripts. Every answer cites the documents it came
from, and the citations are **enforced** (see [DECISIONS §7](docs/DECISIONS.md#7-enforced-citations)).
Evaluated on [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench):
512k documents and 500 questions.

* **Why each choice was made:** [docs/DECISIONS.md](docs/DECISIONS.md)
* **What the evals measured:** [docs/RESULTS.md](docs/RESULTS.md)
* **Beginner guides (with quizzes), at [vijaybhorems.github.io/provenance](https://vijaybhorems.github.io/provenance/):** [Field Guide](https://vijaybhorems.github.io/provenance/tutorial/) for the ideas and decisions, and the [Architecture and Code Walkthrough](https://vijaybhorems.github.io/provenance/architecture/) for how the code fits together. Sources in [docs/tutorial/](docs/tutorial/) and [docs/architecture/](docs/architecture/).
* **Real answers:** the [Answer Gallery](https://vijaybhorems.github.io/provenance/gallery/) shows all 116 answers from the latest eval, with their citations, quotes, deleted sentences and judge verdicts. Rebuild it with `uv run python scripts/build_gallery.py`.

```
question ─► BM25 sparse ─┐
         └► dense (3-large, 1024-d) ─┴─► Qdrant RRF fusion ─► Cohere Rerank 4.0 Pro ─► per-doc cap
                                                                                         │
  answer with [n] citations ◄── coverage check / drop uncited / abstain ◄── Claude (native citations)
```

## Layout

| Path | What it does |
|---|---|
| `src/provenance/corpus.py` | Normalises JSON records into header + body text |
| `src/provenance/chunking.py` | Structure-aware chunker with a contextual header on every chunk |
| `src/provenance/subset.py` | Builds the dev corpus: gold docs + BM25 hard negatives + random docs |
| `src/provenance/embeddings.py` | text-embedding-3-large with an on-disk cache |
| `src/provenance/index.py` | Qdrant collection (dense + sparse named vectors, int8 quantization) and ingest |
| `src/provenance/retrieval.py` | Keyword, semantic and hybrid retrieval, reranking, diversity cap |
| `src/provenance/generate.py` | Claude answer generation with citation enforcement |
| `src/provenance/evals/` | Context recall and precision, factuality judge, latency percentiles |
| `src/provenance/api.py` | FastAPI service |

## Run it

```bash
cp .env.example .env          # add OPENAI_API_KEY, COHERE_API_KEY, ANTHROPIC_API_KEY
uv sync
docker compose up -d qdrant
```

Clone the dataset (3.6 GB) into `data/raw/EnterpriseRAG-Bench`:

```bash
git clone --depth 1 https://github.com/onyx-dot-app/EnterpriseRAG-Bench data/raw/EnterpriseRAG-Bench
```

Build the dev corpus (~48k docs, ~3 min, ~6 GB RAM):

```bash
uv run provenance build-subset
```

Index it. BM25 needs no keys; dense vectors are added in a second pass:

```bash
uv run provenance ingest --no-dense --recreate
```

```bash
uv run provenance ingest --no-sparse
```

Ask a question:

```bash
uv run provenance ask "What metric tracks streaming sessions finalized by the time limit?"
```

Evaluate:

```bash
uv run provenance eval-retrieval --mode keyword --no-rerank
```

```bash
uv run provenance eval-retrieval --mode hybrid --rerank
```

```bash
uv run provenance eval-e2e --sample 100
```

Any setting can be swept with `--set`, for example
`--set chunk_tokens=256 --set collection=erb_dev_c256`. Each run writes
`runs/<timestamp>-<kind>-<label>.json` with its full config. End-to-end runs also write a
`.answers.jsonl` in the benchmark's format, for the official `metrics_based_eval`.

## Serve

```bash
uv run provenance serve
```

```bash
curl -s localhost:8080/ask -H 'content-type: application/json' -d '{"question": "Why did Arcadia Health streams stall?", "sources": ["jira"]}'
```

## Deploy to Cloud Run

Live: a private service (IAM auth) in GCP project `provenance-rag`, us-central1, backed by a
Qdrant Cloud cluster in the same region. Design and measurements:
[DECISIONS §10](docs/DECISIONS.md#10-deployment-cloud-run--qdrant-cloud).

1. Put `QDRANT_CLOUD_URL` and `QDRANT_CLOUD_API_KEY` in `.env`, next to the three API keys.
2. Copy the indexed collection, without re-embedding:

   ```bash
   uv run python deploy/migrate_to_cloud.py
   ```

3. Deploy. This enables the APIs, creates the service accounts, pushes the secrets from
   `.env` into Secret Manager, builds with Cloud Build and deploys. It's idempotent.

   ```bash
   PROJECT_ID=provenance-rag ./deploy/deploy.sh
   ```

4. Call it, or load-test it with the 100-question eval sample:

   ```bash
   URL=$(gcloud run services describe provenance --project provenance-rag --region us-central1 --format='value(status.url)')
   curl -s -X POST $URL/ask -H "Authorization: Bearer $(gcloud auth print-identity-token)" -H 'content-type: application/json' -d '{"question": "What is traffic escrow?"}'
   uv run python deploy/load_test.py --concurrency 4
   ```

To let a reviewer call it, grant them `roles/run.invoker` on the service.

## Tracing (Arize)

Install the extra with `uv sync --extra tracing`. Then either:

* set `ARIZE_SPACE_ID` and `ARIZE_API_KEY` for Arize AX, or
* run `docker compose --profile tracing up -d phoenix` and set
  `PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces`.

Anthropic and OpenAI calls are auto-instrumented. Retrieval and generation get their own
spans.
