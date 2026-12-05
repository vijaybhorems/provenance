# Provenance — design decisions

Each decision lists the context, the options considered, what was chosen, and **which eval
will confirm or overturn it**. Decisions marked *provisional* are defaults chosen before
measurement; the eval tables in `docs/RESULTS.md` replace them with measured choices.

---

## 0. What the data looks like (measured, not assumed)

Measured from `data/raw/EnterpriseRAG-Bench` (400-doc sample per source):

| Source | Docs | p50 chars | p90 chars | p99 chars |
|---|---:|---:|---:|---:|
| slack | 285,605 | 3,643 | 5,251 | 7,197 |
| gmail | 121,390 | 8,188 | 10,006 | 12,330 |
| linear | 35,308 | 6,559 | 8,856 | 11,286 |
| google_drive | 25,108 | 8,048 | 10,358 | 14,490 |
| hubspot | 15,016 | 4,746 | 6,325 | 7,365 |
| fireflies | 10,173 | 12,607 | 16,175 | 26,926 |
| github | 8,052 | 7,034 | 8,421 | 10,318 |
| jira | 6,118 | 7,222 | 8,712 | 10,138 |
| confluence | 5,188 | 10,715 | 14,375 | 19,744 |

Questions: 500 total; 377 have exactly one gold doc, 30 have none (high-level and
info-not-found), and the rest have 2–10.

Two facts drive several of the decisions below:

1. **Questions don't follow corpus volume.** Slack is 56% of documents but only ~16% of
   gold sources. Confluence and Jira are ~2% of documents but ~43% of gold sources. A
   retriever that just mirrors corpus density will be swamped by Slack.
2. **Documents are JSON records**, not prose: a text body plus metadata (title, channel,
   project, people, dates, labels). Many of the questions depend on that metadata ("the
   ticket for LexiHealth", "the PR from February").

---

## 1. Development corpus vs full corpus

**Context.** Measured with the default chunker (150-doc sample per source, extrapolated):
the full corpus becomes **~1.97M chunks and ~842M embedding tokens**. With
text-embedding-3-large that is **~$109 at standard rates, or ~$55 through the Batch API**,
and hours of wall time. We need to rerun chunking and dimension sweeps many times.

| Source | chunks/doc | embed tokens/doc |
|---|---:|---:|
| slack | 2.5 | 1,052 |
| hubspot | 2.7 | 1,117 |
| github | 4.2 | 1,790 |
| linear | 4.3 | 1,774 |
| jira | 4.4 | 1,822 |
| google_drive | 5.9 | 2,441 |
| gmail | 5.9 | 2,586 |
| confluence | 7.4 | 3,196 |
| fireflies | 9.5 | 4,372 |

**Options.** (a) Always use the full corpus. (b) Gold docs plus a random sample. (c) Gold
docs plus **BM25 hard negatives** mined from the full corpus, plus a random sample.

**Choice: (c) for iteration, full corpus for the headline numbers.** A random sample makes
retrieval artificially easy, because the gold doc's near-duplicates and topical
neighbours are missing. Adding the top-50 BM25 neighbours of every question from the
*full* corpus keeps the confusing documents that make the benchmark hard, at about 10% of
the cost.

**Caveat, stated up front:** dev-corpus scores are optimistic. Only full-corpus numbers go
in the headline.

---

## 2. Document normalisation

**Choice:** render each JSON record into one text form:

```
[jira] SUP-76618 — High P95 tail latency after enabling new quantization profile…
customer_company: LexiHealth | status: In Progress | priority: P1 | created_at: 2026-03-13
labels: latency, quantization, kv-prefetch
---
<body text>
```

* A per-source **title field** (`title`, `subject`, `summary`, `key`, `company_name`, …).
* Short scalar and list fields become `key: value` lines in the **header**.
* Long text fields (`messages`, `body`, `content`, `description`, `transcript`, comments)
  become the **body**.

**Why:** metadata carries the entity names (customers, ticket keys, codenames) that keyword
search needs. Dropping it would throw away exactly what BM25 is good at.

---

## 3. Chunking: 512 tokens, structure-aware, metadata header on every chunk

**Options considered.**

| Option | For | Against |
|---|---|---|
| Whole document, one vector | Simple. Most docs are < 8k tokens, which fits the embedding model. | One vector for a 27k-char meeting transcript blurs every topic in it, and intra-document-reasoning questions need specific sections. |
| Fixed-size token windows | Simple and predictable. | Cuts Slack messages, email replies and markdown sections in half. |
| **Structure-aware recursive** | Splits on markdown headings, then blank lines, then message and line boundaries, then sentences. Packs units up to a token budget. | Slightly more code. |
| Semantic chunking (embedding-similarity breakpoints) | Topic-coherent. | Embeds every sentence at ingest (cost at 512k docs), and measured gains over recursive splitting are small and inconsistent in the literature. |
| LLM "contextual retrieval" (generate a context blurb per chunk) | Strong gains reported. | One LLM call per chunk across about 1.5M chunks. Kept as a measured experiment, not a default. |

**Choice:** structure-aware recursive splitting, with these settings:

* **Size: 512 tokens** (cl100k, the embedding model's tokenizer), with **~15% overlap**
  carried as whole units (for example the last message), never as half-sentences.
* **Contextual header on every chunk:** a chunk from the middle of an email thread still
  says which thread, customer and date it belongs to. This is the cheap, deterministic
  version of contextual retrieval: no LLM calls, and it fixes the "orphaned chunk"
  problem.
* **Small-doc rule:** if the whole document fits in one chunk, it stays one chunk. A
  typical Slack thread is ~900 tokens, so many docs become 1–2 chunks.

**Eval that decides it:** a sweep of chunk size {256, 512, 1024, whole-doc} × header
{on, off}, scored on doc-level **context recall@k** and **context precision** on the dev
corpus, broken down by question type. Intra-document reasoning should favour smaller
chunks. Basic questions may favour larger ones.

**Measured (BM25 + rerank, RESULTS §4): 512 stays.** Recall at k chunks flatters big
chunks, because ten whole documents are ~4× more prompt than ten 512-token chunks. So the
comparison holds the context size fixed (~5k tokens): 512 scores 0.819, 256 scores 0.809,
1024 scores 0.808 and whole-doc 0.778. Multi-doc questions prefer many small chunks;
semantic questions prefer 512 or more.

**Header, measured with dense too ([RESULTS §4](RESULTS.md#4-chunking-sweep)): it doesn't
help retrieval.** The expected benefit (orphaned mid-document chunks) didn't show up:

| Mode | with header | without | first-stage recall (50), with / without |
|---|---:|---:|---:|
| semantic | 0.547 | 0.563 | 0.699 / 0.725 |
| hybrid + rerank | 0.837 | 0.845 | 0.862 / 0.879 |

* Without the header, dense finds slightly more, and the first-stage pool is +1.7 points
  better. That pool doesn't depend on the reranker, so it's the most reliable signal here.
  It also produces 19% fewer chunks (159k vs 195k), because the header no longer eats
  ~80 tokens of every chunk's budget. That's less to embed and store.
* The likely reason is that every chunk of a document repeated the same metadata: dates,
  people, status. That pulls a document's chunks together in embedding space and dilutes
  the body text each vector represents.
* **The exception is conflicting-info questions**, which got *worse* without it (dense
  0.750 → 0.625, hybrid + rerank 0.950 → 0.900, n=20). Those questions hinge on dates and
  versions, which live in the header.
* **Split header, tested end to end:** index without the header, but let the reranker and
  generator read the full header (`display_text`). Retrieval improved (+2.4 recall@10 on the
  100-question sample) and answers didn't (fact recall 0.799 vs 0.807, inside noise). On
  all 20 conflicting-info questions it went 60% vs 75% fully correct. All four losses
  cited the same documents and failed on recency framing: they stated the older value
  without marking it outdated.
* **Decision: header-on stays**, for the index and the generator. A retrieval-only gain
  doesn't justify a second text field and a production re-index. The lesson matches the
  per-doc cap: retrieval metrics alone would have picked the other setting.
* Found while running this: the minimal header wasn't capped. 85 docs (84 Slack threads
  whose "title" is the first message, up to 2,086 tokens) repeated it on every chunk.
  Both modes are now capped at 120 tokens, with a regression test. The BM25 no-header
  rows were re-run on the fixed chunking (0.713 vs 0.714 before, so the bug had no
  measurable effect).

---

## 4. Embeddings: `text-embedding-3-large`, with dimensions as a variable

**Why this model:** it is named in the brief, it is strong on MTEB retrieval, and its
8k-token input covers our chunks easily. It is also **trained with Matryoshka
representation learning**, so the API's `dimensions` parameter can truncate vectors with
graceful quality loss.

**Dimensions: 1024 (measured).** Memory per vector at float32:
3072-d = 12 KB, 1024-d = 4 KB, 256-d = 1 KB. At the measured ~2M chunks that is about
24 GB, 8 GB or 2 GB of raw vectors. With int8 scalar quantization in RAM and the float32
originals on disk, 1024-d needs **~2 GB of RAM**, which fits a modest Qdrant node. 1024-d is the usual knee of the quality-vs-cost curve for this
model.

**Measured** ([RESULTS §5](RESULTS.md#5-embedding-dimensions-256--1024--3072)):

| Dims | dense-only recall@10 | hybrid + rerank recall@10 | search P95 |
|---:|---:|---:|---:|
| 256 | 0.486 | 0.829 | 37 ms |
| 1024 | 0.547 | 0.837 | 34 ms |
| 3072 | 0.573 | 0.831 | 104 ms |

* Dense-only quality has diminishing returns above 1024. The full system is flat, because
  BM25 and the reranker absorb the difference.
* 3072-d triples vector-search latency and makes int8 quantization mandatory (without it,
  299 ms P50 from disk).
* **1024 stays.** 256-d is the documented fallback if RAM is the constraint at full scale:
  −0.8 points for 4× less memory.
* All three sizes came from one 3072-d embedding run, truncated and re-normalised. That's
  equivalent to the API's `dimensions` output (cosine ≥ 0.9975), at a third of the cost.

**Embedding cache:** vectors are cached on disk, keyed by
`sha256(model, dims, text)`. Re-indexing to try different Qdrant parameters never pays
for embeddings again.
**Document embeddings only.** Query embeddings skip the cache (`query_embedding_cache=False`).
At first they shared it, and every eval after the first hit the cache. That hid the
~200 ms OpenAI round trip and made hybrid look faster than semantic-only, which is
impossible. Exact repeat questions are rare in production, so the cache would only have
flattered the latency evals.

---

## 5. Qdrant parameters

| Parameter | Choice | Why |
|---|---|---|
| Collection layout | One collection with named vectors `dense` and `bm25` (sparse) | Hybrid search in a single Query API call with server-side fusion. No second system to keep in sync. |
| Distance | Cosine | OpenAI vectors are unit-normalised, so cosine equals dot product. Qdrant normalises on insert and then uses dot. |
| HNSW `m` / `ef_construct` | 16 / 128 | **Measured:** ANN recall@50 against exact search is 0.985 at `ef=128` on 195k vectors ([RESULTS §6](RESULTS.md#6-qdrant-parameters-ann-recall-vs-exact-search)). The index is not where quality is lost, so `m=32` (2× graph memory) isn't justified at this scale. Re-check on the full corpus. |
| Search `hnsw_ef` | 128 | **Measured:** 32 → 0.957, 64 → 0.978, 128 → 0.985, 256 → 0.996 ANN recall, with a P95 spread of only 1.4 ms. Search is ~1% of request latency, so `ef` is the first knob to raise at 2M+ vectors. |
| Quantization | Scalar int8, `always_ram=True`, originals on disk, `rescore=True`, `oversampling=2.0` | 4× smaller in RAM. **Measured:** no recall loss at `ef=128` (0.985 both ways), and *better* than plain HNSW at low `ef` (0.957 vs 0.906 at `ef=32`), because the 2× oversampling rescores 100 candidates with the float32 originals. |
| Sparse | `bm25` sparse vectors (fastembed `Qdrant/bm25`) with `modifier=IDF` | Qdrant computes IDF server-side over the live collection, so the stats stay correct as documents are added. No separate Elasticsearch. |
| Payload indexes | `source` (keyword), `doc_id` (keyword), `created_at` (datetime) | Filtering by source, time and ACL without a full scan. This is the hook for permission-aware retrieval at company scale. |
| Fusion | RRF (k=60) | **Measured: a tie** with DBSF (recall@10 0.837 vs 0.832 with rerank, 0.730 vs 0.734 without). RRF stays because it uses only ranks and assumes nothing about how BM25 and cosine scores are distributed, so it's safer when the corpus changes. |

---

## 6. Retrieval modes and reranking

Three first-stage modes, so evals can compare them directly: `keyword` (BM25 only),
`semantic` (dense only) and `hybrid` (both, fused).

Then **Cohere Rerank 4.0 Pro** (`rerank-v4.0-pro`) scores the top-N fused candidates
(N=200), and we keep the top-k chunks (k=10). A **title hop** adds candidates from BM25
queries on the titles of the top 3 first-stage documents.

**Rerank depth 200, not 50 (measured;
[RESULTS §8](RESULTS.md#8-retrieving-both-sides-of-a-conflict-and-rerank-depth)).** N=50 was
an unswept default. At 200: recall@10 0.837 → 0.881 on all 470 questions (semantic 0.672 →
0.792). End to end on 100 questions, fact recall 0.807 → 0.838 and citation recall 0.843 →
0.899, with "fully correct" flat. Cost: +0.3 s and at least 2× rerank billing, because
Cohere bills a search per 100 documents.

**Title hop (measured, same section).** Conflicting versions of a fact often share topic
words but not identifiers. The question names a ticket key that only the Jira version
contains, and the customer email about the same incident never says it. BM25 on the top
titles finds the other version: conflicting_info recall@10 0.950 → 0.975, so both sides of
all 20 conflicts reach the generator, at P50 9 ms and no extra API call. It uses the top 3
titles, not just the top 1, because the first-stage top 1 swaps between runs.

**Measured: hybrid + rerank is the default** (recall@10 0.837 at N=50, P95 1.09 s;
[RESULTS §3](RESULTS.md#3-retrieval-mode--rerank--fusion)). The honest breakdown is that
the **reranker carries most of the gain** (keyword 0.698 → keyword + rerank 0.819), and
dense retrieval adds +1.8 points on top, concentrated on semantic questions (+3.2). Dense
alone is *weaker* than BM25 here (0.547) because the corpus is full of topical
near-duplicates: embeddings find the topic, and BM25 finds the one rare word that
separates the right document from its neighbours. Dense stays for the semantic-question
lift and the higher first-stage ceiling, and keyword + rerank is the degraded mode if the
embedding API is unavailable.

**Per-document diversity cap: 3 chunks per doc.** Found in the first
smoke test: for "streaming responses freeze SSE", all top-5 BM25 chunks came from one
long Jira ticket. A 10-chunk context filled from one or two documents starves
*completeness* and *project* questions, which need up to 10 different docs. The cap keeps
the next-best chunks from other documents instead. **Measured:** with BM25 alone the cap
did nothing. Behind the reranker, cap = 1 is best on retrieval (0.847 vs 0.835 at cap 3;
project questions 0.739 vs 0.640), because the reranker clusters chunks of the top
document. But document-level recall can't see the cost of cap 1 (answers spanning two
sections of one doc lose one), so the default stays at 3 until the end-to-end factuality
run compares cap ∈ {1, 3}.
**Decided by the end-to-end run: cap stays at 3.** Cap 1 had *higher* document recall
(0.880 vs 0.863) and *lower* answer quality: fact recall 0.740 vs 0.796, and
intra-document questions fully correct 25% vs 88%. One chunk per document starves the
questions whose answer spans several sections of one doc. This is the clearest case in the
project of a **retrieval metric pointing the wrong way**, and why decisions that affect
what the generator sees are made on end-to-end factuality, not on recall alone.

**Why rerank:** bi-encoders and BM25 score the query and the document independently. A
cross-encoder reads them together and is much better at "constrained" questions, where
several docs are on-topic but only one satisfies the qualifier. **Eval:** recall@10 and
context precision with and without rerank, and the latency it adds (P95).

---

## 7. Enforced citations

"Ask the model to cite" is not enforcement. We use three layers:

1. **Provider-verified spans.** Every retrieved chunk is passed to Claude as a `document`
   block with `citations: {enabled: true}`. Claude's citations then come back as
   **pointers into those documents** (`document_index` plus the exact `cited_text`). The
   API returns them as structured data, so a citation cannot point at a document we
   didn't supply.
2. **Coverage check (our code).** Split the answer into sentences. Every sentence that
   makes a factual claim must carry at least one citation. We also re-verify that each
   `cited_text` occurs in the chunk it points to.
   * *Revised after the first eval:* the check runs **per sentence, not per text block**.
     Claude's citation output interleaves uncited framing with cited spans, and the
     block-level version flagged 61% of answers and forced repairs that tripled latency.
   * An uncited sentence is accepted if ≥60% of its content words appear in the answer's
     verified quotes, because it only restates the evidence. New facts with no quote are
     still caught. Together these cut the repair rate to 34%, with no loss in quality.
3. **Drop or abstain.** Uncited claim sentences are **removed** from the answer. If
   nothing cited remains, we return an explicit "not found in the provided documents".
   The system never returns an uncited claim.
   * *Decided by eval: no repair turn* (`citation_retries=0`). Originally a failed check
     triggered one retry that told the model which sentences were uncited. On 100
     questions with hybrid + rerank
     ([RESULTS §2b](RESULTS.md#2b-end-to-end-hybrid--rerank-100-stratified-questions)),
     removing the repair kept fact recall the same (0.807 vs 0.796, inside the measured
     noise), cut P95 from 13.5 s to 9.8 s and P99 from 25.3 s to 13.3 s, and cut output
     tokens by a third. The cost is 0.5 dropped sentences per answer (63% of answers lose
     nothing), and those sentences rarely carried a gold fact.
   * *Found later: the filter's main cost is recency framing.* On conflicting_info
     questions, 11 of 20 answers lost the sentence saying which source is newer ("The
     Confluence page (updated 2025-12-03) is more recent than..."), because the model
     didn't cite it. Four of the six failures traced to this
     ([RESULTS §7](RESULTS.md#7-recency-framing-on-conflicting-info-questions)). We did
     not exempt such sentences from the check, which would weaken the guarantee that no
     claim goes uncited. Instead, a prompt rule asked the model to cite both documents in a
     recency comparison (`recency_cite_both`). That cut recency drops from 11/20 answers
     to 2/20, but conflicting_info stayed at 75% (within the one-question noise), the
     100-question sample slipped 3 points, and P95 rose about 3 s. *Not adopted.* Dropped
     sentences are now logged in every eval row, so this cost stays visible.
   * *Not adopted: "answer from the most recent document" tie-break*
     (`recency_prefer_newest`). It gave the best conflicting_info fact recall (0.927), but
     "fully correct" stayed at 75%. On 100 questions there were five correct-to-incorrect
     flips and no gains, because recency bias leaks into questions about an earlier
     context.
   * **Conclusion: the production prompt stays as is.** The four questions that fail under
     every variant are two retrieval misses (one side of the conflicting pair is not in the
     top 10) and two completeness misses. The remaining lever is retrieval (getting both
     versions of a fact into context), not the prompt.
   * *Then fixed in retrieval* (§6): with rerank depth 200 and the title hop, both versions
     reach the context for all 20 questions, qst_0428 becomes correct, and contradictions
     fall from 15% to 5%.
   * *Rejected: document dates in citation titles* (`citation_title_date`). No gain on
     conflicting_info (75% → 75%), and on 100 questions "fully correct" fell from 68% to
     61%, with seven losses and no gains. The prominent dates pushed the model to mention
     more conflicting versions, including on single-answer questions. The dates were
     already in every chunk's header, so they were never what was missing.
   * The repair turn even did harm once. On an info-not-found question, the "add a
     citation" instruction pushed the model from abstaining to a partial, tangential
     answer.
   * A middle option (repair only when ≥50% of the answer is uncited) never fired in 100
     questions, so uncited text is always a small fraction of an answer. The knob stays
     (`repair_min_uncited_fraction`) but isn't needed.

The model is also told to answer "not found" when the evidence doesn't support an answer.
That is how the 20 *info-not-found* questions are scored.

**Why not JSON-with-ids structured output:** that only guarantees the *format* of a
citation, not that the quoted text exists. Native citations give verified spans. The
trade-off is that native citations are incompatible with `output_config.format`, which we
don't need here.

---

## 8. Generation model and orchestration

* **Model:** `claude-opus-5-5` at **effort `low`** (adaptive thinking cannot be turned off
  on Opus 5.5; effort is the control). Grounded QA over ~10 chunks rarely benefits from
  deep reasoning, and P95 latency is a headline metric. Effort {low, medium} and a
  smaller model are swept against factuality and P95.
* **Refusal fallbacks:** server-side `fallbacks: "default"` is enabled, so a
  safety-classifier decline is retried on another model inside the same call.
* **No LangGraph (yet).** The pipeline is
  `retrieve → rerank → generate → validate → (retry once)`: a straight line with one
  bounded retry. Plain Python is easier to trace, test and profile for P99. LangGraph
  earns its place once there is real branching, for example query decomposition for
  *completeness* questions or an agentic multi-hop retrieval loop.

---

## 9. Evals

| What | Metric | How |
|---|---|---|
| Retrieval | **Context recall@k** | Fraction of gold doc IDs present in the final context (after rerank, deduped by document). |
| Retrieval | **Context precision** | Rank-aware: mean precision@i over the ranks i where a gold doc appears (average precision against gold labels). Plain precision@k is also reported. |
| Generation | **Factuality** | An LLM judge (Claude, structured output) checks each gold `answer_fact` (supported / missing / contradicted) and flags claims that contradict the gold answer. Reports fact recall and the contradiction rate. Info-not-found questions are scored on correct abstention. |
| Citations | **Citation validity** | Share of answer sentences that are cited, and share of citations whose document is a gold doc. |
| Latency | **P50 / P95 / P99** | End-to-end and per stage (embed, search, rerank, generate). |

Answers are also exported in the benchmark's own JSONL format
(`{question_id, answer, document_ids}`), so the official `metrics_based_eval` can be run
for leaderboard-comparable numbers.

Every eval run writes a JSON report with its full config, so any number in
`docs/RESULTS.md` can be reproduced.

---

## 10. Deployment: Cloud Run + Qdrant Cloud

| Choice | Why |
|---|---|
| **Cloud Run**, us-central1, 1 vCPU / 1 GiB, concurrency 20, timeout 60 s | The service is stateless and I/O-bound: a request spends ~95% of its time waiting on OpenAI, Cohere and Anthropic. 20 concurrent requests per instance cost almost no CPU. The container measured 239 MB of RAM, so 1 GiB leaves headroom. P99 is ~14 s, so 60 s is a generous timeout. |
| `min-instances=1`, `max-instances=3`, `--cpu-boost` | A warm instance keeps cold starts (container start, BM25 load, warmup) out of P99. The max caps how much API credit runaway traffic can spend. |
| **Private: `--no-allow-unauthenticated`** | Every `/ask` spends Opus, Cohere and OpenAI credit. Callers need a Google identity token, and reviewers get `roles/run.invoker`. Verified: unauthenticated requests get 403. |
| **Secrets in Secret Manager**, mounted as env vars from `:latest` | Keys are never in the image, the repo or plain service config. `deploy.sh` pipes them from `.env` straight into Secret Manager and adds a version only when a value changes. |
| **Two service accounts** | `provenance-run` (runtime) can only read its four secrets. `provenance-build` has `roles/run.builder`. New GCP projects no longer give Cloud Build's default account build permissions; the first deploy failed on exactly that. |
| **`.gcloudignore`** | `run deploy --source .` uploads the folder. Without the ignore file it would have sent `.env` and tens of GB of `data/` to Cloud Build. The upload is ~700 KB. |
| **Qdrant Cloud free tier**, GCP us-central1 (same region as Cloud Run) | No vector DB to operate. Same-region keeps search at tens of ms. To fit 1 GB of RAM: int8 vectors in RAM (~200 MB), float32 originals, **payloads and the BM25 index on disk**. |
| **Migrated, not re-indexed** (`deploy/migrate_to_cloud.py`) | Scroll from local, upsert over gRPC with the same IDs, vectors and payloads. 13 minutes and $0, against ~80 minutes and ~$12 to re-embed. It fails unless the point count matches. |

**Measured in production** (100-question eval sample, concurrency 4, client-observed;
`runs/*-cloudrun-load.json`). The current revision (`provenance-00002-m25`) runs rerank depth
200 + title hop (§6). The first revision, at depth 50, is shown for comparison:

| | Depth 50 P50 | P95 | P99 | **Depth 200 + hop P50** | **P95** | **P99** |
|---|---:|---:|---:|---:|---:|---:|
| **Client end to end** | 5.1 s | 9.5 s | 14.4 s | **5.5 s** | **9.9 s** | **14.8 s** |
| Platform overhead (network + Cloud Run + IAM) | 151 ms | 322 ms | 377 ms | 158 ms | 354 ms | 1,270 ms |
| Query embedding (OpenAI) | 218 ms | 532 ms | 600 ms | 215 ms | 390 ms | 924 ms |
| Qdrant Cloud search | 59 ms | 113 ms | 393 ms | 59 ms | 235 ms | 840 ms |
| Title hop (Qdrant Cloud, batched BM25) | – | – | – | 28 ms | 67 ms | 276 ms |
| Rerank (Cohere) | 605 ms | 652 ms | 1,231 ms | 814 ms | 870 ms | 1,033 ms |
| Generation (Opus) | 4.0 s | 8.5 s | 13.2 s | 4.1 s | 7.8 s | 13.5 s |
| recall@10 | 0.863 | | | **0.903** | | |

* **The retrieval change costs ~0.4 s at P50 and P95 in production,** close to the local
  +0.3 s. Most of it is the reranker reading 4× more chunks (+210 ms). The rest is the
  title hop (+28 ms) and a longer search tail, because Qdrant Cloud reads 4× more payloads
  from disk (search P95 113 → 235 ms).
* **recall@10 matches the local eval** (0.903 here, 0.912 locally). On the 86 questions
  scored in both production runs it rose from 0.850 to 0.903.
* **8 of 100 requests failed on the client side and are excluded.** Eight consecutive sends
  could not open a TCP connection from the test machine for ~20 s (`ConnectTimeout`). Cloud
  Run logged no failed requests and served only 200s, so those requests never arrived.
  Re-sent afterwards, all 8 returned 200 in 4.2–6.7 s. The table uses the 92 that
  completed.

* **Production matched the local eval at depth 50.** P50 / P95 / P99 were 5.1 / 9.5 / 14.4 s,
  against 5.0 / 9.8 / 13.3 s locally (RESULTS §2b). recall@10 was identical (0.863) on the
  same questions, which also confirms the migration copied the index faithfully.
* **The platform costs ~150 ms at P50.** Qdrant Cloud's free tier is ~2.5× slower than
  local Docker (59 vs 24 ms P50) because of its small CPU share and the on-disk sparse
  index. That's still ~1% of a request. Cohere is slightly faster from GCP (605 vs 693 ms).
* **Generation is ~80% of latency at every percentile.** The levers are on the model side
  (streaming for time to first token, or a smaller generator, each judged on the §2b eval),
  not the infrastructure.
* **Known limit:** as far as I know, Qdrant may suspend free-tier clusters after a period
  of inactivity. For anything beyond a demo, use a paid node with the same layout.
* **Known limit:** the client is pinned to `qdrant-client` 1.15 to match the local Docker
  server (1.15.4), while Qdrant Cloud runs 1.20.3. Every call the service makes works (the
  load test had zero errors), but the client warns about the gap. Next step: move local
  Qdrant and the client pin to 1.20 together.

