# Results

Every number here comes from a run report in `runs/` that records its full configuration.
Dev-corpus numbers (47,599 docs = 722 gold + 21,877 BM25 hard negatives + 25,000 random;
195,363 chunks) are optimistic relative to the full 512k corpus. See
[DECISIONS §1](DECISIONS.md#1-development-corpus-vs-full-corpus).

Retrieval metrics are document-level, at k = number of chunks in the generator's context.
Questions with no gold docs (high-level, info-not-found) are left out of the retrieval
metrics and scored on factuality and abstention instead.

> **Status (2026-12-05):** all retrieval modes, reranking, fusion, the diversity cap, the
> BM25 chunking sweep and ANN fidelity are measured on the full dev collection (dense
> vectors on all 195,363 chunks), plus a 100-question end-to-end run that settled the
> citation repair policy and the per-doc cap, and an embedding-dimension sweep (§5).
> Deployed to Cloud Run + Qdrant Cloud and load-tested; production latency is in
> [DECISIONS §10](DECISIONS.md#10-deployment-cloud-run--qdrant-cloud). The split-header
> experiment is done (header-on stays). §7 (recency): three generation-side fixes were measured
> and none was adopted. The persistent conflicting-info failures are explained: half are
> retrieval misses on one side of a conflicting pair, half are completeness misses.
> §8: the retrieval fix (rerank depth 200 + title hop) is **adopted**. It gets both sides of
> every conflict into context, and the depth change lifts recall and fact recall across
> all question types.

---

## 1. Keyword baseline (BM25 sparse in Qdrant, no rerank), all 470 scorable questions

Report: `runs/*-retrieval-keyword-cap3.json`

| Question type | n | recall@10 | first-stage recall (50 chunks) | MRR |
|---|---:|---:|---:|---:|
| basic | 175 | 0.811 | 0.931 | 0.660 |
| semantic | 125 | **0.408** | 0.664 | **0.291** |
| intra_document_reasoning | 40 | 1.000 | 1.000 | 0.875 |
| project_related | 40 | 0.554 | 0.854 | 0.879 |
| constrained | 30 | 0.833 | 0.950 | 0.886 |
| conflicting_info | 20 | 0.900 | 0.975 | 0.911 |
| completeness | 20 | 0.537 | 0.699 | 0.721 |
| miscellaneous | 20 | 0.950 | 1.000 | 0.857 |
| **overall** | **470** | **0.698** | **0.856** | **0.635** |

Context precision@10 is 0.621 overall.

**What it tells us**

* **Semantic questions are where BM25 fails** (recall 0.41, MRR 0.29). They are written to
  avoid word overlap. This is the case for dense retrieval, and the next run checks it.
  Example: qst_0002 asks about a "time limit", and the gold PR says "timebox". The gold doc
  is not in BM25's top 50.
* **Multi-doc questions lose on ranking, not on recall.** Project-related questions score
  0.55 at 10 chunks but 0.85 at 50. The documents are found but ranked too low, which is
  the case for a reranker.
* The full-corpus mining step (title + header + 2,000 chars, top-50 docs) already found 74%
  of gold docs, so keyword search alone is strong on jargon-heavy enterprise data.

**Per-document diversity cap (3 chunks per doc vs no cap):** recall@10 is 0.698 vs 0.697
overall and 0.554 vs 0.543 on project questions. **No measurable effect with BM25.** The
cap stays provisional and will be re-measured with hybrid retrieval and rerank.

**Latency: cold start owned the P99.** Keyword retrieval took P50 11 ms, P95 15 ms and
P99 480 ms. The slowest queries were each worker's first, which loads the BM25 encoder
(~470 ms). After adding an explicit `warmup()` (also called at API startup): P50 9 ms,
P95 13 ms, **P99 24 ms**.

---

## 2. End to end, keyword retrieval, 29 stratified questions (all 10 types)

Generator: `claude-opus-5-5`, effort `low`. Judge: `claude-opus-5-5`.

| Run | fact recall | fully correct | contradiction | repair rate | P50 | P95 | P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1: block-level citation check | 0.56 | 46% | 18% | 61% | 5.4 s | 10.9 s | 14.4 s |
| v2: sentence-level check + restatement allowance | 0.55 | 45% | 21% | 34% | 3.5 s | 10.5 s | 12.2 s |
| v2, no repair turn (drop uncited sentences) | 0.54 | 41% | 21% | 0% | 3.4 s | **6.1 s** | 9.1 s |

At n=29 one question is 3.4 points, so the quality differences between rows are noise.
The latency differences are not.

**What it tells us**

* **The P95 tail is entirely the citation repair turn.** Median latency is 2.9 s without a
  repair and 9.4 s with one. A repair re-generates the whole answer (median 1,017 output
  tokens against 242).
* **The first citation check had a granularity bug.** It judged each text block on its
  own, but Claude's citation output interleaves uncited framing ("The review found that ")
  with cited spans. Checking per sentence and allowing paraphrases of the quoted evidence
  cut the repair rate from 61% to 34%, with no loss in quality.
* **Contradictions trace back to the benchmark's planted noise.** They come from
  near-duplicate threads with different dates, the right standard with a value from
  another ticket, and outdated guidance stated before the newer FAQ. Those are retrieval
  and ranking failures. The judge's one-line reasons agreed with manual reading in every
  case.
* **Semantic questions abstained 71% of the time** (5 of 7). When retrieval misses, the
  system says "not found" instead of inventing an answer, so there were no contradictions
  on that type.

**Decision:** the repair turn was dropped after the 100-question run in §2b.

## 2b. End to end, hybrid + rerank, 100 stratified questions

Same seeded sample in every row (all 10 types). Generator and judge: `claude-opus-5-5`,
effort `low`. Retrieval: hybrid RRF + `rerank-v4.0-pro`, 10 chunks. Reports:
`runs/*-e2e-h-*.json`. Script: `runs/e2e_policy.sh`.

| Run | fact recall | fully correct | contradiction | abstained | citation precision / recall | repairs | dropped sentences | P50 | P95 | P99 | output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cap 3, repair always | 0.796 | 65% | 16% | 7% | 0.781 / 0.846 | 40% | 0.03 | 6.3 s | 13.5 s | 25.3 s | 691 |
| **cap 3, no repair** | **0.807** | **68%** | **13%** | 8% | 0.753 / 0.843 | 0% | 0.51 | **5.0 s** | **9.8 s** | **13.3 s** | **459** |
| cap 3, repair if ≥50% uncited | 0.803 | 64% | 14% | 8% | 0.763 / 0.849 | 0% | 0.49 | 5.1 s | 9.5 s | 11.8 s | 460 |
| cap 1, repair always | 0.740 | 55% | 17% | 7% | 0.714 / 0.852 | 50% | 0.08 | 7.0 s | 12.5 s | 18.3 s | 669 |

**A measured noise floor.** The "≥50%" threshold never fired, so rows 2 and 3 are the same
configuration run twice. They differ by 0.004 in fact recall, 4 points in "fully correct"
and 1 point in contradiction rate. **At n=100, differences under ~4 points in "fully
correct" are noise.** Fact recall, averaged over facts, is steadier.

**What it tells us**

* **Hybrid + rerank lifted quality a lot over the keyword pipeline:** fact recall 0.80 vs
  0.55 and fully correct 68% vs 41–46% (§2). The sample is larger and the questions
  differ, so treat it as a direction, not an exact delta.
* **The repair turn buys nothing measurable and costs the whole tail:** P95 +3.7 s, P99
  ×1.9, +50% output tokens. Dropping uncited sentences removes 0.5 sentences per answer
  (63% of answers lose none) without lowering fact recall. **Decision: no repair**
  (`citation_retries=0`). The citation guarantee is unchanged: an uncited claim never
  reaches the user.
* **Cap 1 is worse end to end, even though its retrieval is better.** Document recall@10
  was 0.880 vs 0.863, but fact recall fell to 0.740, and intra-document questions went
  from 88% to 25% fully correct. Example qst_0305: the answer depends on a detail from a
  second section of the gold doc, which cap 1 removed, so the model described the wrong
  response shape. **Decision: cap stays at 3.**
* **Where it still fails:**
  * Project-related questions: 0 of 8 fully correct, fact recall ~0.55. They need facts
    from up to 10 documents.
  * Semantic questions: 44–48% fully correct, which tracks their 0.66 retrieval recall.
  * Contradictions (13–16%), mostly from near-duplicate documents with different dates or
    values.

  All three are retrieval and ranking problems, not generation problems.
* **Latency is now generation-bound:** retrieval ~1.0 s, generation P50 4.0 s / P95 8.7 s.
  The next latency levers are streaming (time to first token) and a smaller generator
  model, and each needs this same eval to show it doesn't cost quality.

---

## 3. Retrieval mode × rerank × fusion

All 470 scorable questions, 512-token chunks, 3 chunks per doc max. Rerank = Cohere
`rerank-v4.0-pro` over the top 50 first-stage chunks. Reports: `runs/*-retrieval-{label}.json`.

| Mode | Rerank | recall@10 | ctx precision@10 | MRR | first-stage recall (50) | P50 | P95 |
|---|---|---:|---:|---:|---:|---:|---:|
| keyword | no | 0.698 | 0.621 | 0.635 | 0.856 | 9 ms | 13 ms |
| semantic | no | 0.547 | 0.446 | 0.467 | 0.699 | 222 ms | 347 ms |
| hybrid (RRF) | no | 0.730 | 0.619 | 0.635 | 0.862 | 220 ms | 344 ms |
| hybrid (DBSF) | no | 0.734 | 0.633 | 0.651 | 0.861 | | |
| keyword | yes | 0.819 | 0.798 | 0.811 | 0.854 | 714 ms | 846 ms |
| semantic | yes | 0.681 | 0.679 | 0.691 | 0.699 | | |
| **hybrid (RRF)** | **yes** | **0.837** | **0.811** | **0.824** | 0.862 | **918 ms** | **1,087 ms** |
| hybrid (DBSF) | yes | 0.832 | 0.812 | 0.824 | 0.861 | | |

Latency for hybrid + rerank, by stage: query embedding (OpenAI) P50 198 / P95 314 ms,
Qdrant search 24 / 34 ms, rerank (Cohere) 693 / 808 ms. Blank latency cells are runs where
the query embedding came from the local cache, which hides the OpenAI round trip
(see "A measurement bug" below). Their recall numbers are unaffected.

recall@10 by question type:

| Type | n | keyword | semantic | hybrid | keyword + rr | **hybrid + rr** | ceiling (hybrid top 50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| basic | 175 | 0.811 | 0.617 | 0.846 | 0.920 | **0.937** | 0.949 |
| semantic | 125 | 0.408 | 0.296 | 0.448 | 0.632 | **0.664** | 0.680 |
| intra_document_reasoning | 40 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| project_related | 40 | 0.554 | 0.451 | 0.598 | 0.652 | 0.640 | 0.796 |
| constrained | 30 | 0.833 | 0.817 | 0.900 | 0.933 | 0.950 | 0.967 |
| conflicting_info | 20 | 0.900 | 0.750 | 0.925 | 0.950 | 0.950 | 0.950 |
| completeness | 20 | 0.537 | 0.332 | 0.484 | 0.600 | 0.612 | 0.724 |
| miscellaneous | 20 | 0.950 | 0.900 | 1.000 | 1.000 | 1.000 | 1.000 |

**What it tells us**

* **Hybrid + rerank is the best configuration** (recall@10 0.837, MRR 0.824) and is the
  default. But most of the gain over plain BM25 comes from the **reranker** (+12 points),
  not from dense retrieval (+1.8 points on top of keyword + rerank).
* **Dense retrieval on its own is weak on this corpus**, worse than BM25 on every question
  type, including "semantic" (0.30 vs 0.41). Keyword beat dense on 121 questions and dense
  beat keyword on 41. It is not an indexing problem: stored vectors match their chunk text
  exactly, and ANN recall against exact search is 0.985 (§6). It comes from how the corpus
  is built. EnterpriseRAG-Bench is full of **topical near-duplicates**: several
  "marketplace private offer" threads, several "progressive rollout gating" designs. Dense
  retrieval finds the right *topic* and then can't tell the specific document apart,
  while BM25 matches the one rare word that separates them ("referral", "replayed",
  "escrow"). Example: qst_0180 asks for the mechanism that holds a release back "until a
  dry run with replayed requests" has passed. Dense returns three other rollout-gating
  designs. The gold doc is the PR "Traffic escrow and rehearse proxy".
* This happens even though the dev corpus is **biased in dense's favour**: its hard
  negatives were mined with BM25, so they are designed to confuse keyword search.
* **Dense still earns its place where it matters.** On semantic questions it lifts hybrid
  + rerank to 0.664 against 0.632 for keyword + rerank, and it raises the first-stage
  ceiling there. The cost: ~200 ms of query embedding latency, an OpenAI dependency at
  query time, and ~$12 of embeddings for the dev corpus. Keyword + rerank (0.819) is a
  credible **degraded mode** if the embedding API is down.
* **RRF vs DBSF: a tie** (0.837 vs 0.832 with rerank, 0.730 vs 0.734 without). RRF stays,
  because it uses only ranks and makes no assumption about how BM25 and cosine scores are
  distributed.
* **The reranker is now close to its ceiling** on most types (basic 0.937 against 0.949).
  The remaining gap is on project and completeness questions, where the ceiling is in
  ranking and diversity, not in the first stage. See the diversity cap below.

**A measurement bug the numbers exposed.** The first hybrid runs reported a P95 of 23 ms,
lower than the semantic run's 347 ms, which is impossible for a superset. The query
embeddings went through the same sqlite cache as document embeddings, so every run after
the first skipped the OpenAI call. Fix: query embeddings now skip the cache by default
(`query_embedding_cache=False`). In production, exact repeat questions are rare, and a
cache inside a Cloud Run container would not persist anyway. The hybrid rows above were
re-run with the fix. Recall was unchanged (0.837 vs 0.835, reranker noise) and latency
rose by ~200 ms.

### Per-document diversity cap (hybrid + rerank)

| Max chunks per doc | overall | project_related | completeness | semantic | P95 |
|---|---:|---:|---:|---:|---:|
| 1 | **0.847** | **0.739** | **0.633** | 0.672 | 869 ms |
| 3 *(default)* | 0.835 | 0.640 | 0.612 | 0.664 | 874 ms |
| off | 0.834 | 0.609 | 0.604 | 0.672 | 834 ms |

With BM25 alone the cap made no difference (§1). Behind the reranker it does: the
reranker tends to put several chunks of the best document at the top, which pushes other
gold documents out of the 10 slots. A cap of 1 adds **+10 points on project questions**
and +2 on completeness, and loses nothing on any other type.

**Why it wasn't adopted:** these metrics are document-level, so they can't see what
cap = 1 costs: a question whose answer spans two sections of one long document gets only
one of them. The end-to-end run (§2b) confirmed it. Cap 1 lowered fact recall from 0.796
to 0.740 and intra-document questions from 88% to 25% fully correct. **Cap stays at 3.**

## 4. Chunking sweep (BM25 + rerank; dense sweep pending)

Five collections, same 47,599 docs. Report: `runs/*-retrieval-sweep-*.json`.

| Chunking | Chunks | BM25 recall@10 | + rerank recall@10 | + rerank MRR | rerank P95 |
|---|---:|---:|---:|---:|---:|
| 256 tokens | 557,956 | 0.694 | 0.781 | 0.767 | 737 ms |
| **512 tokens** | 195,363 | 0.698 | 0.819 | 0.811 | 825 ms |
| 1024 tokens | 91,591 | 0.733 | 0.826 | 0.837 | 998 ms |
| whole document | 47,599 | 0.723 | 0.844 | 0.853 | 1,097 ms |
| 512, no header | 159,110 | 0.713 | 0.812 | 0.806 | |

**This table is misleading on its own.** At k = 10 chunks, ten whole documents carry
~4× the text of ten 512-token chunks, so bigger chunks "win" partly by putting more text in
the prompt (more generation cost and latency). The fair comparison holds the **context
size fixed at ~5k tokens**:

| ~5k-token context | overall | semantic | project_related | completeness |
|---|---:|---:|---:|---:|
| 20 × 256 | 0.809 | 0.560 | **0.714** | **0.694** |
| **10 × 512** | **0.819** | **0.632** | 0.652 | 0.600 |
| 5 × 1024 | 0.808 | 0.624 | 0.566 | 0.511 |
| ~2 whole docs | 0.778 | 0.632 | 0.452 | 0.265 |

**What it tells us**

* **512 tokens is the best single setting** at a fixed context budget, and it stays the
  default. 256 and 1024 are within about 1 point overall.
* **Question types pull in opposite directions.** Multi-doc questions want many small
  chunks (completeness: 0.69 at 20 × 256 against 0.27 with two whole docs), because small
  chunks cover more distinct documents. Semantic questions lose 7 points at 256 tokens,
  because a short chunk carries too little context to match a paraphrased question. A
  question-type router (many small chunks for "list all" questions) is a candidate
  improvement, worth testing only once hybrid retrieval is in.
* **The per-chunk header made no measurable difference with BM25 + rerank** (0.819 with,
  0.812 without; on 470 questions a difference that small isn't measurable). It slightly
  *hurt* BM25 on its own (0.698 vs 0.714), probably because the header repeats common
  metadata words in every chunk of a document. The header's main expected benefit is for
  dense embeddings of mid-document chunks, which is still untested.
* Caveat: this sweep is BM25 + rerank only. Dense embeddings may favour smaller chunks
  (one long chunk becomes one blurred vector), so the dense sweep can still overturn the
  512 default.

### Header on vs off, all retrieval modes (dense included)

512-token chunks, 470 questions. The no-header variant keeps a `[source] title` line
capped at 120 tokens. Reports: `runs/*-retrieval-nohdr-*.json`. Script:
`runs/header_dense.sh`.

| Mode | recall@10 with header | without | MRR with / without | first-stage recall (50) with / without |
|---|---:|---:|---:|---:|
| keyword | 0.698 | 0.713 | 0.635 / 0.642 | 0.856 / 0.855 |
| keyword + rerank | 0.819 | 0.812 | 0.811 / 0.806 | 0.854 / 0.855 |
| semantic | 0.547 | **0.563** | 0.467 / 0.457 | 0.699 / **0.725** |
| hybrid | 0.730 | 0.730 | 0.635 / 0.653 | 0.862 / **0.879** |
| hybrid + rerank | 0.837 | **0.845** | 0.824 / 0.830 | 0.862 / **0.879** |

By question type, semantic mode (with → without): semantic questions 0.296 → 0.352,
constrained 0.817 → 0.850, **conflicting_info 0.750 → 0.625**. For hybrid + rerank:
semantic 0.672 → 0.704, **conflicting_info 0.950 → 0.900**.

**What it tells us**

* **The header was expected to help dense retrieval and doesn't.** Without it, dense
  recall is slightly higher, and hybrid's first-stage pool is +1.7 points better (that
  number is reranker-independent). There are also 19% fewer chunks to embed and store.
  The repeated metadata pulls all of a document's chunks together in embedding space and
  dilutes what each vector says about its body text.
* **Conflicting-info questions lose without it.** They depend on dates and versions, which
  live in the header. At n=20 that's 1–2 questions, so it's a signal rather than a
  measurement. But the mechanism is plausible, and it matters for generation, because the
  generator sees exactly the indexed text, header included.
* **Split header, tested end to end (below):** better retrieval, no better answers. The
  default stays header-on.
* **Bug found on the way:** the no-header variant didn't cap the title. 85 Slack threads,
  whose "title" is the first message (up to 2,086 tokens), repeated it in every chunk, and
  one embedding batch exceeded OpenAI's 300k-token request limit. Fixed in both modes,
  with a regression test, and these rows use the fixed chunking.

### Split header, end to end

The first stage (BM25 + dense) indexes chunks **without** the metadata header. The reranker
and generator read the **full** header + body (`display_text`), exactly like the baseline.
So the only change is the index text. Same seeded questions as §2b. Reports:
`runs/*-e2e-split-hdr.json` and `runs/*-e2e-conflict-*.json`. Script:
`runs/e2e_split_header.sh`.

| Run | n | fact recall | fully correct | contradiction | recall@10 | P95 |
|---|---:|---:|---:|---:|---:|---:|
| header-on (baseline, §2b) | 100 | **0.807** | **68%** | **13%** | 0.863 | 9.8 s |
| split header | 100 | 0.799 | 65% | 15% | **0.887** | 13.6 s |
| header-on, all conflicting_info | 20 | **0.898** | **75%** | **15%** | 0.950 | 6.8 s |
| split header, all conflicting_info | 20 | 0.871 | 60% | 20% | 0.925 | 6.4 s |

**What it tells us**

* **Retrieval improved (+2.4 recall@10) and answers didn't.** Fact recall 0.799 vs 0.807
  and fully correct 65% vs 68% are both inside the measured noise floor (§2b). This is the
  second time in the project that a retrieval gain failed to carry through to answers
  (after the per-doc cap of 1).
* **Conflicting-info: no gain, possibly a loss.** Across all 20 questions, 4 went from
  correct to wrong and 1 the other way. All four losses **cited the same documents** as the
  baseline and failed the same way: they stated the older value without marking it
  outdated. Retrieval recall was identical on 19 of 20 questions, so this is a fragility in
  how the generator frames recency (the chunks it read were cut differently and arrived in
  a different order), not missing evidence. n=20 is small, but the failure mode is
  consistent.
* **Decision: header-on stays the default**, in the index and for the generator. The split
  header adds a second text field and a re-index of production for a retrieval gain that
  doesn't change answers. The `display_text` field stays in the code (it defaults to the
  indexed text), so the option costs nothing.
* **What this points to:** recency framing is the weak spot. Even the baseline gets 15% of
  conflicting-info questions contradicted. The direct fix is on the generation side, not
  the index: put each document's date into the citation document's title, so recency is
  visible however the chunks are cut or ordered.

## 5. Embedding dimensions (256 / 1024 / 3072)

`text-embedding-3-large`, all 470 scorable questions, the same 195,363 chunks and BM25
vectors in every collection. Only the dense vectors differ. Reports:
`runs/*-retrieval-dims-*.json` and `runs/*-ann-erb_dev_d*.json`. Scripts:
`runs/embed_dims.py`, `runs/build_dims_collection.py`, `runs/dims_eval*.sh`.

**One embedding run instead of three.** The model is Matryoshka-trained, so the 256-d and
1024-d vectors were made by truncating the 3072-d vectors and re-normalising. Checked
against the API's own `dimensions` output: mean cosine 0.99999 at 1024-d (4,096 chunks)
and 0.99997 at 256-d. The comparison cost ~$13 instead of ~$39.

| Dims | dense-only recall@10 | dense-only MRR | dense first-stage recall (50) | **hybrid + rerank recall@10** | Qdrant search P95 (hybrid) | int8 RAM at 2M chunks |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.486 | 0.390 | 0.649 | 0.829 | 37 ms | ~0.5 GB |
| **1024** | 0.547 | 0.467 | 0.699 | **0.837** | **34 ms** | **~2 GB** |
| 3072 | 0.573 | 0.489 | 0.737 | 0.831 | 104 ms | ~6 GB |

ANN fidelity (int8 + rescore, `ef=128`): 0.980 / 0.985 / 0.988. Dense-only search P50 at
`ef=128`: 4.7 / 5.5 / 27.6 ms.

**What it tells us**

* **Dense-only quality rises with dimension, with diminishing returns**: +6.1 points from
  256 to 1024, then +2.6 from 1024 to 3072. 1024-d gets 70% of the 256 → 3072 gain at a
  third of 3072's memory.
* **The full system is flat across dimensions** (0.829 / 0.837 / 0.831, a spread within
  reranker noise). BM25 and the reranker absorb the dense differences, which is consistent
  with §3: dense contributes ~2 points to the final ranking. Extra dimensions mostly
  improve candidates the reranker would have found anyway.
* **3072-d costs real latency** at the vector store. Hybrid search P95 triples (34 → 104
  ms), and a dense-only search goes from 5.5 to 27.6 ms P50.
* **At 3072-d, quantization stops being optional.** Without the int8 copy in RAM, the
  search reads float32 originals from disk: 299 ms P50 at `ef=128`, against 28 ms with
  int8. At 1024-d the originals (0.8 GB) fit in the OS page cache, so it didn't matter;
  at 3072-d (2.4 GB) they don't. This is the measured case for `on_disk` + `always_ram`
  int8 (DECISIONS §5).
* **Decision: 1024 stays.** It is the best measured full-system setting, keeps most of
  the dense-only quality (which matters for semantic questions and for the hybrid
  ceiling), and fits in ~2 GB of RAM at full-corpus scale. **256-d is a measured fallback**
  if RAM becomes the constraint: −0.8 points end to end for 4× less vector memory.

**Process note.** The first 3072-d build silently produced an empty collection. The
batched upsert (512 points × 3072 floats, ~15 MB of JSON) timed out, the error was hidden
by a shell pipe, and the "indexing finished" check passed trivially on 0 of 0 points. The
reports from that run are kept, renamed `*.INVALID-empty-collection.json`. The builder now
scales the batch size with dimension, waits for each write, and fails unless the stored
point count matches the source.

## 6. Qdrant parameters: ANN recall vs exact search

500 question embeddings, top 50 chunks, `m=16`, `ef_construct=128`, 195,363 vectors at
1024-d. Ground truth = Qdrant `exact=True` (brute force over float32 originals).
Report: `runs/*-ann-erb_dev.json`.

| `hnsw_ef` | int8 + rescore (×2 oversampling) | float32 HNSW only |
|---:|---:|---:|
| 32 | 0.957 (5.2 / 6.6 ms) | 0.906 (5.1 / 6.5 ms) |
| 64 | 0.978 (5.3 / 6.6 ms) | 0.957 (5.4 / 6.7 ms) |
| **128** | **0.985 (5.5 / 6.9 ms)** | 0.985 (5.8 / 7.6 ms) |
| 256 | 0.996 (5.8 / 7.0 ms) | 0.996 (6.7 / 8.0 ms) |

ANN recall@50 (P50 / P95 search latency).

**What it tells us**

* **The index is not where quality is lost.** At the default `ef=128` the index returns
  98.5% of the true top-50 neighbours, and the reranker sees 50 candidates, so a lost
  neighbour has to have been a borderline one to matter. Every recall gap in §3 comes from the embedding
  model or BM25, not from Qdrant.
* **int8 quantization costs nothing here and helps at low `ef`.** Because of the 2×
  oversampling, the quantized search scans 100 candidates and rescores them with the
  float32 originals, so at `ef=32` it is *more* accurate than plain HNSW (0.957 vs 0.906).
  Meanwhile the in-RAM vector footprint drops 4× (DECISIONS §4).
* **Latency is flat across `ef`** (a P95 spread of 1.4 ms) because at this scale search is
  ~1% of the request. `ef=256` would buy +1.1 points of ANN recall for ~0.1 ms. It isn't
  worth changing now, but it's the first knob to turn at 2M+ vectors, where HNSW recall
  usually drops.
* **`m` was not swept.** With ANN recall already at 0.985, a denser graph (`m=32`) would
  double graph memory to recover at most 1.5 points that the reranker mostly doesn't see.
  Revisit on the full corpus.

---

## 7. Recency framing on conflicting-info questions

The benchmark's *conflicting_info* questions have an older and a newer answer in different
documents. To be scored correct, an answer must give the current value and, if it mentions
the old one, mark it as outdated. Header-on baseline: 75% correct, 15% contradicted, with
every loss citing the right documents
([§4 split header](#split-header-end-to-end)). So the failure is in generation, not
retrieval.

### Attempt 1: document date in each citation title (rejected)

Hypothesis: the model can't easily tell which source is newer. Every chunk's header already
contains the date, but inside a long `key: value | ...` metadata line with source-specific
key names (`created_at`, `last_modified`, `first_message_ts` as epoch seconds, ...). So the
generator was given a normalised date in the document title, e.g.
`Rollout plan (google_drive, doc_123, dated 2026-03-18)` (`citation_title_date=true`).

| Run | n | Fact recall | Fully correct | Contradiction | P95 |
|---|---:|---:|---:|---:|---:|
| Baseline, all conflicting_info | 20 | 0.898 | **75%** | **15%** | 6.8 s |
| Dated titles, all conflicting_info | 20 | 0.902 | **75%** | **15%** | 6.9 s |
| Baseline, stratified sample | 100 | **0.807** | **68%** | **13%** | 9.8 s |
| Dated titles, stratified sample | 100 | 0.796 | 61% | 17% | 9.4 s |

* **No gain on the target.** On conflicting_info: one question gained, one lost, and both
  cited the same documents as the baseline.
* **A loss on the 100-question sample.** Seven questions went from correct to incorrect
  and none went the other way. A 7–0 split is unlikely to be noise (sign test p ≈ 0.016),
  even though 7 points is only just above the ~4-point noise floor.
* **The mechanism shows in the answers.** With dates prominent, the model brought in more
  "other versions" of the facts: "In that version, the incident was declared Sev1 at
  17:23...", "Other threads differ...". The prompt rule asks it to mention conflicting
  sources, and dates made those conflicts more visible, including on *basic* questions
  that have a single right answer. Contradictions rose from 13 to 17.
* Reports: `runs/*-e2e-conflict-title-date.json`, `runs/*-e2e-title-date.json`. The flag
  stays in the code, off, so the run can be reproduced.

### Root cause: the citation filter deletes the recency sentence

The flip details showed answers like "It suggested buckets: short(<64)...", where "it" has
nothing to refer to. The sentence that introduced the old source had been removed. So the
eval rows now record the **text** of every sentence that the coverage check drops, not just
the count, and the 20 conflicting_info questions were re-run on the production config
(`runs/*-e2e-conflict-hdr-dropped.json`; 70% correct, one question off the earlier 75%,
which is within n=20 noise):

| | Answers |
|---|---:|
| Had at least one sentence dropped as uncited | 14 / 20 |
| Had a **recency sentence** dropped | **11 / 20** |
| Failures whose recency sentence was dropped | **4 / 6** |

Typical dropped sentences:

* "The post-merge notes are more recent (last modified 2026-03-05, versus the PR's
  2026-02-22 update) and supersede that."
* "The Confluence page (updated 2025-12-03) is more recent than the Linear issue (updated
  2025-11-20)."
* "That email is more recent than the playbook, which was last updated in February 2026."

**The model was already reading the dates and framing recency correctly.** Our
sentence-level coverage check
([DECISIONS §7](DECISIONS.md#7-enforced-citations)) removed that framing because the
sentence carried no citation. What remained was the old value stated flatly, which the
judge then scored as a contradiction. That explains both experiments:

* **Dated titles changed nothing**, because missing dates were never the problem.
* **The split header lost on conflicting_info**, because different chunk boundaries
  changed which sentences happened to get a citation.

### Attempt 2: cite both documents in the recency sentence (works as intended, not adopted)

This fix keeps enforcement strict. The recency comparison is a factual claim backed by the
dates in each document's header, which is part of the cited text. So the prompt's
conflict rule now says to cite both documents in that sentence, and warns that uncited
sentences are removed (`recency_cite_both=true`). Only that one line of the prompt changes.
The checker gets no exemption.

| Run | n | Fact recall | Fully correct | Contradiction | Dropped sentences / answer | P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline, all conflicting_info (two runs) | 20 | 0.889–0.898 | 70–75% | 15% | 0.75–0.90 | 4.8 / 6.5–6.8 s |
| Cite both, all conflicting_info | 20 | 0.879 | 75% | **10%** | **0.25** | 5.8 / 12.1 s |
| Baseline, stratified sample | 100 | **0.807** | **68%** | **13%** | 0.51 | **5.0 / 9.8 s** |
| Cite both, stratified sample | 100 | 0.796 | 65% | 15% | 0.47 | 5.8 / 12.9 s |

* **The mechanism is fixed.** Answers that lost a recency sentence fell from 11 of 20 to 2
  of 20.
* **The score barely moved.** Two failures were fixed (the ones whose recency sentence had
  been dropped). One new failure appeared: the model called the old rate "less recent",
  and the judge wanted it called outdated. Net: 75% correct, inside the ±5-point
  (one-question) swing seen between two identical baseline runs. Contradictions fell from 3
  questions to 2, which is too few to call a gain.
* **It costs elsewhere.** On the 100-question sample, "fully correct" fell from 68% to 65%
  (noise) and contradictions rose from 13% to 15%. The model also started adding recency
  comparisons to questions with a single answer (11 of 100 answers). P50 rose by 0.8 s and
  P95 by about 3 s. Median output tokens rose 12% (P95 25%). The rest of the P95 rise is
  likely API variance on a small sample, but it was not separated out.
* **Decision: not adopted** (`recency_cite_both` stays off). It fixes the measured
  mechanism, but the gain on the target isn't distinguishable from noise, and it costs
  latency and some quality on other question types.

### Attempt 3: answer from the most recent document (not adopted)

Two remaining failures opened with the older value, and the prompt's "most specific
document" rule has no tie-break by date. So the direct-answer line now says: if documents
disagree, the current answer is in the most recent one, and the older value should be
called outdated (`recency_prefer_newest=true`).

| Run | n | Fact recall | Fully correct | Contradiction | P50 / P95 |
|---|---:|---:|---:|---:|---:|
| Baseline, all conflicting_info (two runs) | 20 | 0.889–0.898 | 70–75% | 15% | 4.8 / 6.5–6.8 s |
| Prefer newest, all conflicting_info | 20 | **0.927** | 75% | **10%** | 5.0 / 8.1 s |
| Baseline, stratified sample | 100 | 0.807 | **68%** | **13%** | 5.0 / **9.8 s** |
| Prefer newest, stratified sample | 100 | 0.813 | 63% | 16% | 5.0 / 11.3 s |

* **On the target it's the best variant so far, but still not beyond noise.** Fact recall
  rose 3–4 points and citation recall reached 0.95. "Fully correct" stayed at 75%: two
  questions fixed, one lost (again "different" rather than "outdated").
* **It costs on other questions, as predicted.** On the 100-question sample, five
  questions went from correct to incorrect and none went the other way. Most were
  single-answer questions where a later document says something different, and the
  question asks about the earlier context. For example, "what timeline did support share
  with the customer" now also gives the later postmortem's times, and an OAuth-scopes
  answer adds "a newer 2026 update" that the question wasn't about. This is the same
  failure mode as the dated titles: **making recency salient leaks into questions where
  the newest document is not the right one.**
* **Decision: not adopted.**

### What the remaining failures actually are

The same four questions fail under every variant (baseline, split header, dated titles,
cite-both, prefer-newest):

| Question | Cause | Prompt-fixable? |
|---|---|---|
| qst_0428 (pricing breakpoints) | **Retrieval:** the newer document is not in the top 10, so the model only has the old values | No. **Fixed by retrieval in §8** |
| qst_0414 (GPU incident root cause) | **Retrieval:** the *older* document is missing, so the answer can't say what was first suspected | No. Retrieved in §8, but the answer still omits the earlier hypothesis |
| qst_0413 (approval needed?) | Completeness: the answer hedges instead of saying "no approval is recorded" | Marginal |
| qst_0430 (CMK on Hosted) | Completeness: the answer is now right on recency but omits the Private/Dedicated options | Marginal |

So the conflicting_info ceiling at roughly 75–80% is now explained: half of the persistent
failures are retrieval misses on one side of a conflicting pair (recall@10 0.5 on both).
The other half are completeness misses that the judge scores strictly. Further prompt work
here would trade quality on other question types for gains that are within noise. The
lever that remains is retrieval of *both* sides of a conflict. That is §8.

Lessons from the four recency experiments (split header, dated titles, cite-both, prefer-newest):

1. **Record what the guardrail removes.** Dropped-sentence text is now saved in every eval
   row. Without it, the citation filter's cost was invisible, because the earlier claim
   that dropped sentences "rarely carried a gold fact" was true for facts but not for
   framing.
2. **At n=20, one question is 5 points.** Two identical baseline runs differed by one
   question. None of the four interventions moved conflicting_info beyond that.
3. **A correct root cause doesn't guarantee a score gain.** The diagnosis was confirmed
   (11 of 20 → 2 of 20) and still explained only part of the failures.
4. **Always run the broad sample next to the target set.** Both recency-salience variants
   looked neutral or positive on conflicting_info. Only the 100-question sample showed
   their cost: 7–0 and 5–0 correct-to-incorrect splits.
5. **Check that the evidence was retrieved before blaming generation.** Two of the
   failures I attributed to the prompt had half their gold pair missing from the context.

Reports: `runs/*-e2e-conflict-cite-both.json`, `runs/*-e2e-cite-both.json`,
`runs/*-e2e-conflict-prefer-newest.json`, `runs/*-e2e-prefer-newest.json`.

---

## 8. Retrieving both sides of a conflict, and rerank depth

### Diagnosis: where the missing documents were

Of the 40 gold documents for the 20 conflicting_info questions, two were missing from the
generator's top 10, and they failed for different reasons:

* **qst_0428 (pricing breakpoints): too deep.** The newer document is at roughly unique-doc
  rank 36 in the first stage, beyond the 50 chunks the reranker saw. When the reranker
  does see it, it ranks it **#2**. The fix is rerank depth.
* **qst_0414 (GPU incident): no shared words.** The question names "INC-9821", which only
  the Jira ticket contains. The customer email about the same incident never mentions it,
  so it isn't in the top 200 at all. But its subject line shares the Jira title's topic
  words ("inference latency spike + 5xx … Crucible Health"). The fix is a second,
  keyword-only query on the titles of the top results.

Two mistakes were caught during the diagnosis, and both are worth knowing:

1. **The probe changed what it measured.** `first_k = max(rerank_candidates, final_k)`, so
   asking for 200 results to inspect the ranks also raised the first-stage depth to 200.
   The first rank table described a different system. Every number below was measured at
   the real `final_k=10`.
2. **The first-stage top 1 is not stable.** Query embeddings vary slightly between calls,
   and RRF swapped ranks 1 and 2 for qst_0414 between runs. A hop on the top-1 title alone
   worked in one run and not the next. The hop now queries the titles of the **top 3**
   documents in one batched Qdrant call, and each setup was checked twice.

### The fix

* **`rerank_candidates` 50 → 200.** With `prefetch_limit=100` per retriever, that is
  ~180 unique fused chunks.
* **`title_hop=20`.** BM25 queries on the titles of the top 3 first-stage documents add up
  to 20 chunks each, skipping chunks already present and the top documents themselves.
  The reranker then scores everything against the original question. The hop is local
  BM25 plus one Qdrant call, at P50 9 ms and P95 13 ms, with no extra OpenAI or Cohere
  call.

### Retrieval, all 470 scorable questions

| Setup | recall@10 | ctx precision@10 | MRR | conflicting_info | semantic | completeness | P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (50 candidates) | 0.837 | 0.812 | 0.824 | 0.950 | 0.672 | 0.604 | 940 / 1,122 ms |
| + title hop | 0.848 | 0.815 | 0.826 | **0.975** | 0.704 | 0.612 | 1,050 / 1,192 ms |
| 200 candidates | 0.881 | 0.843 | 0.859 | 0.950 | 0.792 | **0.642** | 1,160 / 1,370 ms |
| **200 candidates + title hop** | **0.887** | **0.846** | **0.860** | **0.975** | **0.816** | 0.627 | 1,180 / 1,400 ms |

* **The surprise is depth, not the hop.** `rerank_candidates=50` was a default that was
  never swept. Raising it to 200 adds **4.4 points of recall overall and 12 on semantic
  questions**, the type where BM25 and dense both rank the right document too low for a
  50-chunk cut. Per question: 34 up and 9 down.
* **The hop does its narrow job.** It recovers the missing side of qst_0414 (conflicting_info
  0.950 → 0.975), with +1.1 points overall at 50 candidates (9 questions up, 1 down) and
  +0.6 at 200.
* **Cost:** the rerank call reads ~4× more chunks, at +220 ms P50 and +250 ms P95 for
  retrieval. On billing, Cohere's pricing FAQ defines a search as one query with up to 100
  documents, and splits documents over 500 tokens into extra documents. So rerank billing
  per question at least doubles, and our ~512-token chunks could count as two documents
  each. The exact Rerank 4.0 Pro price was not on the pages checked.

Reports: `runs/*-retrieval-cf-{base,hop20,cand200,cand200-hop20}.json`.

### End to end (200 candidates + title hop)

| Run | n | recall@10 | Fact recall | Fully correct | Contradiction | Citation recall | P50 / P95 / P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, all conflicting_info (two runs) | 20 | 0.950 | 0.889–0.898 | 70–75% | 15% | 0.90 | 4.8 / 6.5–6.8 / 8.3–8.5 s |
| Fix, all conflicting_info | 20 | **0.975** | **0.924** | 65% | **5%** | 0.875 | 5.1 / 6.6 / 8.3 s |
| Baseline, stratified sample | 100 | 0.863 | 0.807 | 68% | 13% | 0.843 | 5.0 / 9.8 / 13.3 s |
| Fix, stratified sample | 100 | **0.912** | **0.838** | 66% | 13% | **0.899** | 5.3 / 10.1 / 14.6 s |

* **Both sides of every conflict are now in context.** recall@10 is 1.0 on all 20
  conflicting_info questions. qst_0428, which failed under every prompt variant in §7, is
  now correct. Contradictions fell from three questions to one.
* **"Fully correct" on conflicting_info is noise-dominated.** The four new "losses" are
  judge wording standards: an old value called a "proposal" or "temporary legacy alias"
  rather than "outdated". qst_0414 now has both documents but still omits the earlier
  hypothesis. At n=20 this column has moved between 60% and 75% across every variant,
  with no change in retrieval.
* **On the 100-question sample the gains are real where retrieval changed.** Fact recall
  rose by 3.1 points, compared with a spread of ~1.7 points across all the earlier
  variants. Citation recall rose 5.6 and citation precision 4.3. Of the 7 questions whose
  recall improved, 5 became correct and none became incorrect.
* **"Fully correct" is flat** (8 up, 10 down, all within noise). The losses are on
  questions whose retrieval did not change. A different candidate pool changes which
  chunks of the same documents reach the top 10, and with it the answer.
* **Latency:** +0.3 s at P50 and P95. That's small next to the ~4 s generation time.

**Decision: adopted** (`rerank_candidates=200`, `title_hop=20`). Unlike the prompt
variants in §7, this is the first change in the recency work that improves several
measures (retrieval, fact recall, citation recall and precision, conflict contradictions)
with no measured quality loss. The cost is ~0.3 s and at least 2× rerank billing. The
hop's separate end-to-end contribution was not isolated: it adds 0.6 recall points at
200 candidates for about 10 ms, and the configuration that ships is the one that was
measured.

Reports: `runs/*-e2e-conflict-cand200-hop20.json`, `runs/*-e2e-cand200-hop20.json`.

**Deployed** as Cloud Run revision `provenance-00002-m25`. In production: recall@10 0.903,
and client P50 / P95 5.5 / 9.9 s, +0.4 s against the depth-50 revision
([DECISIONS §10](DECISIONS.md#10-deployment-cloud-run--qdrant-cloud)).
