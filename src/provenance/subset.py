"""Build the development corpus (DECISIONS §1).

dev corpus = every gold document
           + the top-N BM25 neighbours of every question, mined from the FULL corpus
             (hard negatives: same topic, same entities, near-duplicates)
           + a random sample (background noise, keeps source proportions realistic)

A gold-plus-random subset makes retrieval far too easy. Mining neighbours from the full
corpus keeps the documents that actually confuse a retriever.

Mining uses title + header + the first `prefix_chars` of the body. That is enough to
find topical neighbours, and it keeps an in-memory BM25 over 512k docs practical on a
laptop. This index is only used to pick the subset; it is not the production retriever.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import bm25s
import Stemmer
from tqdm import tqdm

from .corpus import Corpus, load_questions


def build_dev_subset(
    dataset_dir: Path,
    out_path: Path,
    negatives_per_question: int = 50,
    n_random: int = 25_000,
    prefix_chars: int = 2_000,
    seed: int = 0,
) -> dict:
    corpus = Corpus(dataset_dir)
    questions = load_questions(dataset_dir)
    gold = {d for q in questions for d in q.expected_doc_ids if d in corpus.index}

    ids: list[str] = []
    texts: list[str] = []
    for doc in tqdm(corpus.iter(), total=len(corpus), desc="reading corpus"):
        ids.append(doc.doc_id)
        texts.append(f"{doc.header}\n{doc.body[:prefix_chars]}")

    stemmer = Stemmer.Stemmer("english")
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=True))
    del texts

    q_tokens = bm25s.tokenize([q.question for q in questions], stopwords="en", stemmer=stemmer)
    results, _ = retriever.retrieve(q_tokens, k=negatives_per_question, n_threads=-1)
    negatives = {ids[i] for row in results for i in row}

    rng = random.Random(seed)
    pool = [d for d in ids if d not in gold and d not in negatives]
    rand = set(rng.sample(pool, min(n_random, len(pool))))

    dev = sorted(gold | negatives | rand)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "n_docs": len(dev),
        "n_gold": len(gold),
        "n_hard_negatives": len(negatives - gold),
        "n_random": len(rand),
        "negatives_per_question": negatives_per_question,
        "prefix_chars": prefix_chars,
        "seed": seed,
        # how often BM25-on-prefix already finds the gold doc: a first keyword baseline
        "bm25_prefix_gold_recall_at_n": _recall(questions, results, ids),
    }
    out_path.write_text(json.dumps({"stats": stats, "doc_ids": dev}))
    return stats


def _recall(questions, results, ids) -> float:
    hits = total = 0
    for q, row in zip(questions, results):
        if not q.expected_doc_ids:
            continue
        found = {ids[i] for i in row}
        hits += sum(d in found for d in q.expected_doc_ids)
        total += len(q.expected_doc_ids)
    return round(hits / total, 4) if total else 0.0


def load_dev_subset(path: Path) -> list[str]:
    return json.loads(path.read_text())["doc_ids"]
