"""Structure-aware recursive chunking (DECISIONS §3).

1. Split each section into atoms that each fit the budget, trying the separators in
   order: paragraphs, then lines (which is where Slack, email and transcript turns
   break), then sentences, then words. Only fall back to cutting raw tokens when a
   single word run is over budget.
2. Pack atoms greedily into chunks of <= budget tokens. Overlap is carried as whole
   trailing atoms (a message, a line), never half a sentence.
3. Prepend the document header to every chunk, so a chunk from the middle of a thread
   still names its thread, customer and date (cheap "contextual retrieval").
4. Small-doc rule: a document whose body fits the budget stays one chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from .corpus import Document

_SEPARATORS = ("\n\n", "\n", ". ", " ")


@lru_cache(maxsize=1)
def _enc():
    # cl100k_base is the tokenizer used by text-embedding-3-*
    return tiktoken.get_encoding("cl100k_base")


def ntokens(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=()))


def truncate_tokens(text: str, n: int) -> str:
    toks = _enc().encode(text, disallowed_special=())
    return text if len(toks) <= n else _enc().decode(toks[:n]) + " …"


@dataclass
class Chunk:
    chunk_id: str  # f"{doc_id}:{index}"
    doc_id: str
    index: int
    n_chunks: int
    source: str
    title: str
    path: str
    created_at: str | None
    header: str
    body: str
    embed_text: str  # what is embedded and BM25-indexed
    # What the reranker and generator read: always the full metadata header (dates, people,
    # status) + body. Equal to embed_text when header=True. With header=False the index sees
    # only "[source] title", while the generator still sees the dates it needs to resolve
    # conflicts (DECISIONS §3, split header).
    display_text: str = ""

    def payload(self) -> dict:
        d = self.__dict__.copy()
        d.pop("embed_text")
        d["text"] = self.embed_text
        return d


def _split(text: str, budget: int, seps: tuple[str, ...] = _SEPARATORS) -> list[str]:
    """Split text into atoms of <= budget tokens, keeping separators attached."""
    if ntokens(text) <= budget:
        return [text]
    if not seps:
        toks = _enc().encode(text, disallowed_special=())
        return [_enc().decode(toks[i : i + budget]) for i in range(0, len(toks), budget)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split(text, budget, rest)
    parts = [p + sep for p in parts[:-1]] + [parts[-1]]
    atoms: list[str] = []
    for p in parts:
        if not p:
            continue
        atoms.extend([p] if ntokens(p) <= budget else _split(p, budget, rest))
    return atoms


def _pack(atoms: list[tuple[str, int]], budget: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur: list[tuple[str, int]] = []
    cur_tok = 0
    for atom, n in atoms:
        if cur and cur_tok + n > budget:
            chunks.append("".join(a for a, _ in cur).strip())
            # carry whole trailing atoms as overlap
            carry: list[tuple[str, int]] = []
            carry_tok = 0
            for a, an in reversed(cur):
                if carry_tok + an > overlap or a.startswith("## "):
                    break
                carry.insert(0, (a, an))
                carry_tok += an
            cur, cur_tok = carry, carry_tok
        cur.append((atom, n))
        cur_tok += n
    if cur:
        tail = "".join(a for a, _ in cur).strip()
        if tail:
            chunks.append(tail)
    return chunks


def chunk_document(
    doc: Document,
    chunk_tokens: int = 512,
    overlap_tokens: int = 64,
    header: bool = True,
    max_header_tokens: int = 120,
) -> list[Chunk]:
    # Both header variants are capped: some Slack "titles" are the whole first message (up to
    # 2,086 tokens), and an uncapped title repeated on every chunk broke the token budget.
    head = truncate_tokens(doc.header if header else f"[{doc.source}] {doc.title}", max_header_tokens)
    full_head = truncate_tokens(doc.header, max_header_tokens)
    budget = max(64, chunk_tokens - ntokens(head) - 2)

    body = doc.body
    if chunk_tokens <= 0 or ntokens(body) <= budget:  # whole-doc mode or small-doc rule
        pieces = [body]
    else:
        atoms: list[tuple[str, int]] = []
        for s in doc.sections:
            title_atom = f"## {s.name}\n"
            atoms.append((title_atom, ntokens(title_atom)))
            for a in _split(s.text + "\n\n", budget):
                atoms.append((a, ntokens(a)))
        pieces = _pack(atoms, budget, overlap_tokens)

    out = []
    for i, piece in enumerate(pieces):
        out.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{i}",
                doc_id=doc.doc_id,
                index=i,
                n_chunks=len(pieces),
                source=doc.source,
                title=doc.title,
                path=doc.path,
                created_at=doc.created_at,
                header=head,
                body=piece,
                embed_text=f"{head}\n---\n{piece}",
                display_text=f"{full_head}\n---\n{piece}",
            )
        )
    return out
