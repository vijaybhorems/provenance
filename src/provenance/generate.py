"""Answer generation with enforced citations (DECISIONS §7, §8).

Enforcement has three layers:

1. Provider-verified spans. Each retrieved chunk is a `document` content block with
   citations enabled. Claude's citations come back as structured pointers
   (document_index plus char range plus cited_text) into documents we supplied. A
   citation cannot reference a source that wasn't retrieved.
2. Our own checks. We re-verify that every cited_text is literally present at its char
   range in the chunk (invalid ones are dropped). Then every answer sentence that makes
   a claim must carry at least one citation.
3. Repair or abstain. On uncited claims we continue the conversation once, naming the
   offending sentences. Whatever is still uncited after that is removed. If no cited
   content survives, the answer becomes an explicit "not found".
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import anthropic

from .config import Settings
from .retrieval import Hit

ABSTAIN_MARKER = "NOT_FOUND"
ABSTAIN_TEXT = "I couldn't find an answer to this in the company documents I searched."

SYSTEM = f"""You answer questions for employees of Redwood Inference using only the company documents provided.

Rules:
- Use only the provided documents. Every factual statement must be supported by a citation to the document it came from.
- Do not add background knowledge, summaries or conclusions that are not in the documents.
- Start with the direct answer in one to three sentences, taken from the document that most specifically matches the question. Add detail only when the question asks for it.
- If other documents give a conflicting answer to the same question, mention it in one short sentence with its citation, and say which is more recent when the dates show it. Ignore documents that are about something else.
- When the question asks for a list or "all" of something, include every relevant item you find across the documents.
- Do not repeat document metadata (authors, IDs, dates) unless the question asks for it.
- Keep the answer under about 120 words unless the question asks for a list or several items.
- If the documents do not contain the answer, reply with exactly "{ABSTAIN_MARKER}" and nothing else."""

_RECENCY_RULE = '- If other documents give a conflicting answer to the same question, mention it in one short sentence with its citation, and say which is more recent when the dates show it. Ignore documents that are about something else.'
assert _RECENCY_RULE in SYSTEM

# Variant measured in RESULTS §7. Sentences without a citation are deleted by the coverage
# check, and "X is more recent than Y" sentences were the main casualty. The dates sit in
# each document's header, so the comparison can be cited like any other claim.
_RECENCY_CITE_BOTH = (
    "- If other documents give a conflicting answer to the same question, mention it in one short sentence "
    "with its citation. When the dates show which is more recent, say so, and cite both documents in that "
    "sentence: each document's date is in its header. A sentence without a citation is removed from the answer. "
    "Ignore documents that are about something else."
)


_DIRECT_RULE = '- Start with the direct answer in one to three sentences, taken from the document that most specifically matches the question. Add detail only when the question asks for it.'
assert _DIRECT_RULE in SYSTEM

# Variant measured in RESULTS §7. The remaining recency failures opened with the older value:
# "most specific document" had no tie-break by date when two documents disagree.
_DIRECT_PREFER_NEWEST = (
    "- Start with the direct answer in one to three sentences, taken from the document that most specifically "
    "matches the question. If documents disagree on that answer, the current answer is the one in the most "
    "recent document (each document's date is in its header); call the older value outdated. "
    "Add detail only when the question asks for it."
)


def system_prompt(s: Settings) -> str:
    out = SYSTEM
    if s.recency_cite_both:
        out = out.replace(_RECENCY_RULE, _RECENCY_CITE_BOTH)
    if s.recency_prefer_newest:
        out = out.replace(_DIRECT_RULE, _DIRECT_PREFER_NEWEST)
    return out


_WORD = re.compile(r"[A-Za-z0-9]")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class Citation:
    n: int  # display number, one per cited document
    doc_id: str
    chunk_id: str
    source: str
    title: str
    cited_text: str


@dataclass
class Answer:
    text: str  # answer with [n] markers
    citations: list[Citation]
    abstained: bool
    retries: int = 0
    dropped_uncited: list[str] = field(default_factory=list)
    invalid_citations: int = 0
    usage: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)

    @property
    def cited_doc_ids(self) -> list[str]:
        return list(dict.fromkeys(c.doc_id for c in self.citations))


def _is_claim(sentence: str, min_words: int = 6) -> bool:
    s = sentence.strip()
    if not s or s.endswith(":"):  # lead-in like "The limits are:" introduces cited items
        return False
    words = [w for w in s.split() if _WORD.search(w)]
    return len(words) >= min_words


@dataclass
class _Segment:
    text: str
    cites: list[tuple[int, str]]  # (document_index, cited_text)


def _segments(content, hits: list[Hit]) -> tuple[list[_Segment], int]:
    segs, invalid = [], 0
    for block in content:
        if getattr(block, "type", None) != "text":
            continue  # thinking / fallback blocks
        cites = []
        for c in getattr(block, "citations", None) or []:
            idx = getattr(c, "document_index", None)
            if idx is None or not (0 <= idx < len(hits)):
                invalid += 1
                continue
            src = hits[idx].text
            start, end = getattr(c, "start_char_index", None), getattr(c, "end_char_index", None)
            ok = start is not None and src[start:end] == c.cited_text
            ok = ok or " ".join(c.cited_text.split()) in " ".join(src.split())
            if ok:
                cites.append((idx, c.cited_text))
            else:
                invalid += 1
        segs.append(_Segment(block.text, cites))
    return segs, invalid


_CONTENT_WORD = re.compile(r"[a-z0-9][a-z0-9_.\-/%]*[a-z0-9%]|[0-9]")
_STOP = set("this that with from were was are have has been they them their there which when what will would "
            "about into than then also only other some such more most very each both these those".split())


def _content_words(text: str) -> set[str]:
    return {w for w in _CONTENT_WORD.findall(text.lower()) if len(w) > 3 and w not in _STOP}


def _uncited_spans(segs: list[_Segment], attribution_threshold: float = 0.6) -> list[tuple[int, int, str]]:
    """Claim sentences with no citation, as (start, end, text) offsets into the joined answer.

    Checked per sentence, not per text block: Claude's citation output interleaves
    uncited framing ("The review found that ") with cited spans, and a sentence counts as
    cited if any part of it carries a citation. An uncited sentence whose content words
    mostly appear in the answer's verified quotes only restates the evidence (for example
    a paraphrase before the quote), so it is not flagged.
    """
    full = "".join(s.text for s in segs)
    cited = [False] * len(full)
    pos = 0
    for s in segs:
        if s.cites:
            cited[pos : pos + len(s.text)] = [True] * len(s.text)
        pos += len(s.text)
    evidence = _content_words(" ".join(t for s in segs for _, t in s.cites))

    out, start = [], 0
    for m in list(_SENT.finditer(full)) + [None]:
        end = m.start() if m else len(full)
        sentence = full[start:end]
        if sentence.strip() and not any(cited[start:end]) and _is_claim(sentence):
            words = _content_words(sentence)
            restated = words and len(words & evidence) / len(words) >= attribution_threshold
            if not restated:
                lead = len(sentence) - len(sentence.lstrip())
                out.append((start + lead, end, sentence.strip()))
        start = m.end() if m else len(full)
    return out


def _uncited_claims(segs: list[_Segment]) -> list[str]:
    return [t for _, _, t in _uncited_spans(segs)]


def doc_date(raw: str | None) -> str | None:
    """Normalise the corpus's date fields to YYYY-MM-DD.

    Sources store dates as ISO dates, ISO timestamps with offsets, or (Slack) epoch seconds."""
    if not raw:
        return None
    raw = str(raw).strip()
    if re.fullmatch(r"\d{9,11}(\.\d+)?", raw):
        return datetime.fromtimestamp(float(raw), tz=timezone.utc).strftime("%Y-%m-%d")
    m = re.match(r"\d{4}-\d{2}-\d{2}", raw)
    return m.group(0) if m else None


class Generator:
    def __init__(self, s: Settings):
        self.s = s
        self.client = anthropic.Anthropic(max_retries=3)

    def _title(self, h: Hit) -> str:
        # the API caps titles at 500 chars; some benchmark records have huge "titles"
        meta = [h.source, h.doc_id]
        if self.s.citation_title_date and (d := doc_date(h.created_at)):
            meta.append(f"dated {d}")
        return f"{h.title[:200]} ({', '.join(meta)})"

    def _documents(self, hits: list[Hit]) -> list[dict]:
        docs = [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": h.text},
                "title": self._title(h),
                "citations": {"enabled": True},
            }
            for h in hits
        ]
        if docs:  # cache the document prefix so the repair turn re-reads it cheaply
            docs[-1]["cache_control"] = {"type": "ephemeral"}
        return docs

    def _call(self, messages: list[dict]):
        kwargs = dict(
            model=self.s.generation_model,
            max_tokens=self.s.generation_max_tokens,
            system=system_prompt(self.s),
            messages=messages,
            output_config={"effort": self.s.generation_effort},
        )
        # Server-side refusal fallback: a safety-classifier decline is re-run on another model.
        return self.client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
        )

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(ABSTAIN_TEXT, [], abstained=True)

        t0 = time.perf_counter()
        messages = [{"role": "user", "content": [*self._documents(hits), {"type": "text", "text": question}]}]
        usage: dict[str, int] = {}
        retries, invalid_total = 0, 0

        while True:
            resp = self._call(messages)
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[k] = usage.get(k, 0) + (getattr(resp.usage, k, 0) or 0)
            if resp.stop_reason == "refusal":
                return Answer(ABSTAIN_TEXT, [], abstained=True, usage=usage)

            segs, invalid = _segments(resp.content, hits)
            invalid_total += invalid
            raw = "".join(s.text for s in segs).strip()
            if raw.startswith(ABSTAIN_MARKER) and not any(s.cites for s in segs):
                ans = Answer(ABSTAIN_TEXT, [], abstained=True, retries=retries, usage=usage)
                break

            uncited = _uncited_spans(segs)
            uncited_frac = sum(e - a for a, e, _ in uncited) / max(1, sum(len(x.text) for x in segs))
            if uncited and retries < self.s.citation_retries and uncited_frac >= self.s.repair_min_uncited_fraction:
                retries += 1
                messages.append({"role": "assistant", "content": resp.content})
                messages.append(
                    {
                        "role": "user",
                        "content": "These sentences in your answer have no citation:\n"
                        + "\n".join(f"- {t}" for _, _, t in uncited)
                        + "\n\nRewrite the full answer. Support each of these with a citation from the "
                        "documents, or remove it if the documents don't support it.",
                    }
                )
                continue

            ans = self._assemble(segs, hits, uncited)
            ans.retries, ans.usage = retries, usage
            break

        ans.invalid_citations = invalid_total
        ans.timings_ms = {"generate": (time.perf_counter() - t0) * 1000}
        return ans

    @staticmethod
    def _assemble(segs: list[_Segment], hits: list[Hit], uncited: list[tuple[int, int, str]]) -> Answer:
        """Rebuild the answer sentence by sentence: drop uncited claim sentences and put
        each sentence's [n] markers (one number per cited document) at its end."""
        full = "".join(s.text for s in segs)
        seg_at = [-1] * len(full)  # which segment each char belongs to
        pos = 0
        for i, s in enumerate(segs):
            seg_at[pos : pos + len(s.text)] = [i] * len(s.text)
            pos += len(s.text)
        dropped = {(a, b) for a, b, _ in uncited}

        numbers: dict[str, int] = {}
        citations: list[Citation] = []
        parts: list[str] = []
        start = 0
        for m in list(_SENT.finditer(full)) + [None]:
            end = m.start() if m else len(full)
            sep = m.group(0) if m else ""
            sentence = full[start:end]
            lead = len(sentence) - len(sentence.lstrip())
            if (start + lead, end) in dropped:
                parts.append(sep if "\n" in sep else "")
            else:
                marks: list[str] = []
                for i in dict.fromkeys(x for x in seg_at[start:end] if x >= 0):
                    for idx, cited in segs[i].cites:
                        h = hits[idx]
                        n = numbers.setdefault(h.doc_id, len(numbers) + 1)
                        citations.append(Citation(n, h.doc_id, h.chunk_id, h.source, h.title, cited))
                        if f"[{n}]" not in marks:
                            marks.append(f"[{n}]")
                parts.append(sentence.rstrip() + (" " + "".join(marks) if marks else "") + sep)
            start = m.end() if m else len(full)

        body = re.sub(r"[ \t]+\n", "\n", "".join(parts)).strip()
        dropped_text = [t for _, _, t in uncited]
        if not citations:
            return Answer(ABSTAIN_TEXT, [], abstained=True, dropped_uncited=dropped_text)
        return Answer(body, citations, abstained=False, dropped_uncited=dropped_text)
