from types import SimpleNamespace as NS

import pytest

from provenance.chunking import chunk_document, ntokens
from provenance.corpus import normalise
from provenance.evals.metrics import context_precision, mrr, percentile, recall_at_k
from provenance.generate import ABSTAIN_TEXT, Generator, _segments, _uncited_claims, _uncited_spans
from provenance.retrieval import Hit, Retriever

RECORD = {
    "key": "SUP-1",
    "summary": "SSE stalls for Arcadia Health",
    "customer_company": "Arcadia Health",
    "labels": ["streaming", "sse"],
    "description": "\n".join(f"Message {i}: the stream stalled after {i} seconds on node {i}." for i in range(400)),
    "comments": [{"author": "ava", "body": "Fixed by disabling gzip."}],
    "rollout_plan": "x" * 500,  # long non-content field -> body section, not header
    "title_field_name": "summary",
    "content_field_names": ["description", "comments"],
    "dataset_doc_uuid": "dsid_1",
    "original_location": "jira/elsewhere.json",
}


def test_normalise_puts_entities_in_header_and_keeps_long_fields():
    d = normalise(RECORD, "dsid_1", "jira/customer-support/SUP-1.json")
    assert d.source == "jira" and d.title == "SSE stalls for Arcadia Health"
    assert "customer_company: Arcadia Health" in d.header and "labels: streaming, sse" in d.header
    assert "original_location" not in d.header + d.body  # benchmark bookkeeping is dropped
    assert [s.name for s in d.sections] == ["description", "comments", "rollout_plan"]


def test_chunks_respect_budget_and_carry_header():
    d = normalise(RECORD, "dsid_1", "jira/customer-support/SUP-1.json")
    chunks = chunk_document(d, chunk_tokens=256, overlap_tokens=32)
    assert len(chunks) > 5
    assert all(ntokens(c.embed_text) <= 256 + 8 for c in chunks)
    assert all(c.embed_text.startswith("[jira] SSE stalls for Arcadia Health") for c in chunks)
    # overlap is whole lines, never half a message
    assert all(not c.body.startswith(("tream", "alled")) for c in chunks)
    # every message line survives chunking
    joined = "\n".join(c.body for c in chunks)
    assert all(f"Message {i}:" in joined for i in range(400))


@pytest.mark.parametrize("header", [True, False])
def test_long_title_is_capped_in_both_header_modes(header):
    rec = {**RECORD, "summary": "word " * 3000}  # Slack-style: the title is the whole message
    chunks = chunk_document(normalise(rec, "d", "slack/x.json"), 512, 64, header=header, max_header_tokens=120)
    assert all(ntokens(c.embed_text) <= 512 + 8 for c in chunks)


def test_split_header_indexes_title_only_but_displays_full_header():
    d = normalise(RECORD, "dsid_1", "jira/customer-support/SUP-1.json")
    on = chunk_document(d, 256, 32, header=True)
    off = chunk_document(d, 256, 32, header=False)
    assert all(c.display_text == c.embed_text for c in on)
    assert all("customer_company" not in c.embed_text for c in off)  # index: title only
    assert all("customer_company: Arcadia Health" in c.display_text for c in off)  # LLM: full header
    assert all(c.display_text.endswith(c.body) for c in off)


def test_small_doc_stays_one_chunk():
    small = {**RECORD, "description": "short", "rollout_plan": "", "comments": []}
    assert len(chunk_document(normalise(small, "d", "jira/x.json"), 512)) == 1


def test_metrics():
    gold = ["a", "b"]
    assert recall_at_k(gold, ["x", "a"]) == 0.5
    assert context_precision(gold, ["a", "b", "x"]) == 1.0
    assert context_precision(gold, ["x", "a"]) == 0.5
    assert mrr(gold, ["x", "y", "b"]) == pytest.approx(1 / 3)
    assert percentile(list(range(1, 101)), 95) == 95


def test_diversity_cap():
    hits = [Hit(f"a:{i}", "a", "jira", "t", "x", 1.0) for i in range(5)] + [Hit("b:0", "b", "jira", "t", "x", 0.5)]
    out = Retriever._diversify(hits, k=4, cap=2)
    assert [h.chunk_id for h in out] == ["a:0", "a:1", "b:0"]


def _hit(text, doc="d1"):
    return Hit(f"{doc}:0", doc, "jira", "Title", text, 1.0)


def _cite(idx, text, src):
    start = src.find(text)
    return NS(document_index=idx, cited_text=text, start_char_index=start, end_char_index=start + len(text))


def test_citation_validation_drops_fabricated_quotes():
    src = "The default max_file_size is 10 MiB."
    content = [
        NS(type="thinking"),
        NS(type="text", text="The limit is 10 MiB.", citations=[_cite(0, "max_file_size is 10 MiB", src)]),
        NS(type="text", text=" Also 99 GiB.", citations=[NS(document_index=0, cited_text="99 GiB",
                                                           start_char_index=0, end_char_index=6)]),
    ]
    segs, invalid = _segments(content, [_hit(src)])
    assert invalid == 1 and len(segs[0].cites) == 1 and segs[1].cites == []


def test_uncited_claims_detection_ignores_lead_ins():
    segs = [NS(text="Based on the documents, the limits are:\n", cites=[]),
            NS(text="The per-file limit is ten mebibytes for every upload. ", cites=[]),
            NS(text="10 MiB", cites=[(0, "10 MiB")])]
    assert _uncited_claims(segs) == ["The per-file limit is ten mebibytes for every upload."]


def test_framing_that_runs_into_a_citation_counts_as_cited():
    # real trace qst_0067: uncited framing + cited span inside one sentence
    segs = [NS(text="The usability run with six reviewers found that ", cites=[]),
            NS(text="compression mode improved glanceability on wide datasets", cites=[(0, "compression mode improved")]),
            NS(text=".", cites=[])]
    assert _uncited_claims(segs) == []


def test_restatement_of_cited_evidence_is_not_flagged_but_new_claims_are():
    # real trace qst_0099: paraphrase, then the quote that supports it
    segs = [NS(text="Maya applied an MTU clamp on the gen-infer VIPs at 03:40 UTC. ", cites=[]),
            NS(text="applied LB MTU clamp on gen-infer VIPs at 03:40 UTC", cites=[(0, "applied LB MTU clamp on gen-infer VIPs at 03:40 UTC")]),
            NS(text=". The rollback was approved by the security council last quarter.", cites=[])]
    assert _uncited_claims(segs) == ["The rollback was approved by the security council last quarter."]


def test_assemble_numbers_citations_by_document_and_strips_uncited():
    hits = [_hit("alpha beta", "d1"), _hit("gamma delta", "d2")]
    segs = [NS(text="Alpha is ", cites=[]), NS(text="beta", cites=[(0, "alpha beta")]), NS(text=".", cites=[]),
            NS(text=" Unsupported claim with many extra words here.", cites=[]),
            NS(text=" Gamma is delta.", cites=[(1, "gamma delta"), (0, "alpha beta")])]
    ans = Generator._assemble(segs, hits, _uncited_spans(segs))
    assert ans.text == "Alpha is beta. [1] Gamma is delta. [2][1]"
    assert ans.cited_doc_ids == ["d1", "d2"]
    assert ans.dropped_uncited == ["Unsupported claim with many extra words here."]


def test_assemble_with_no_citations_abstains():
    segs = [NS(text="Some uncited claim with lots of words in it.", cites=[])]
    ans = Generator._assemble(segs, [_hit("x")], _uncited_spans(segs))
    assert ans.abstained and ans.text == ABSTAIN_TEXT


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2026-01-27", "2026-01-27"),
        ("2027-06-10T21:05:00Z", "2027-06-10"),
        ("2026-09-08T15:00:00-07:00", "2026-09-08"),
        ("1712345678", "2024-04-05"),  # Slack epoch seconds
        ("1712345678.123456", "2024-04-05"),
        (None, None),
        ("not a date", None),
    ],
)
def test_doc_date_normalises_every_source_format(raw, expected):
    from provenance.generate import doc_date

    assert doc_date(raw) == expected


def test_recency_rule_swaps_only_the_conflict_line():
    from provenance.config import Settings
    from provenance.generate import SYSTEM, system_prompt

    base, new = system_prompt(Settings(recency_cite_both=False)), system_prompt(Settings(recency_cite_both=True))
    assert base == SYSTEM
    assert "cite both documents" in new and "cite both documents" not in base
    assert len(new.splitlines()) == len(base.splitlines())


def test_prefer_newest_rule_swaps_only_the_direct_answer_line():
    from provenance.config import Settings
    from provenance.generate import SYSTEM, system_prompt

    new = system_prompt(Settings(recency_prefer_newest=True))
    diff = [(a, b) for a, b in zip(SYSTEM.splitlines(), new.splitlines()) if a != b]
    assert len(diff) == 1 and "most recent document" in diff[0][1]


def test_title_hop_adds_only_new_chunks_from_other_documents():
    from types import SimpleNamespace

    from provenance.config import Settings
    from provenance.retrieval import Hit, Retriever

    def point(chunk, doc):
        return SimpleNamespace(score=1.0, payload={"chunk_id": chunk, "doc_id": doc, "source": "jira", "title": doc, "text": "t"})

    class FakeClient:
        def query_batch_points(self, collection, requests):
            self.n = len(requests)
            # one result list per title query: a duplicate, a top doc's chunk, and two new chunks
            return [SimpleNamespace(points=[point("c1", "dA"), point("c9", "dB"), point("c7", "dX")])] + [
                SimpleNamespace(points=[point("c7", "dX"), point("c8", "dY")])
            ] * (len(requests) - 1)

    r = Retriever.__new__(Retriever)
    r.s, r.client = Settings(title_hop_docs=2), FakeClient()
    r._sparse_query = lambda q: None
    cands = [Hit("c1", "dA", "jira", "dA", "t", 1.0), Hit("c2", "dA", "jira", "dA", "t", 0.9), Hit("c3", "dB", "jira", "dB", "t", 0.8)]
    new = r._title_hop(cands, 20, None)
    assert r.client.n == 2  # one query per distinct top document
    assert [h.chunk_id for h in new] == ["c7", "c8"]  # no duplicates, nothing from the top documents
