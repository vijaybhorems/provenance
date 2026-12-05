"""Factuality judge (DECISIONS §9).

The benchmark ships atomic `answer_facts` per question. Instead of asking a judge for a
holistic 1-10 score (noisy, hard to act on), we ask it to classify each gold fact as
supported, missing or contradicted by the system's answer, plus whether the answer
asserts anything that contradicts the gold answer. That yields:

  fact_recall    = supported / n_facts                 (completeness)
  contradiction  = any fact contradicted or a contradicting claim  (hallucination signal)
  correct        = fact_recall == 1 and not contradiction

Info-not-found questions are scored deterministically: correct iff the system abstained.
"""

from __future__ import annotations

from typing import Literal

import anthropic
from pydantic import BaseModel

from ..corpus import Question


class FactVerdict(BaseModel):
    fact_index: int
    verdict: Literal["supported", "missing", "contradicted"]


class Judgement(BaseModel):
    facts: list[FactVerdict]
    answer_contradicts_gold: bool
    reason: str


JUDGE_SYSTEM = """You grade answers from a company question-answering system against a reference.
For each numbered gold fact, decide whether the system answer:
- "supported": states it (paraphrase is fine; equivalent numbers and units count),
- "missing": does not state it,
- "contradicted": states something incompatible with it.
Then set answer_contradicts_gold to true if the system answer asserts anything that conflicts with the gold answer, even if it isn't one of the listed facts.
Ignore citation markers like [1]. Do not reward extra detail and do not penalise it unless it conflicts. Keep reason to one sentence."""


class FactualityJudge:
    def __init__(self, model: str):
        self.model = model
        self.client = anthropic.Anthropic(max_retries=4)

    def judge(self, q: Question, answer_text: str, abstained: bool) -> dict:
        if q.question_type == "info_not_found":
            return {"fact_recall": 1.0 if abstained else 0.0, "contradiction": not abstained,
                    "correct": abstained, "reason": "abstention check"}
        facts = q.answer_facts or [q.gold_answer]
        if abstained:
            return {"fact_recall": 0.0, "contradiction": False, "correct": False, "reason": "system abstained"}

        prompt = (
            f"Question:\n{q.question}\n\nGold answer:\n{q.gold_answer}\n\nGold facts:\n"
            + "\n".join(f"{i}. {f}" for i, f in enumerate(facts))
            + f"\n\nSystem answer:\n{answer_text}"
        )
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=4000,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "medium"},
            output_format=Judgement,
        )
        j: Judgement = resp.parsed_output
        verdicts = {v.fact_index: v.verdict for v in j.facts}
        supported = sum(verdicts.get(i) == "supported" for i in range(len(facts)))
        contradicted = any(verdicts.get(i) == "contradicted" for i in range(len(facts)))
        recall = supported / len(facts)
        contradiction = contradicted or j.answer_contradicts_gold
        return {
            "fact_recall": recall,
            "contradiction": contradiction,
            "correct": recall == 1.0 and not contradiction,
            "verdicts": [verdicts.get(i, "missing") for i in range(len(facts))],
            "reason": j.reason,
        }
