"""Load EnterpriseRAG-Bench records and normalise them into one text form (DECISIONS §2).

Every record declares its own `title_field_name` and `content_field_names`, so the
normaliser is generic instead of one parser per source:

* header: title plus short metadata fields (customer, status, dates, labels, ...).
  These carry the entity names keyword search depends on.
* body:   the declared content fields, then any remaining long fields (rollout plans,
  root causes, ...), so nothing is thrown away.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# Bookkeeping fields added by the benchmark generator; they are not document content.
# `original_location` marks documents the benchmark deliberately misfiled (noise).
_INTERNAL = {"title_field_name", "content_field_names", "dataset_doc_uuid", "original_location"}
_HEADER_FIELD_MAX_CHARS = 200
_DATE_KEYS = ("created_at", "first_email_at", "recorded_at", "first_message_ts", "last_modified")


@dataclass
class Section:
    name: str
    text: str


@dataclass
class Document:
    doc_id: str
    source: str
    path: str
    title: str
    header: str
    sections: list[Section] = field(default_factory=list)
    created_at: str | None = None

    @property
    def body(self) -> str:
        return "\n\n".join(f"## {s.name}\n{s.text}" for s in self.sections)

    @property
    def text(self) -> str:
        return f"{self.header}\n---\n{self.body}"


def _scalar(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def render_value(v: Any) -> str:
    """Render a JSON value as readable text. Lists of dicts become one block per item."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (int, float, bool)):
        return str(v)
    if isinstance(v, dict):
        return "\n".join(f"{k}: {render_value(x)}" for k, x in v.items() if x not in (None, "", []))
    if isinstance(v, list):
        if all(not isinstance(x, (dict, list)) for x in v):
            return "\n".join(f"- {_scalar(x)}" for x in v)
        return "\n\n".join(render_value(x) for x in v)
    return str(v)


def _inline(v: Any) -> str:
    if isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v):
        return ", ".join(_scalar(x) for x in v)
    return render_value(v).replace("\n", " ")


def normalise(record: dict[str, Any], doc_id: str, path: str) -> Document:
    source = path.split("/", 1)[0]
    title_key = record.get("title_field_name") or "title"
    content_keys = [k for k in record.get("content_field_names") or [] if k in record]
    if not content_keys:  # fall back to the longest string field
        strings = {k: v for k, v in record.items() if isinstance(v, str) and k not in _INTERNAL}
        content_keys = [max(strings, key=lambda k: len(strings[k]))] if strings else []

    title = _inline(record.get(title_key, "")) or Path(path).stem
    header_parts: list[str] = []
    extra_sections: list[Section] = []
    for k, v in record.items():
        if k in _INTERNAL or k in content_keys or k == title_key or v in (None, "", []):
            continue
        rendered = _inline(v)
        if len(rendered) <= _HEADER_FIELD_MAX_CHARS:
            header_parts.append(f"{k}: {rendered}")
        else:
            extra_sections.append(Section(k, render_value(v)))

    header = f"[{source}] {title}"
    if header_parts:
        header += "\n" + " | ".join(header_parts)

    sections = [Section(k, render_value(record[k])) for k in content_keys]
    sections = [s for s in sections + extra_sections if s.text]
    created = next((str(record[k]) for k in _DATE_KEYS if record.get(k)), None)
    return Document(doc_id, source, path, title, header, sections, created)


class Corpus:
    """Lazy access to the benchmark corpus via its uuid index."""

    def __init__(self, dataset_dir: Path):
        self.root = dataset_dir / "generated_data"
        self.index: dict[str, str] = json.loads((self.root / "uuid_index.json").read_text())

    def __len__(self) -> int:
        return len(self.index)

    def get(self, doc_id: str) -> Document:
        rel = self.index[doc_id]
        record = json.loads((self.root / "sources" / rel).read_text())
        return normalise(record, doc_id, rel)

    def iter(self, doc_ids: list[str] | None = None) -> Iterator[Document]:
        for doc_id in doc_ids if doc_ids is not None else self.index:
            try:
                yield self.get(doc_id)
            except (FileNotFoundError, json.JSONDecodeError):
                continue


@dataclass
class Question:
    question_id: str
    question_type: str
    question: str
    expected_doc_ids: list[str]
    gold_answer: str
    answer_facts: list[str]
    source_types: list[str]


def load_questions(dataset_dir: Path) -> list[Question]:
    out = []
    for line in (dataset_dir / "questions.jsonl").read_text().splitlines():
        if line.strip():
            q = json.loads(line)
            out.append(Question(**{k: q.get(k) for k in Question.__dataclass_fields__}))
    return out
