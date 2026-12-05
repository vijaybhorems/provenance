"""Optional OpenTelemetry tracing to Arize (AX cloud) or Arize Phoenix (local / self-hosted).

* ARIZE_SPACE_ID + ARIZE_API_KEY set -> Arize AX
* PHOENIX_COLLECTOR_ENDPOINT set     -> Phoenix
* neither                            -> no-op spans, zero overhead

OpenInference auto-instrumentation captures the Anthropic and OpenAI calls (prompts,
token counts, latency). The manual spans below add the retrieval stages, so a slow P99
request shows whether search, rerank or generation was the slow part.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

_tracer = None


def setup_tracing(project: str = "provenance") -> str:
    global _tracer
    try:
        from opentelemetry import trace
    except ImportError:
        return "disabled (install the 'tracing' extra)"

    provider = None
    if os.getenv("ARIZE_SPACE_ID") and os.getenv("ARIZE_API_KEY"):
        from arize.otel import register

        provider = register(
            space_id=os.environ["ARIZE_SPACE_ID"], api_key=os.environ["ARIZE_API_KEY"], project_name=project
        )
        target = "arize"
    elif os.getenv("PHOENIX_COLLECTOR_ENDPOINT"):
        from phoenix.otel import register

        provider = register(project_name=project)
        target = "phoenix"
    else:
        return "disabled (no ARIZE_* or PHOENIX_COLLECTOR_ENDPOINT)"

    from openinference.instrumentation.anthropic import AnthropicInstrumentor
    from openinference.instrumentation.openai import OpenAIInstrumentor

    AnthropicInstrumentor().instrument(tracer_provider=provider)
    OpenAIInstrumentor().instrument(tracer_provider=provider)
    _tracer = trace.get_tracer("provenance", tracer_provider=provider)
    return target


@contextmanager
def span(name: str, **attrs):
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name) as sp:
        for k, v in attrs.items():
            sp.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else str(v))
        yield sp
