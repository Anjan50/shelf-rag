"""Querying: hybrid retrieval (BM25 + dense, fused) and cited answers."""

from __future__ import annotations

from pathlib import Path

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.joiners import DocumentJoiner
from haystack.components.retrievers import InMemoryBM25Retriever, InMemoryEmbeddingRetriever
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.components.embedders.fastembed import FastembedTextEmbedder

from shelf_rag.config import Settings

SYSTEM_PROMPT = (
    "You answer questions using only the numbered excerpts provided. "
    "Cite every claim with the excerpt number in square brackets, like [2]. "
    "If the excerpts do not contain the answer, say so plainly instead of guessing."
)

USER_TEMPLATE = """Excerpts:
{% for doc in documents %}
[{{ loop.index }}] ({{ sources[loop.index0] }})
{{ doc.content }}
{% endfor %}
Question: {{ question }}"""


def build_retrieval_pipeline(store: InMemoryDocumentStore, settings: Settings) -> Pipeline:
    """BM25 and dense retrieval run side by side and are merged by reciprocal rank fusion."""
    pipe = Pipeline()
    pipe.add_component(
        "embed_query", FastembedTextEmbedder(model=settings.embedding_model, progress_bar=False)
    )
    pipe.add_component("dense", InMemoryEmbeddingRetriever(store, top_k=settings.top_k * 3))
    pipe.add_component("bm25", InMemoryBM25Retriever(store, top_k=settings.top_k * 3))
    pipe.add_component(
        "fuse", DocumentJoiner(join_mode="reciprocal_rank_fusion", top_k=settings.top_k)
    )
    pipe.connect("embed_query.embedding", "dense.query_embedding")
    pipe.connect("dense", "fuse")
    pipe.connect("bm25", "fuse")
    return pipe


def search(
    question: str,
    store: InMemoryDocumentStore,
    settings: Settings,
    filters: dict | None = None,
) -> list[Document]:
    pipe = build_retrieval_pipeline(store, settings)
    data: dict = {"embed_query": {"text": question}, "bm25": {"query": question}}
    if filters:
        data["bm25"]["filters"] = filters
        data["dense"] = {"filters": filters}
    return pipe.run(data)["fuse"]["documents"]


def _is_pdf(doc: Document) -> bool:
    return str(doc.meta.get("file_path", "")).lower().endswith(".pdf")


def describe_source(doc: Document) -> str:
    """Human-readable source line for a retrieved chunk."""
    parts = [Path(doc.meta.get("file_path", "unknown")).name]
    # Splitters stamp page_number on every chunk; it only means something for PDFs.
    if _is_pdf(doc) and doc.meta.get("page_number"):
        parts.append(f"p.{doc.meta['page_number']}")
    if doc.meta.get("header"):
        parts.append(f'"{doc.meta["header"]}"')
    return ", ".join(parts)


def build_messages(question: str, documents: list[Document]) -> list[ChatMessage]:
    """Render the grounded prompt: numbered excerpts, each labelled with its source."""
    builder = ChatPromptBuilder(
        template=[ChatMessage.from_system(SYSTEM_PROMPT), ChatMessage.from_user(USER_TEMPLATE)],
        required_variables=["documents", "sources", "question"],
    )
    return builder.run(
        documents=documents,
        sources=[describe_source(doc) for doc in documents],
        question=question,
    )["prompt"]


def answer(question: str, documents: list[Document], settings: Settings) -> str:
    """Ask Claude for an answer grounded in the retrieved chunks."""
    from haystack_integrations.components.generators.anthropic import AnthropicChatGenerator

    generator = AnthropicChatGenerator(
        model=settings.answer_model, generation_kwargs={"max_tokens": 1024}
    )
    return generator.run(messages=build_messages(question, documents))["replies"][0].text
