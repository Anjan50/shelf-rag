"""Indexing: files on disk -> cleaned, split, embedded chunks in a document store."""

from __future__ import annotations

from pathlib import Path

from haystack import Pipeline
from haystack.components.converters import (
    HTMLToDocument,
    PyPDFToDocument,
    TextFileToDocument,
)
from haystack.components.joiners import DocumentJoiner
from haystack.components.preprocessors import (
    DocumentCleaner,
    DocumentSplitter,
    MarkdownHeaderSplitter,
)
from haystack.components.routers import FileTypeRouter
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.fastembed import FastembedDocumentEmbedder

from shelf_rag.config import Settings

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".html", ".htm", ".txt"}

MIME_PDF = "application/pdf"
MIME_MARKDOWN = "text/markdown"
MIME_HTML = "text/html"
MIME_TEXT = "text/plain"


def collect_files(paths: list[Path]) -> list[Path]:
    """Expand files and directories into a sorted list of supported files."""
    found: set[Path] = set()
    for path in paths:
        if path.is_dir():
            found.update(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            )
        elif path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            found.add(path)
    return sorted(found)


def build_indexing_pipeline(store: InMemoryDocumentStore, settings: Settings) -> Pipeline:
    """
    Route each file to its converter, then clean, split, embed and write.

    Markdown keeps its heading structure (each chunk carries its header path);
    everything else is split on sentence boundaries with a small overlap.
    """
    pipe = Pipeline()
    pipe.add_component(
        "router",
        FileTypeRouter(
            mime_types=[MIME_PDF, MIME_MARKDOWN, MIME_HTML, MIME_TEXT],
        ),
    )
    pipe.add_component("pdf", PyPDFToDocument(store_full_path=True))
    # Markdown is read as raw text on purpose: MarkdownToDocument renders it to plain
    # text, which removes the heading markers MarkdownHeaderSplitter needs.
    pipe.add_component("markdown", TextFileToDocument(store_full_path=True))
    pipe.add_component("html", HTMLToDocument(store_full_path=True))
    pipe.add_component("text", TextFileToDocument(store_full_path=True))

    pipe.add_component("join_prose", DocumentJoiner())
    # Some PDFs (Chrome/Skia Type3 fonts) map glyphs to U+0000; NULs are useless for
    # retrieval and break terminals and SQL stores, so they are dropped here.
    pipe.add_component(
        "clean_prose",
        DocumentCleaner(remove_repeated_substrings=True, remove_regex="\x00"),
    )
    pipe.add_component(
        "split_prose",
        DocumentSplitter(
            split_by="word",
            split_length=settings.chunk_words,
            split_overlap=settings.chunk_overlap,
            respect_sentence_boundary=True,
        ),
    )
    pipe.add_component(
        "split_markdown",
        MarkdownHeaderSplitter(
            secondary_split="word",
            split_length=settings.chunk_words,
            split_overlap=settings.chunk_overlap,
        ),
    )
    pipe.add_component("join_chunks", DocumentJoiner())
    pipe.add_component(
        "embed",
        FastembedDocumentEmbedder(
            model=settings.embedding_model,
            meta_fields_to_embed=["header", "title"],
            progress_bar=False,
        ),
    )
    pipe.add_component("write", DocumentWriter(store, policy=DuplicatePolicy.OVERWRITE))

    pipe.connect(f"router.{MIME_PDF}", "pdf.sources")
    pipe.connect(f"router.{MIME_MARKDOWN}", "markdown.sources")
    pipe.connect(f"router.{MIME_HTML}", "html.sources")
    pipe.connect(f"router.{MIME_TEXT}", "text.sources")

    pipe.connect("pdf", "join_prose")
    pipe.connect("html", "join_prose")
    pipe.connect("text", "join_prose")
    pipe.connect("join_prose", "clean_prose")
    pipe.connect("clean_prose", "split_prose")

    pipe.connect("markdown", "split_markdown")

    pipe.connect("split_prose", "join_chunks")
    pipe.connect("split_markdown", "join_chunks")
    pipe.connect("join_chunks", "embed")
    pipe.connect("embed", "write")
    return pipe


def ingest(paths: list[Path], store: InMemoryDocumentStore, settings: Settings) -> dict:
    """Index the given files or folders; returns counts for reporting."""
    files = collect_files(paths)
    if not files:
        return {"files": 0, "chunks_written": 0, "unclassified": []}
    pipe = build_indexing_pipeline(store, settings)
    result = pipe.run({"router": {"sources": files}}, include_outputs_from={"router"})
    return {
        "files": len(files),
        "chunks_written": result["write"]["documents_written"],
        "unclassified": [str(p) for p in result.get("router", {}).get("unclassified", [])],
    }
