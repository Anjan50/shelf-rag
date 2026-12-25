"""Loading and saving the on-disk index."""

from __future__ import annotations

from haystack.document_stores.in_memory import InMemoryDocumentStore

from shelf_rag.config import Settings


def new_store() -> InMemoryDocumentStore:
    # bge embeddings are normalised, so cosine and dot product agree; cosine keeps
    # scores in a readable 0..1 range.
    return InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)


def load_store(settings: Settings) -> InMemoryDocumentStore:
    if settings.index_path.exists():
        return InMemoryDocumentStore.load_from_disk(str(settings.index_path))
    return new_store()


def save_store(store: InMemoryDocumentStore, settings: Settings) -> None:
    settings.index_path.parent.mkdir(parents=True, exist_ok=True)
    store.save_to_disk(str(settings.index_path))
