"""End-to-end tests on small real files. They run the local embedding model, no API key."""

from pathlib import Path

import pytest

from shelf_rag.config import Settings
from shelf_rag.ingest import collect_files, ingest
from shelf_rag.query import build_messages, describe_source, search
from shelf_rag.store import load_store, new_store, save_store

GUIDE = """# Field Guide

## Brewing coffee

Use water just off the boil and a medium grind. Pour slowly in circles.

```bash
# this comment is not a heading
brew --ratio 1:16
```

## Fixing a flat tyre

Remove the wheel, lever the tyre off the rim and patch the inner tube.
"""

NOTES = "Hubs repeat every frame to all ports. Switches forward frames only to the destination port."


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "guide.md").write_text(GUIDE, encoding="utf-8")
    (tmp_path / "notes.txt").write_text(NOTES, encoding="utf-8")
    (tmp_path / "ignored.bin").write_bytes(b"\x00\x01")
    return tmp_path


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(index_path=tmp_path / "idx" / "index.json")


def test_collect_files_skips_unsupported(corpus: Path) -> None:
    assert [p.name for p in collect_files([corpus])] == ["guide.md", "notes.txt"]


def test_markdown_chunks_keep_heading_and_ignore_code_comments(corpus: Path, settings: Settings) -> None:
    store = new_store()
    report = ingest([corpus], store, settings)
    assert report["files"] == 2
    headers = {d.meta.get("header") for d in store.filter_documents() if d.meta.get("header")}
    assert headers == {"Brewing coffee", "Fixing a flat tyre"}


def test_search_finds_the_right_source(corpus: Path, settings: Settings) -> None:
    store = new_store()
    ingest([corpus], store, settings)
    top = search("What does a network switch do with frames?", store, settings)[0]
    assert describe_source(top) == "notes.txt"
    top = search("how do I repair a punctured bicycle tube", store, settings)[0]
    assert describe_source(top) == 'guide.md, "Fixing a flat tyre"'


def test_index_round_trips_and_reingest_does_not_duplicate(corpus: Path, settings: Settings) -> None:
    store = new_store()
    ingest([corpus], store, settings)
    count = store.count_documents()
    save_store(store, settings)

    reloaded = load_store(settings)
    assert reloaded.count_documents() == count
    ingest([corpus], reloaded, settings)
    assert reloaded.count_documents() == count


def test_prompt_numbers_excerpts_with_their_sources(corpus: Path, settings: Settings) -> None:
    store = new_store()
    ingest([corpus], store, settings)
    docs = search("how do I repair a punctured bicycle tube", store, settings)
    system, user = build_messages("How do I fix a flat?", docs)
    assert "Cite every claim" in system.text
    assert '[1] (guide.md, "Fixing a flat tyre")' in user.text
    assert user.text.rstrip().endswith("Question: How do I fix a flat?")
