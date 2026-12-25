# shelf-rag

Ask questions of your own documents (PDF, Markdown, HTML, text) and get answers
that cite the file, page and section they came from. Built on
[Haystack](https://github.com/deepset-ai/haystack).

Indexing and search run fully on your machine. Only `shelf ask` calls an LLM.

## How it works

```
files ─ FileTypeRouter ─┬─ PDF / HTML / text ─ clean ─ sentence-aware split ─┐
                        └─ Markdown ─ split by heading (keeps header path) ──┤
                                                                             ├─ embed (bge-small, ONNX) ─ index
question ─┬─ BM25 ────────────┐
          └─ dense retrieval ─┴─ reciprocal rank fusion ─ top chunks ─ Claude (cited answer)
```

- **Hybrid retrieval**: keyword (BM25) and embedding search run side by side and are
  merged with reciprocal rank fusion, so exact terms and paraphrases both match.
- **Structure-aware chunks**: Markdown is split on headings and each chunk carries its
  header; PDF chunks carry their page number.
- **Re-ingesting is safe**: chunk IDs are content-based, so indexing the same files
  again overwrites instead of duplicating.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Windows
```

## Use

```bash
shelf ingest path/to/folder      # index files or folders
shelf stats                      # what is in the index
shelf search "hub vs switch"     # best-matching chunks, no LLM
shelf ask "hub vs switch"        # cited answer; needs ANTHROPIC_API_KEY
```

The index is one JSON file at `.shelf/index.json` (override with `SHELF_INDEX`).
The answer model defaults to `claude-sonnet-5-6` (override with `SHELF_ANSWER_MODEL`).

## Tests

```bash
.venv/Scripts/python -m pytest
```

## Notes from real use

- Markdown must reach `MarkdownHeaderSplitter` as raw text. `MarkdownToDocument`
  renders Markdown to plain text, which removes the heading markers.
- Some PDFs printed from Chrome map glyphs such as `(` to U+0000. Those NUL
  characters are removed at ingest.

## Licence

MIT. See [LICENSE](LICENSE).
