"""Command line: shelf ingest | search | ask | stats."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from shelf_rag.config import Settings
from shelf_rag.ingest import ingest
from shelf_rag.query import answer, describe_source, search
from shelf_rag.store import load_store, save_store


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    store = load_store(settings)
    report = ingest([Path(p) for p in args.paths], store, settings)
    if report["files"] == 0:
        print("No supported files found (pdf, md, html, txt).", file=sys.stderr)
        return 1
    save_store(store, settings)
    print(f"Indexed {report['files']} file(s) -> {report['chunks_written']} chunk(s).")
    print(f"Index now holds {store.count_documents()} chunk(s) at {settings.index_path}.")
    for path in report["unclassified"]:
        print(f"  skipped (unknown type): {path}", file=sys.stderr)
    return 0


def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    store = load_store(settings)
    if store.count_documents() == 0:
        print("The index is empty. Run `shelf ingest <path>` first.", file=sys.stderr)
        return 1
    docs = search(args.question, store, settings)
    for i, doc in enumerate(docs, 1):
        snippet = " ".join((doc.content or "").split())[:220]
        print(f"[{i}] {describe_source(doc)}  (score {doc.score:.4f})\n    {snippet}\n")
    return 0


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    store = load_store(settings)
    if store.count_documents() == 0:
        print("The index is empty. Run `shelf ingest <path>` first.", file=sys.stderr)
        return 1
    docs = search(args.question, store, settings)
    print(answer(args.question, docs, settings))
    print("\nSources:")
    for i, doc in enumerate(docs, 1):
        print(f"  [{i}] {describe_source(doc)}")
    return 0


def _cmd_stats(args: argparse.Namespace, settings: Settings) -> int:
    store = load_store(settings)
    docs = store.filter_documents()
    per_file = Counter(Path(d.meta.get("file_path", "unknown")).name for d in docs)
    print(f"{len(docs)} chunk(s) from {len(per_file)} file(s)")
    for name, count in per_file.most_common():
        print(f"  {count:5d}  {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shelf", description="Ask questions of your own documents.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="index files or folders")
    p_ingest.add_argument("paths", nargs="+")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_search = sub.add_parser("search", help="show the best-matching chunks")
    p_search.add_argument("question")
    p_search.set_defaults(func=_cmd_search)

    p_ask = sub.add_parser("ask", help="answer with citations (needs ANTHROPIC_API_KEY)")
    p_ask.add_argument("question")
    p_ask.set_defaults(func=_cmd_ask)

    p_stats = sub.add_parser("stats", help="what is in the index")
    p_stats.set_defaults(func=_cmd_stats)

    args = parser.parse_args(argv)
    # Windows consoles default to a legacy code page; document text is arbitrary Unicode.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    return args.func(args, Settings())


if __name__ == "__main__":
    raise SystemExit(main())
