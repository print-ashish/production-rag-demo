#!/usr/bin/env python3
"""Build search index from corpus documents."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ingestion.indexer import ingest_corpus


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Ingest corpus and build index")
    parser.add_argument("--force", action="store_true", help="Force rebuild index")
    args = parser.parse_args()

    print("Building RAG index...")
    try:
        index = ingest_corpus(force=args.force)
    except Exception as exc:
        print(f"\nERROR: ingest failed — {exc}")
        raise SystemExit(1) from exc

    child_count = sum(1 for c in index.chunks if c.chunk_type == "child")
    parent_count = sum(1 for c in index.chunks if c.chunk_type == "parent")
    print(f"\nIndexed {len(index.chunks)} chunks ({child_count} child, {parent_count} parent)")
    print(f"Files saved to: {index.index_dir}")


if __name__ == "__main__":
    main()
