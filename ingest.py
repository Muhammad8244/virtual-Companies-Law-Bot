"""Full-corpus ingestion. Wipes the existing index and rebuilds from scratch.

For incremental updates after the first run, use `update_docs.py` instead.

Usage:
    python ingest.py
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from law_assistant.chunker import chunk_document, make_splitter
from law_assistant.config import load_config
from law_assistant.loaders import load_document
from law_assistant.manifest import Manifest
from law_assistant.scanner import discover_documents, fingerprint_all
from law_assistant.vector_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")


def manifest_path(chroma_dir: Path) -> Path:
    return chroma_dir.parent / ".ingest_manifest.json"


def run() -> int:
    cfg = load_config()
    start = time.perf_counter()
    logger.info("RAM mode: %s | chunk_size=%d tokens, overlap=%d, top_k=%d",
                cfg.ram_mode, cfg.chunk_size, cfg.chunk_overlap, cfg.top_k)
    logger.info("Documents folder: %s", cfg.documents_folder)
    logger.info("Chroma DB: %s", cfg.chroma_db)

    paths = discover_documents(cfg)
    if not paths:
        logger.warning("No supported documents found. Nothing to index.")
        return 0

    logger.info("Discovered %d document(s).", len(paths))

    store = VectorStore(cfg.chroma_db, cfg.embedding_model)
    logger.info("Resetting existing index for a clean rebuild.")
    store.reset()

    splitter = make_splitter(cfg.chunk_size, cfg.chunk_overlap)

    total_chunks = 0
    indexed_docs = 0
    failed: list[str] = []

    for path in paths:
        rel = path.relative_to(cfg.documents_folder)
        logger.info("Indexing %s", rel)
        try:
            pages = list(load_document(path))
            if not pages:
                logger.warning("No extractable text in %s — skipping.", rel)
                continue
            chunks = chunk_document(path, pages, splitter, start_index=total_chunks)
            if not chunks:
                logger.warning("No chunks produced from %s — skipping.", rel)
                continue
            store.add_chunks(chunks)
            total_chunks += len(chunks)
            indexed_docs += 1
            logger.info("  → %d chunks", len(chunks))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to index %s: %s", rel, exc)
            failed.append(str(rel))

    # Persist a fresh manifest matching the rebuilt index.
    manifest = Manifest(manifest_path(cfg.chroma_db))
    fps = fingerprint_all(paths, cfg.documents_folder)
    for key, fp in fps.items():
        manifest.update(key, fp)
    manifest.save()

    elapsed = time.perf_counter() - start
    print()
    print("=" * 60)
    print(f" Documents indexed: {indexed_docs}/{len(paths)}")
    print(f" Total chunks:      {total_chunks}")
    print(f" Elapsed:           {elapsed:.1f}s")
    if failed:
        print(f" Failed:            {len(failed)}")
        for name in failed:
            print(f"   - {name}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(run())
