"""Incremental re-index.

Walks the documents folder, compares each file against the saved manifest,
and only re-indexes files that are new or modified. Removed files have their
chunks deleted from ChromaDB.

Usage:
    python update_docs.py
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
logger = logging.getLogger("update")


def manifest_path(chroma_dir: Path) -> Path:
    return chroma_dir.parent / ".ingest_manifest.json"


def _source_filename(rel_key: str) -> str:
    # The vector store records `source_file` as just the basename.
    return Path(rel_key).name


def run() -> int:
    cfg = load_config()
    start = time.perf_counter()

    paths = discover_documents(cfg)
    current_fps = fingerprint_all(paths, cfg.documents_folder)

    manifest = Manifest(manifest_path(cfg.chroma_db))
    added, modified, removed = manifest.diff(current_fps)

    if not (added or modified or removed):
        logger.info("Nothing to do — index is up to date (%d files).", len(current_fps))
        return 0

    store = VectorStore(cfg.chroma_db, cfg.embedding_model)
    splitter = make_splitter(cfg.chunk_size, cfg.chunk_overlap)

    # Removed files: delete their chunks from the index and drop the manifest entry.
    if removed:
        logger.info("Removed (%d):", len(removed))
        for key in removed:
            logger.info("  - %s", key)
        store.delete_by_source([_source_filename(k) for k in removed])
        for key in removed:
            manifest.remove(key)

    # Modified files: drop old chunks first, then re-index.
    if modified:
        logger.info("Modified (%d):", len(modified))
        store.delete_by_source([_source_filename(k) for k in modified])

    # Build the list of files to (re)index.
    to_index_keys = sorted(set(added) | set(modified))
    if added:
        logger.info("Added (%d):", len(added))
        for k in added:
            logger.info("  + %s", k)
    if modified:
        for k in modified:
            logger.info("  ~ %s", k)

    next_index = store.count()  # continue chunk_index from where the store left off
    total_new_chunks = 0

    for key in to_index_keys:
        path = (cfg.documents_folder / key).resolve()
        try:
            pages = list(load_document(path))
            if not pages:
                logger.warning("No extractable text in %s — skipping.", key)
                continue
            chunks = chunk_document(path, pages, splitter, start_index=next_index)
            if not chunks:
                continue
            store.add_chunks(chunks)
            next_index += len(chunks)
            total_new_chunks += len(chunks)
            manifest.update(key, current_fps[key])
            logger.info("Indexed %s → %d chunks", key, len(chunks))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to index %s: %s", key, exc)

    manifest.save()
    elapsed = time.perf_counter() - start
    print()
    print("=" * 60)
    print(f" Added:     {len(added)}")
    print(f" Modified:  {len(modified)}")
    print(f" Removed:   {len(removed)}")
    print(f" New chunks added: {total_new_chunks}")
    print(f" Index size now:   {store.count()} chunks")
    print(f" Elapsed:   {elapsed:.1f}s")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(run())
