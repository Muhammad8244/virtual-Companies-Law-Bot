# Virtual Law Assistant — Company Law

A local AI assistant that answers company-law questions grounded in PDFs, Word
docs, slide decks, and text files you store on disk. Retrieval runs fully
locally via ChromaDB and the `all-MiniLM-L6-v2` embedding model; only the final
prompt is sent to the Anthropic Claude API for answer generation, which keeps
RAM usage low enough to run comfortably on an 8 GB Windows laptop.

## Prerequisites

- Windows 10 / 11
- Python **3.10 or newer** (`python --version` to check)
- An Anthropic API key from https://console.anthropic.com
- ~1 GB of free disk space for the embedding model + Chroma index

## 1. Install dependencies

From the project folder (`C:\Users\bilal\Desktop\Virtual AI law Assisstance`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

The first install downloads the MiniLM embedding model (~90 MB) on demand the
first time you run `ingest.py` or `app.py`.

## 2. Configure your API key

Copy `.env.example` to `.env` and paste your real key:

```powershell
copy .env.example .env
notepad .env
```

`.env` is in `.gitignore`; do not commit it.

## 3. Build the index (first run)

```powershell
python ingest.py
```

You should see a per-document progress log followed by a summary like:

```
============================================================
 Documents indexed: 7/7
 Total chunks:      612
 Elapsed:           18.4s
============================================================
```

## 4. Launch the app

```powershell
streamlit run app.py
```

A browser tab opens at `http://localhost:8501`. Ask a question in the main
input, e.g. *"Can a private company have more than 50 members?"* The answer is
returned in a 5-part legal opinion format (Legal Position → Applicable
Provisions → Analysis → Conclusion → Sources) with an expandable **View
Sources** panel showing the exact chunks the model used.

## Adding or updating documents

1. Drop the new `.pdf`, `.docx`, `.txt`, or `.pptx` into
   `C:\Users\bilal\Desktop\Virtual AI law Assisstance` (subfolders are fine).
2. Either:
   - Click **🔁 Re-index Documents** in the sidebar of the running app, **or**
   - Run `python update_docs.py` from a terminal to incrementally index only
     the changed / new / removed files.

`ingest.py` rebuilds the index from scratch. `update_docs.py` diffs against
`.ingest_manifest.json` and only touches what changed — much faster on large
corpora.

## Upgrading to 16 GB RAM mode

Open `config.yaml` and change one line:

```yaml
ram_mode: "16gb"
```

That switches chunks to 1024 tokens with 100-token overlap and bumps `top_k` to
8. Then rebuild the index once:

```powershell
python ingest.py
```

(Chunk size affects the stored vectors, so an index built in 8GB mode should be
rebuilt after switching modes.)

## File layout

```
.
├── app.py                  # Streamlit UI
├── ingest.py               # Full rebuild of the index
├── update_docs.py          # Incremental update (adds/modifies/removes)
├── rag_engine.py           # RAG retrieval + Claude API call
├── config.yaml             # ram_mode, paths, chunking, top_k, model names
├── requirements.txt
├── .env.example
├── .gitignore
├── law_assistant/          # Internal modules
│   ├── config.py
│   ├── loaders.py          # PDF / DOCX / TXT / PPTX text extraction
│   ├── chunker.py          # Token-aware chunking with heading metadata
│   ├── scanner.py          # Find indexable files + fingerprint them
│   ├── manifest.py         # Tracks file mtimes for incremental updates
│   └── vector_store.py     # ChromaDB + embedding model wrapper
└── chroma_db/              # Auto-created. Local, gitignored.
```

## Troubleshooting

- **`ANTHROPIC_API_KEY is not set`** — create `.env` from `.env.example`.
- **`No supported documents found`** — confirm the `documents_folder` path in
  `config.yaml` and that the folder actually contains `.pdf` / `.docx` /
  `.txt` / `.pptx` files.
- **PowerShell blocks venv activation** — run
  `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once.
- **Memory pressure during ingest** — close other apps; the embedding model
  loads ~300 MB resident. The ingest pipeline batches encoding (64 chunks at a
  time) so peak usage stays modest.

## Disclaimer

This assistant is for informational and research use only. It is not a
substitute for legal advice from a qualified lawyer. Always verify any cited
provision against the official text of the statute or regulation before acting
on it.
