# Core Intelligence - Minimal Local Setup

## Overview
This repo is a minimal retrieval-based knowledge assistant:
- Ingest PDFs / TXT into FAISS vector store.
- Query Flask endpoint to get top matching passages.

## Files you should have
- `requirements.txt`
- `.env`
- `embedder.py`
- `utils.py`
- `vector_store.py`
- `ingest.py`
- `app.py`

## Typical workflow (test later)
1. Install requirements:
   ```bash
   pip install -r requirements.txt
