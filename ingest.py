# ingest.py
import os
import argparse
import fitz  # PyMuPDF
from tqdm import tqdm
from embedder import Embedder
from vector_store import VectorStore
from utils import clean_text, chunk_text


def extract_text_from_pdf(path):
    """
    Extract text from PDF using PyMuPDF (fitz).
    More stable for academic PDFs than pdfplumber.
    """
    texts = []
    try:
        doc = fitz.open(path)
        for page in doc:
            txt = page.get_text("text")
            if txt:
                texts.append(txt)
        doc.close()
    except Exception as e:
        print(f"PDF extraction failed for {path}: {e}")
    return "\n".join(texts)


def ingest_folder(data_dir, model_name=None, max_words=250):
    """
    Walk `data_dir`, extract text from .pdf and .txt files,
    chunk, embed, and store in FAISS with metadata.
    """
    print(f"\n🔍 Starting ingestion from: {data_dir}\n")

    embedder = Embedder(model_name)

    # Infer embedding dimension
    example_emb = embedder.embed(["hello world"])
    dim = example_emb.shape[1]

    store = VectorStore(dim=dim)
    store.load()  # Load existing index if present

    # Collect files
    files = []
    for root, _, filenames in os.walk(data_dir):
        for fn in filenames:
            if fn.lower().endswith((".pdf", ".txt")):
                files.append(os.path.join(root, fn))

    if not files:
        print("⚠ No PDF or TXT files found in directory.")
        return

    for path in tqdm(files, desc="Ingest files"):
        try:
            # Extract text ----------------------------------------------------
            if path.lower().endswith(".pdf"):
                raw = extract_text_from_pdf(path)
            else:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    raw = f.read()

            # Clean text ------------------------------------------------------
            raw = clean_text(raw)
            if not raw.strip():
                print(f"⚠ Skipped empty file: {path}")
                continue

            # Chunking --------------------------------------------------------
            chunks = chunk_text(raw, max_words=max_words)
            if not chunks:
                print(f"⚠ No valid chunks from: {path}")
                continue

            # Embeddings ------------------------------------------------------
            embeddings = embedder.embed(chunks)

            # Metadata --------------------------------------------------------
            metadatas = [{"source": path, "text": chunk} for chunk in chunks]

            # Add to vector store --------------------------------------------
            store.add(embeddings, metadatas)

        except Exception as e:
            print(f"❌ Failed to ingest {path}: {e}")

    # Save final index --------------------------------------------------------
    store.save()
    print("\n✅ Ingestion complete.")
    print("📦 Index saved to:", store.index_path)
    print("📁 Metadata saved to:", store.metadata_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs and TXT into FAISS vector store.")
    parser.add_argument("--data_dir", required=True, help="Directory containing .pdf and .txt files")
    parser.add_argument("--model", default=None, help="Optional sentence-transformers model name")
    parser.add_argument("--max_words", type=int, default=250, help="Target words per chunk")
    args = parser.parse_args()

    ingest_folder(args.data_dir, model_name=args.model, max_words=args.max_words)
    