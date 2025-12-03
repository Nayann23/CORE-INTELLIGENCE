# app.py
"""
Core Intelligence - Flask app with both non-streaming (/query) and streaming (/stream_query)
endpoints. Designed to work with the frontend HTML you provided which prefers a streaming
plain-text endpoint at /stream_query and falls back to /query JSON.

Save this file as app.py and run:
    python app.py
"""
import os
from dotenv import load_dotenv
from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    Response,
    stream_with_context,
)

# Project-specific modules (ensure these exist in project)
from embedder import Embedder
from vector_store import VectorStore

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
INDEX_PATH = os.getenv("INDEX_PATH", "./storage/faiss_index")
METADATA_PATH = os.getenv("METADATA_PATH", "./storage/metadata.pkl")
TOP_K = int(os.getenv("TOP_K", "3"))

app = Flask(__name__, static_folder="static", template_folder="templates")

# Initialize embedder and vector store (may take a moment on first run)
embedder = Embedder(MODEL_NAME)
dim = embedder.embed(["hello"]).shape[1]
store = VectorStore(dim=dim, index_path=INDEX_PATH, metadata_path=METADATA_PATH)
store.load()


@app.route("/", methods=["GET"])
def home():
    """Render the frontend page (templates/index.html)."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/query", methods=["POST"])
def query():
    """
    Non-streaming JSON endpoint:
    Request:  POST JSON {"q": "your question", "top_k": 3}
    Response: JSON {"query": "...", "results": [{score, source, text}, ...]}
    """
    data = request.get_json(force=True, silent=True)
    if not data or "q" not in data:
        return jsonify({"error": "missing 'q' in request"}), 400

    q = data["q"]
    top_k = int(data.get("top_k", TOP_K))

    try:
        q_emb = embedder.embed([q])
        results = store.search(q_emb, top_k=top_k)
    except Exception as e:
        return jsonify({"error": f"internal error: {str(e)}"}), 500

    response_hits = []
    if results and len(results) > 0:
        for hit in results[0]:
            # hit expected shape: {"score": float, "metadata": {...}}
            md = hit.get("metadata", {}) if isinstance(hit, dict) else {}
            response_hits.append(
                {
                    "score": hit.get("score", 0.0),
                    "source": md.get("source"),
                    "text": md.get("text"),
                }
            )

    return jsonify({"query": q, "results": response_hits})


@app.route("/stream_query", methods=["POST"])
def stream_query():
    """
    Streaming plain-text endpoint the frontend expects.
    Request: POST JSON {"q":"...","top_k":3}
    Response: text/plain streamed in chunks. Client reads progressive updates.

    Behavior:
    - If no hits: returns a short plain-text message.
    - Otherwise: for each hit streams a header "[source: ...]\n\n" then the text in slices,
      separated by "\n\n---\n\n". Finally yields a trailing newline.
    """
    data = request.get_json(force=True, silent=True)
    if not data or "q" not in data:
        return jsonify({"error": "missing 'q' in request"}), 400

    q = data["q"]
    top_k = int(data.get("top_k", TOP_K))

    try:
        q_emb = embedder.embed([q])
        results = store.search(q_emb, top_k=top_k)
    except Exception as e:
        return jsonify({"error": f"internal error: {str(e)}"}), 500

    hits = results[0] if (results and len(results) > 0) else []

    # If nothing found, return a short plain-text response (not JSON) so the client stream reads it.
    if not hits:
        return Response("No matches found.\n", content_type="text/plain; charset=utf-8")

    def generate():
        try:
            # For progressive UX, yield a little at a time.
            for hit in hits:
                md = hit.get("metadata", {}) if isinstance(hit, dict) else {}
                source = md.get("source", "unknown")
                text = md.get("text", "")

                # Yield header first
                yield f"[source: {source}]\n\n"

                # Stream by sentence/paragraph when possible for nicer pacing.
                # Fallback to fixed-size slices if text is a single block.
                import re

                # Split into paragraphs (double newlines) or sentences as smaller units
                parts = []
                if "\n\n" in text:
                    parts = [p + "\n\n" for p in text.split("\n\n") if p.strip()]
                else:
                    # sentence split (keeps delimiters)
                    parts = re.split(r'(?<=[.!?])\s+', text)
                    if len(parts) == 1:
                        # fallback to fixed-size slices
                        slice_size = 800
                        parts = [text[i : i + slice_size] for i in range(0, len(text), slice_size)]

                for part in parts:
                    if part:
                        yield part

                # separator between hits
                yield "\n\n---\n\n"

            # final newline signaling end
            yield "\n"
        except GeneratorExit:
            # client disconnected
            return
        except Exception:
            # swallow unexpected errors to avoid crashing generator
            return

    return Response(stream_with_context(generate()), content_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    # If you are testing locally and want reloader off set debug=False
    app.run(host="0.0.0.0", port=port, debug=True)
