import os
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = None):
        model_name = model_name or os.getenv("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        """
        texts: list[str] -> returns numpy array (n, d)
        """
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
