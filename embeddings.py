"""Text to Vector Embeddings Module using SentenceTransformers."""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

class LocalEmbeddingModel:
    """Class for managing local embedding model."""
    
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convert list of texts to vectors."""
        return self.model.encode(texts, show_progress_bar=False).tolist()