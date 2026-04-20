import hashlib

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from config import HF_TOKEN

_EMBEDDINGS_INSTANCE = None


class LocalHashEmbeddings(Embeddings):
    """Offline-safe fallback embeddings with deterministic token hashing."""

    def __init__(self, dim=256):
        self.dim = dim

    def _embed_text(self, text):
        vector = [0.0] * self.dim
        tokens = (text or "").lower().split()

        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            idx = int(digest[:8], 16) % self.dim
            sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
            vector[idx] += sign

        norm = sum(value * value for value in vector) ** 0.5
        if norm > 0:
            vector = [value / norm for value in vector]

        return vector

    def embed_documents(self, texts):
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text):
        return self._embed_text(text)


class SafeEmbeddings(Embeddings):
    """Uses API embeddings first and falls back to local hashing if needed."""

    def __init__(self, primary=None, fallback=None):
        self.primary = primary
        self.fallback = fallback or LocalHashEmbeddings(dim=256)
        self._using_fallback = primary is None

    def embed_documents(self, texts):
        if self._using_fallback:
            return self.fallback.embed_documents(texts)

        try:
            return self.primary.embed_documents(texts)
        except Exception:
            self._using_fallback = True
            return self.fallback.embed_documents(texts)

    def embed_query(self, text):
        if self._using_fallback:
            return self.fallback.embed_query(text)

        try:
            return self.primary.embed_query(text)
        except Exception:
            self._using_fallback = True
            return self.fallback.embed_query(text)


def get_embeddings():
    global _EMBEDDINGS_INSTANCE

    if _EMBEDDINGS_INSTANCE is not None:
        return _EMBEDDINGS_INSTANCE

    primary = None
    if HF_TOKEN:
        try:
            primary = HuggingFaceEndpointEmbeddings(
                huggingfacehub_api_token=HF_TOKEN,
                model="sentence-transformers/all-MiniLM-L6-v2",
            )
        except Exception:
            primary = None

    _EMBEDDINGS_INSTANCE = SafeEmbeddings(primary=primary, fallback=LocalHashEmbeddings(dim=256))
    return _EMBEDDINGS_INSTANCE
