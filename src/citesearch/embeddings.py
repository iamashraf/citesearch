"""Embeddings abstraction: swappable backends (ollama/huggingface), both
implementing LangChain's own Embeddings interface so they plug directly
into any LangChain-compatible vector store, not just Chroma."""

import threading
from contextvars import ContextVar
from functools import lru_cache

import requests
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from citesearch.config import Settings
from citesearch.llm import OllamaUnavailableError

OLLAMA_EMBED_TIMEOUT_SECONDS = 30
# -1 pins the small embedder: a finite keep_alive evicts it and the next query pays a cold load
OLLAMA_EMBED_KEEP_ALIVE = -1
embed_query_cap: ContextVar[float | None] = ContextVar("embed_query_cap", default=None)  # /v1/ground sets a wall-clock cap in seconds for its own worker thread; None keeps the plain 30 s timeout
EMBED_ABANDONED_EXTRA_SECONDS = 3  # a capped call that ran out leaves its HTTP call to end by this much past the cap
# embed_documents sends every text in the batch as one request, so a flat
# per-call timeout sized for one text isn't enough -- found against a real
# Ollama server, where a 12-text batch took 28.41s. Base covers connection
# + per-request overhead; per-text covers the actual embedding work.
OLLAMA_EMBED_BATCH_BASE_TIMEOUT_SECONDS = 15
OLLAMA_EMBED_BATCH_PER_TEXT_TIMEOUT_SECONDS = 5


class OllamaEmbeddings(Embeddings):
    """Talks to a local Ollama server's /api/embeddings (single) and
    /api/embed (batch) endpoints."""

    def __init__(self, model: str, base_url: str):
        self.model = model
        self.base_url = base_url

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        try:
            response = requests.post(f"{self.base_url}{path}", json=body, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise OllamaUnavailableError(
                f"Could not reach Ollama at {self.base_url}. Is it running? Check OLLAMA_BASE_URL."
            ) from exc
        response.raise_for_status()
        return response.json()

    def _post_capped(self, path: str, body: dict, cap: float) -> dict:
        """Returns or raises within cap seconds of wall time, even if the server trickles bytes (requests only limits each read). The abandoned thread ends at the requests timeout."""
        box: dict = {}

        def run() -> None:
            try:
                box["data"] = self._post(path, body, cap + EMBED_ABANDONED_EXTRA_SECONDS)
            except Exception as exc:
                box["error"] = exc

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(cap)
        if worker.is_alive():
            raise OllamaUnavailableError(f"Ollama at {self.base_url} did not answer within {cap:g} s.")
        if "error" in box:
            raise box["error"]
        return box["data"]

    def embed_query(self, text: str) -> list[float]:
        body = {"model": self.model, "prompt": text, "keep_alive": OLLAMA_EMBED_KEEP_ALIVE}
        cap = embed_query_cap.get()
        data = self._post("/api/embeddings", body, OLLAMA_EMBED_TIMEOUT_SECONDS) if cap is None else self._post_capped("/api/embeddings", body, cap)
        if "embedding" not in data:
            raise ValueError(f"Ollama embeddings response has no 'embedding' key: {str(data)[:200]}")
        return data["embedding"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        timeout = OLLAMA_EMBED_BATCH_BASE_TIMEOUT_SECONDS + OLLAMA_EMBED_BATCH_PER_TEXT_TIMEOUT_SECONDS * len(texts)
        data = self._post("/api/embed", {"model": self.model, "input": texts, "keep_alive": OLLAMA_EMBED_KEEP_ALIVE}, timeout)
        if "embeddings" not in data:
            raise ValueError(f"Ollama embed response has no 'embeddings' key: {str(data)[:200]}")
        if len(data["embeddings"]) != len(texts):
            raise ValueError(f"Ollama returned {len(data['embeddings'])} embeddings for {len(texts)} texts")
        return data["embeddings"]


class HuggingFaceEmbeddings(Embeddings):
    """Loads a sentence-transformers model directly into this process."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in self._model.encode(text)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vector] for vector in self._model.encode(texts)]


@lru_cache
def _get_embeddings_cached(
    backend: str, ollama_model: str, ollama_base_url: str, huggingface_model: str
) -> Embeddings:
    """Settings itself isn't hashable, so this is keyed on the specific
    primitives that determine the backend -- loaded once per distinct
    config, not once per call (HuggingFaceEmbeddings.__init__ does a real
    model load, same reasoning as the Reranker's own lru_cache)."""
    if backend == "ollama":
        return OllamaEmbeddings(model=ollama_model, base_url=ollama_base_url)
    if backend == "huggingface":
        return HuggingFaceEmbeddings(model_name=huggingface_model)
    raise ValueError(f"Unknown embeddings backend: {backend!r}")


def get_embeddings(settings: Settings) -> Embeddings:
    """Factory: builds the backend matching settings.embeddings_backend."""
    return _get_embeddings_cached(
        settings.embeddings_backend,
        settings.ollama_embedding_model,
        settings.ollama_base_url,
        settings.huggingface_embedding_model,
    )
