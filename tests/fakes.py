"""Deterministic test doubles so unit tests never require a running Ollama."""

from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """Maps text containing a known keyword to a fixed vector.

    Lets tests control cosine similarity exactly instead of depending on a
    real embedding model.
    """

    def __init__(self, vector_map: dict[str, list[float]], default: list[float]):
        self.vector_map = vector_map
        self.default = default

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        for keyword, vector in self.vector_map.items():
            if keyword in text:
                return vector
        return self.default


class FakeChain:
    """Stands in for the prompt|llm Runnable; records whether it was invoked."""

    def __init__(self, response: str = "fake answer"):
        self.response = response
        self.invoked_with: dict[str, str] | None = None

    def invoke(self, inputs: dict[str, str]) -> str:
        self.invoked_with = inputs
        return self.response
