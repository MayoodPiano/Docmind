"""Retrieval-augmented answering: strict grounding in retrieved document chunks."""

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_ollama import OllamaLLM

ANSWER_MODEL = "llama3.1:8b"
RETRIEVAL_K = 4
SIMILARITY_THRESHOLD = 0.5

INSUFFICIENT_DATA_MESSAGE = "Insufficient data in the provided documents."

_PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below. Do not use any
outside knowledge. If the context does not contain the answer, say so.

Context:
{context}

Question: {question}"""
)


@dataclass
class Answer:
    text: str
    sources: list[str]


def build_chain(model: str = ANSWER_MODEL) -> Runnable:
    llm = OllamaLLM(model=model, temperature=0)
    return _PROMPT | llm


def answer_question(
    store: Chroma,
    chain: Runnable,
    question: str,
    k: int = RETRIEVAL_K,
    threshold: float = SIMILARITY_THRESHOLD,
) -> Answer:
    results = store.similarity_search_with_relevance_scores(question, k=k)
    relevant = [doc for doc, score in results if score >= threshold]

    if not relevant:
        return Answer(text=INSUFFICIENT_DATA_MESSAGE, sources=[])

    context = _format_context(relevant)
    text = chain.invoke({"context": context, "question": question})
    sources = sorted({doc.metadata["source"] for doc in relevant if doc.metadata.get("source")})
    return Answer(text=text, sources=sources)


def _format_context(documents: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in documents)
