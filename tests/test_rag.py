from pathlib import Path
from typing import cast

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import Runnable

from rag import INSUFFICIENT_DATA_MESSAGE, answer_question
from tests.fakes import FakeChain, FakeEmbeddings


def make_store(tmp_path: Path) -> Chroma:
    embeddings = FakeEmbeddings(
        vector_map={"cat": [1.0, 0.0], "dog": [0.0, 1.0]},
        default=[0.5, 0.5],
    )
    store = Chroma(
        collection_name="test",
        embedding_function=embeddings,
        persist_directory=str(tmp_path / "chroma"),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    store.add_documents(
        [
            Document(page_content="cat facts", metadata={"source": "cats.txt"}),
            Document(page_content="dog facts", metadata={"source": "dogs.txt"}),
        ],
        ids=["cat_chunk", "dog_chunk"],
    )
    return store


def test_answer_question_returns_grounded_answer_above_threshold(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    chain = FakeChain(response="Cats are great.")

    answer = answer_question(store, cast(Runnable, chain), "cat", k=2, threshold=0.5)

    assert answer.text == "Cats are great."
    assert answer.sources == ["cats.txt"]
    assert chain.invoked_with is not None


def test_answer_question_falls_back_when_below_threshold(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    chain = FakeChain(response="should not be used")

    answer = answer_question(store, cast(Runnable, chain), "cat", k=2, threshold=1.5)

    assert answer.text == INSUFFICIENT_DATA_MESSAGE
    assert answer.sources == []
    assert chain.invoked_with is None


def test_answer_question_only_cites_relevant_sources(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    chain = FakeChain(response="Cats are great.")

    answer = answer_question(store, cast(Runnable, chain), "cat", k=2, threshold=0.5)

    assert "dogs.txt" not in answer.sources
