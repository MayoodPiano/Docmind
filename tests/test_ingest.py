from pathlib import Path

from langchain_chroma import Chroma

from ingest import (
    hash_content,
    ingest_file,
    list_ingested_filenames,
    remove_file,
)
from tests.fakes import FakeEmbeddings


def make_store(tmp_path: Path) -> Chroma:
    return Chroma(
        collection_name="test",
        embedding_function=FakeEmbeddings(vector_map={}, default=[1.0, 0.0]),
        persist_directory=str(tmp_path / "chroma"),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def test_hash_content_is_deterministic_and_content_sensitive() -> None:
    assert hash_content(b"hello") == hash_content(b"hello")
    assert hash_content(b"hello") != hash_content(b"world")


def test_ingest_file_adds_chunks(tmp_path: Path) -> None:
    store = make_store(tmp_path)

    added = ingest_file(store, "notes.txt", b"Some notes about the project.")

    assert added is True
    assert list_ingested_filenames(store) == ["notes.txt"]


def test_ingest_file_is_idempotent_on_reupload(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    content = b"Some notes about the project."

    first = ingest_file(store, "notes.txt", content)
    second = ingest_file(store, "notes.txt", content)

    assert first is True
    assert second is False
    records = store.get()
    assert len(records["ids"]) == 1


def test_ingest_file_rejects_unsupported_extension(tmp_path: Path) -> None:
    store = make_store(tmp_path)

    try:
        ingest_file(store, "notes.docx", b"content")
        raised = False
    except ValueError:
        raised = True

    assert raised


def test_remove_file_deletes_only_its_own_chunks(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    ingest_file(store, "a.txt", b"content a")
    ingest_file(store, "b.txt", b"content b")

    remove_file(store, "a.txt")

    assert list_ingested_filenames(store) == ["b.txt"]
