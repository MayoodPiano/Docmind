from langchain_core.documents import Document

from ingest import CHUNK_OVERLAP, CHUNK_SIZE, chunk_documents


def test_chunk_documents_splits_long_text_into_multiple_chunks() -> None:
    long_text = "word " * (CHUNK_SIZE // 2)
    document = Document(page_content=long_text, metadata={"source": "big.txt"})

    chunks = chunk_documents([document])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)


def test_chunk_documents_preserves_metadata() -> None:
    long_text = "word " * (CHUNK_SIZE // 2)
    document = Document(page_content=long_text, metadata={"source": "big.txt", "file_hash": "abc"})

    chunks = chunk_documents([document])

    assert all(chunk.metadata["source"] == "big.txt" for chunk in chunks)
    assert all(chunk.metadata["file_hash"] == "abc" for chunk in chunks)


def test_chunk_documents_leaves_short_text_as_single_chunk() -> None:
    document = Document(page_content="short text", metadata={"source": "small.txt"})

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].page_content == "short text"


def test_consecutive_chunks_overlap() -> None:
    long_text = "".join(f"sentence{i}. " for i in range(400))
    document = Document(page_content=long_text, metadata={"source": "big.txt"})

    chunks = chunk_documents([document])

    assert len(chunks) > 1
    first_tail = chunks[0].page_content[-CHUNK_OVERLAP:]
    second_head = chunks[1].page_content
    assert any(word in second_head for word in first_tail.split())
