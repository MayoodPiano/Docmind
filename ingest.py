"""Document ingestion: load, chunk, embed, and store PDF/CSV/TXT files in Chroma."""

import hashlib
import tempfile
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "nomic-embed-text"

# 1 token ~= 4 characters for English text. Kept as a character-based
# approximation (instead of a real tokenizer) so the app never needs
# network access to fetch tokenizer data - it must stay fully local.
CHARS_PER_TOKEN = 4
CHUNK_SIZE = 512 * CHARS_PER_TOKEN
CHUNK_OVERLAP = 60 * CHARS_PER_TOKEN

COLLECTION_NAME = "docmind"
PERSIST_DIRECTORY = "chroma_db"

_LOADERS = {
    ".pdf": PyPDFLoader,
    ".csv": CSVLoader,
    ".txt": TextLoader,
}


def get_vector_store(persist_directory: str = PERSIST_DIRECTORY) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=persist_directory,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def hash_content(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_documents(file_path: Path, suffix: str) -> list[Document]:
    loader_cls = _LOADERS[suffix]
    loader = loader_cls(str(file_path))
    return loader.load()


def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def already_ingested(store: Chroma, file_hash: str) -> bool:
    existing = store.get(where={"file_hash": file_hash}, limit=1)
    return len(existing.get("ids", [])) > 0


def ingest_file(store: Chroma, filename: str, content: bytes) -> bool:
    """Chunk and add a file's content to the vector store.

    Returns False without adding anything if this exact content was
    already ingested (idempotent re-upload).
    """
    file_hash = hash_content(content)
    if already_ingested(store, file_hash):
        return False

    suffix = Path(filename).suffix.lower()
    if suffix not in _LOADERS:
        raise ValueError(f"Unsupported file type: {suffix}")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        documents = load_documents(tmp_path, suffix)
    finally:
        tmp_path.unlink(missing_ok=True)

    for doc in documents:
        doc.metadata["source"] = filename
        doc.metadata["file_hash"] = file_hash

    chunks = chunk_documents(documents)
    ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
    store.add_documents(chunks, ids=ids)
    return True


def remove_file(store: Chroma, filename: str) -> None:
    store.delete(where={"source": filename})


def list_ingested_filenames(store: Chroma) -> list[str]:
    records = store.get(include=["metadatas"])
    filenames = {meta["source"] for meta in records.get("metadatas", []) if meta.get("source")}
    return sorted(filenames)
