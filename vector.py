# Imported all the relevant libraires ill need
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
import os
import tempfile
import time

# nomic-embed-text is the only embedding model that should be resident
# alongside llama3.1:8b under the 8GB VRAM limit (see claude.md).
embeddings = OllamaEmbeddings(model="nomic-embed-text")

db_location = "./chrome_lanchain_db"


def with_retry(func, attempts=3, delay=2):
    """Retries an Ollama-backed call a few times before giving up.

    Ollama spins up a separate llama-server subprocess per model on an
    ephemeral port; on this machine that subprocess's GPU/CUDA init is
    occasionally flaky, causing a transient connection-refused error on
    the first call. Retrying with a short backoff resolves it without
    needing a code fix (see the "actively refused ... /tokenize" issue).
    """
    last_error = None
    for attempt in range(attempts):
        try:
            return func()
        except Exception as e:
            last_error = e
            if attempt < attempts - 1:
                time.sleep(delay * (attempt + 1))
    raise last_error


def process_file(uploaded_file):
    content = uploaded_file.getvalue()
    file_hash = hashlib.sha256(content).hexdigest()

    vector_store = Chroma(
        collection_name="docmind",
        persist_directory=db_location,
        embedding_function=embeddings,
    )

    # Skip re-embedding if this exact file content is already ingested.
    already_ingested = vector_store.get(where={"file_hash": file_hash}, limit=1)
    if not already_ingested["ids"]:
        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            if suffix == ".csv":
                loader = CSVLoader(file_path=tmp_path, encoding="utf-8")
            elif suffix == ".pdf":
                loader = PyPDFLoader(tmp_path)
            else:
                raise ValueError(f"Unsupported file type: {suffix}")

            documents = loader.load()
        finally:
            os.remove(tmp_path)

        splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)

        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["source"] = uploaded_file.name

        ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
        with_retry(lambda: vector_store.add_documents(documents=chunks, ids=ids))

    return vector_store.as_retriever(search_kwargs={"k": 4})