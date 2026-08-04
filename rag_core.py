# Imported all the relevant libraires ill need
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
import itertools
import os
import tempfile
import time

# nomic-embed-text is the only embedding model that should be resident
# alongside llama3.1:8b under the 8GB VRAM limit (see claude.md).
embeddings = OllamaEmbeddings(model="nomic-embed-text")

db_location = "./chrome_lanchain_db"

# Two separate constraints on batch size:
# 1. Chroma's underlying insert has a hard limit around 5461 items per
#    call (chromadb's default max_batch_size) - exceeding it raises.
# 2. On this machine, single embed calls above ~200 texts reliably crash
#    Ollama's GPU runner subprocess (not just slow - retrying the same
#    oversized batch fails identically every time). Measured directly:
#    100/150/175/200 texts succeeded repeatedly and quickly (~70-85
#    texts/sec); 250/500/1000/2000 failed every time, even against an
#    already-warm runner. 200 is the largest size confirmed safe.
INGEST_BATCH_SIZE = 200

# Simple safety cap: a CSV far larger than this would take an excessively
# long time to embed row-by-row. Just process the first N rows rather than
# the whole file - no attempt to sample "smartly" or summarize the rest.
MAX_CSV_ROWS = 100_000

# chromadb's SQLite backend has a hard limit on how many bind variables a
# single query can use. Fetching or deleting all chunk ids for a large file
# (tens of thousands) in one unfiltered call hits "too many SQL variables" -
# confirmed directly against a real 54k-row file. Page through results in
# small chunks instead of asking for everything at once.
CHROMA_PAGE_SIZE = 300

# claude.md's grounding contract: below this cosine similarity, treat the
# question as unanswerable from the uploaded document rather than letting
# the model improvise from general knowledge.
SIMILARITY_THRESHOLD = 0.5
INSUFFICIENT_DATA_MESSAGE = "Insufficient data in the provided documents."

_LOADERS = {
    ".csv": CSVLoader,
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
}


def with_retry(func, attempts=5, delay=3):
    """Retries an Ollama-backed call a few times before giving up.

    Ollama spins up a separate llama-server subprocess per model on an
    ephemeral port; on this machine that subprocess's GPU/CUDA init is
    occasionally flaky ("GPU discovery watchdog timed out" in Ollama's own
    logs), causing a transient connection-refused error. Observed failures
    cluster in rapid bursts of a few hundred ms to a few seconds, so this
    needs a handful of attempts with real backoff to reliably ride out.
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


def warm_up_embeddings():
    """Forces the nomic-embed-text runner to fully load before real work
    starts, with generous retries on this cheap call. Ingestion later hits
    the same flaky GPU-discovery path but on a much more expensive batch -
    warming up first means a cold-start failure costs one tiny retry loop
    instead of losing progress on a real batch.
    """
    with_retry(lambda: embeddings.embed_query("warmup"), attempts=8, delay=3)


def stream_with_retry(make_stream, attempts=3, delay=2):
    """Same idea as with_retry, but for a streaming call.

    make_stream is a zero-arg callable that returns a fresh generator each
    time it's called. If the connection fails before any chunk is yielded,
    it's safe to retry from scratch. A failure after partial output has
    already been yielded is not retried further (would duplicate text).
    """
    last_error = None
    for attempt in range(attempts):
        try:
            yielded_any = False
            for chunk in make_stream():
                yielded_any = True
                yield chunk
            return
        except Exception as e:
            last_error = e
            if yielded_any or attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))
    raise last_error


def _get_all_ids(vector_store, file_hash):
    """Fetches every chunk id for a file_hash, paged to stay under
    chromadb's SQL-variable limit rather than one unbounded get()."""
    ids = []
    offset = 0
    while True:
        page = vector_store.get(
            where={"file_hash": file_hash},
            limit=CHROMA_PAGE_SIZE,
            offset=offset,
            include=[],
        )
        page_ids = page["ids"]
        ids.extend(page_ids)
        if len(page_ids) < CHROMA_PAGE_SIZE:
            return ids
        offset += CHROMA_PAGE_SIZE


def _delete_ids(vector_store, ids):
    """Deletes ids in small batches, same SQL-variable-limit reason as
    _get_all_ids."""
    for start in range(0, len(ids), CHROMA_PAGE_SIZE):
        vector_store.delete(ids=ids[start : start + CHROMA_PAGE_SIZE])


def _load_documents(tmp_path, suffix):
    """Loads a temp file into Documents. CSV is read lazily and capped at
    MAX_CSV_ROWS + 1 rows, so a huge CSV never gets fully parsed into memory
    just to be truncated afterward - work is bounded up front."""
    if suffix == ".csv":
        loader = CSVLoader(file_path=tmp_path, encoding="utf-8")
        documents = list(itertools.islice(loader.lazy_load(), MAX_CSV_ROWS + 1))
        truncation_message = None
        if len(documents) > MAX_CSV_ROWS:
            truncation_message = (
                f"This file is very large - only the first {MAX_CSV_ROWS} "
                f"rows will be processed."
            )
            documents = documents[:MAX_CSV_ROWS]
        return documents, truncation_message

    loader_cls = _LOADERS.get(suffix)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {suffix}")
    return loader_cls(tmp_path).load(), None


def process_file(uploaded_file, on_progress=None):
    """on_progress, if given, is called as on_progress(done, total) after
    each ingestion batch completes, so a UI can show real progress on
    large files instead of a plain indefinite spinner.

    Returns (retriever, truncation_message). truncation_message is a
    user-facing string if a CSV exceeded MAX_CSV_ROWS and was capped,
    otherwise None.
    """
    content = uploaded_file.getvalue()
    file_hash = hashlib.sha256(content).hexdigest()
    suffix = os.path.splitext(uploaded_file.name)[1].lower()

    vector_store = Chroma(
        collection_name="docmind",
        persist_directory=db_location,
        embedding_function=embeddings,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        documents, truncation_message = _load_documents(tmp_path, suffix)
    finally:
        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        chunk.metadata["file_hash"] = file_hash
        chunk.metadata["source"] = uploaded_file.name

    ids = [f"{file_hash}_{i}" for i in range(len(chunks))]

    # A prior ingestion attempt may have crashed partway through (this file
    # type has hit real GPU-runner crashes mid-batch). Checking for "any
    # chunk with this hash" would treat that partial state as complete and
    # silently serve an incomplete document forever. Instead, compare the
    # full expected ID set against what's actually stored, and redo the
    # whole ingestion if anything is missing.
    existing_ids = _get_all_ids(vector_store, file_hash)
    if set(existing_ids) != set(ids):
        if existing_ids:
            _delete_ids(vector_store, existing_ids)

        warm_up_embeddings()

        total_batches = (len(chunks) + INGEST_BATCH_SIZE - 1) // INGEST_BATCH_SIZE
        for batch_num, start in enumerate(range(0, len(chunks), INGEST_BATCH_SIZE), start=1):
            batch_chunks = chunks[start : start + INGEST_BATCH_SIZE]
            batch_ids = ids[start : start + INGEST_BATCH_SIZE]
            with_retry(
                lambda bc=batch_chunks, bi=batch_ids: vector_store.add_documents(
                    documents=bc, ids=bi
                )
            )
            if on_progress:
                on_progress(batch_num, total_batches)

    # All uploads share one Chroma collection, so without this filter a
    # query would search every previously uploaded file too, not just the
    # one currently active - retrieval must stay scoped to this file_hash.
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": 4,
            "score_threshold": SIMILARITY_THRESHOLD,
            "filter": {"file_hash": file_hash},
        },
    )
    return retriever, truncation_message
