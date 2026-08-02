# Imported all the relevant libraires ill need
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import tempfile

# nomic-embed-text is the only embedding model that should be resident
# alongside llama3.1:8b under the 8GB VRAM limit (see claude.md).
embeddings = OllamaEmbeddings(model="nomic-embed-text")

db_location = "./chrome_lanchain_db"


def process_file(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded_file.getvalue())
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

    vector_store = Chroma(
        collection_name="docmind",
        persist_directory=db_location,
        embedding_function=embeddings,
    )
    vector_store.add_documents(documents=chunks)

    return vector_store.as_retriever(search_kwargs={"k": 4})