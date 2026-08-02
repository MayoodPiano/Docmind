import streamlit as st
from langchain_chroma import Chroma
from langchain_core.runnables import Runnable

from ingest import get_vector_store as _get_vector_store
from ingest import ingest_file, list_ingested_filenames, remove_file
from rag import answer_question, build_chain

st.set_page_config(page_title="Docmind", page_icon="📄")


@st.cache_resource
def get_vector_store() -> Chroma:
    return _get_vector_store()


@st.cache_resource
def get_chain() -> Runnable:
    return build_chain()


def render_sidebar(store: Chroma) -> None:
    st.sidebar.header("Documents")

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploaded_files = st.sidebar.file_uploader(
        "Upload PDF, CSV, or TXT files",
        type=["pdf", "csv", "txt"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    for uploaded_file in uploaded_files or []:
        content = uploaded_file.getvalue()
        added = ingest_file(store, uploaded_file.name, content)
        if added:
            st.sidebar.success(f"Ingested {uploaded_file.name}")
        else:
            st.sidebar.info(f"{uploaded_file.name} already ingested")

    filenames = list_ingested_filenames(store)
    if not filenames:
        st.sidebar.caption("No documents uploaded yet.")
        return

    st.sidebar.subheader("Uploaded files")
    for filename in filenames:
        col1, col2 = st.sidebar.columns([4, 1])
        col1.text(filename)
        if col2.button("🗑", key=f"remove_{filename}"):
            remove_file(store, filename)
            st.session_state.uploader_key += 1
            st.rerun()


def render_chat(store: Chroma, chain: Runnable) -> None:
    st.title("Docmind")
    st.caption("Ask questions grounded only in your uploaded documents.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask a question about your documents")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    answer = answer_question(store, chain, question)
    response = answer.text
    if answer.sources:
        response += "\n\n**Sources:** " + ", ".join(answer.sources)

    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.write(response)


def main() -> None:
    store = get_vector_store()
    chain = get_chain()
    render_sidebar(store)
    render_chat(store, chain)


main()
