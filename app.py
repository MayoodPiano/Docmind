import html

import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from rag_core import INSUFFICIENT_DATA_MESSAGE, process_file, stream_with_retry, with_retry

st.set_page_config(page_title="Docmind", page_icon="📄", layout="centered")

st.markdown(
    """
    <style>
    .docmind-header {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #16233a 0%, #0f172a 100%);
        border: 1px solid #232b3d;
        margin-bottom: 1.5rem;
    }
    .docmind-header h1 {
        margin: 0;
        font-size: 1.8rem;
    }
    .docmind-header p {
        margin: 0.35rem 0 0 0;
        color: #8b98ac;
        font-size: 0.95rem;
    }
    .docmind-source {
        display: inline-block;
        background: rgba(45, 212, 191, 0.12);
        color: #2dd4bf;
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.78rem;
        margin: 0.5rem 0.35rem 0 0;
    }
    </style>
    <div class="docmind-header">
        <h1>📄 Docmind</h1>
        <p>Ask questions about your own documents — answers grounded only in what you upload.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = OllamaLLM(model="llama3.1:8b", temperature=0)

template = """
Only Answer the questions provided from the Document shared,

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model


def _source_label(doc, fallback_name):
    filename = doc.metadata.get("source", fallback_name)
    if "page" in doc.metadata:
        label = f"{filename} · page {doc.metadata['page'] + 1}"
    elif "row" in doc.metadata:
        label = f"{filename} · row {doc.metadata['row'] + 1}"
    else:
        label = filename
    return html.escape(label, quote=True)


with st.sidebar:
    st.subheader("📎 Upload a document")
    uploaded_file = st.file_uploader(
        "Upload your file here", type=["csv", "pdf", "txt"], label_visibility="collapsed"
    )
    if uploaded_file:
        st.success(f"Ready: {uploaded_file.name}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        for source in message.get("sources", []):
            st.markdown(f'<span class="docmind-source">{source}</span>', unsafe_allow_html=True)

if uploaded_file:
    progress_bar = st.progress(0.0, text="Processing document...")

    def _update_progress(done, total):
        progress_bar.progress(done / total, text=f"Embedding batch {done} of {total}...")

    retriever, truncation_message = process_file(uploaded_file, on_progress=_update_progress)
    progress_bar.empty()
    if truncation_message:
        st.warning(truncation_message)

    question = st.chat_input("Ask a question about your document")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.spinner("Thinking..."):
            retrieved_docs = with_retry(lambda: retriever.invoke(question))

        sources = []
        with st.chat_message("assistant"):
            if not retrieved_docs:
                result = INSUFFICIENT_DATA_MESSAGE
                st.write(result)
            else:
                reviews = "\n\n".join(doc.page_content for doc in retrieved_docs)
                result = st.write_stream(
                    stream_with_retry(
                        lambda: chain.stream({"reviews": reviews, "question": question})
                    )
                )
                seen = set()
                for doc in retrieved_docs:
                    label = _source_label(doc, uploaded_file.name)
                    if label not in seen:
                        seen.add(label)
                        sources.append(label)
                for source in sources:
                    st.markdown(f'<span class="docmind-source">{source}</span>', unsafe_allow_html=True)

        st.session_state.messages.append(
            {"role": "assistant", "content": result, "sources": sources}
        )
else:
    st.info("Upload a PDF, CSV, or TXT file in the sidebar to get started.")
