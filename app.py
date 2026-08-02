import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import process_file
import pandas as pd

st.title('Welcome to Docmind')
st.text('This helps you look throught the document you shared locally')

model = OllamaLLM(model="llama3.1:8b", temperature=0)

template = """
Only Answer the questions provided from the Document shared,

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

uploaded_file = st.file_uploader("Upload your file here", type = ["csv", "pdf"])

if uploaded_file:
    retriever = process_file(uploaded_file)

    question = st.text_input("Ask a question: ")

    if question:
        retrieved_docs = retriever.invoke(question)
        reviews = "\n\n".join(doc.page_content for doc in retrieved_docs)
        result = chain.invoke({"reviews": reviews, "question": question})
        st.write(result)

    # df = pd.read_csv(uploaded_file)
    # st.write(df.describe())
