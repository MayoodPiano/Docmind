import streamlit as st
from vector import process_file
import pandas as pd

st.title('Welcome to Docmind')
st.text('This helps you look throught the document you shared locally')

uploaded_file = st.file_uploader("Upload your file here", type = ["csv", "pdf"])

if uploaded_file:
    retriever = process_file(uploaded_file)

    question = st.text_input("Ask a question: ")

    if question: 
        results = retriever.invoke(question)
        st.write(results)
    
    # df = pd.read_csv(uploaded_file)
    # st.write(df.describe())
