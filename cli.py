import os

from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from rag_core import INSUFFICIENT_DATA_MESSAGE, process_file, with_retry

model = OllamaLLM(model="llama3.1:8b", temperature=0)

template = """
Only Answer the questions provided from the Document shared,

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model


class _LocalFile:
    """Wraps a file on disk so it matches Streamlit's UploadedFile interface
    (the interface rag_core.process_file expects: .name and .getvalue())."""

    def __init__(self, path):
        self.name = os.path.basename(path)
        with open(path, "rb") as f:
            self._content = f.read()

    def getvalue(self):
        return self._content


file_path = input("Path to a PDF, CSV, or TXT file: ")
retriever, truncation_message = process_file(_LocalFile(file_path))
if truncation_message:
    print(truncation_message)

while True:
    print("\n\n-------------------------------------")
    question = input("ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        print("you have quit")
        break

    retrieved_docs = with_retry(lambda: retriever.invoke(question))
    if not retrieved_docs:
        print(INSUFFICIENT_DATA_MESSAGE)
        continue

    reviews = "\n\n".join(doc.page_content for doc in retrieved_docs)
    result = with_retry(lambda: chain.invoke({"reviews": reviews, "question": question}))
    print(result)
