import streamlit as st
import boto3
import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI

s3 = boto3.client('s3')

BUCKET_NAME = "rag-doc-bucket-abhishek"

def download_faiss():
    os.makedirs("faiss_index", exist_ok=True)
    
    files = ["index.faiss", "index.pkl"]
    for file in files:
        s3.download_file(BUCKET_NAME, f"faiss_index/{file}", f"faiss_index/{file}")

def load_qa():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    qa = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever())

    return qa

st.title("📄 RAG Chatbot")

if st.button("Load Knowledge Base"):
    download_faiss()
    st.session_state.qa = load_qa()

query = st.text_input("Ask your question")

if query and "qa" in st.session_state:
    result = st.session_state.qa.invoke({"query": query})
    st.write(result["result"])