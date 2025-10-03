import streamlit as st
from langchain.llms import LlamaCpp
from langchain.document_loaders import UnstructuredFileLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_unstructured import UnstructuredLoader

# Load local LLM: TinyLlama
llm = LlamaCpp(
    model_path="models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    n_gpu_layers=0,    # set to nonzero for GPU acceleration
    n_batch=1024,
    n_ctx=2048,
    verbose=True,
)

# Load and split documents
docs = []
loader = UnstructuredLoader("docs/Agentic_AI.pdf")
loaded_docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
docs += splitter.split_documents(loaded_docs)

# Generate embeddings
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)

# Create retrieval-enabled QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"
)

# Streamlit UI
st.title("Local GenAI RAG Chatbot")
if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.text_input("Ask a question about your documents:")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    response = qa_chain.run(user_input)
    st.session_state.messages.append({"role": "assistant", "content": response})

for msg in st.session_state.messages:
    st.write(f"**{msg['role'].capitalize()}**: {msg['content']}")

