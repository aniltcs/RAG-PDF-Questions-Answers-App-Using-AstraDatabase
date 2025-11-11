## RAG Q&A Conversation With PDF Including Chat History and Duplicate Prevention
import streamlit as st
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import trim_messages
from langchain_community.vectorstores.cassandra import Cassandra
import cassio
import hashlib
import os

# -------------------------------
# Helper Functions
# -------------------------------

def file_hash(file):
    """Generate MD5 hash for uploaded file."""
    return hashlib.md5(file.getvalue()).hexdigest()

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Get or create chat session history."""
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

def get_trimmed_history(session_id: str):
    """Return trimmed messages for history to avoid token overflow."""
    history = get_session_history(session_id)
    return trimmer.invoke(history.messages)

# -------------------------------
# Streamlit App Layout
# -------------------------------
st.title("Conversational RAG With PDF Uploads and Chat History using Astra DB")
st.write("Upload PDFs and chat with their content.")

# Input API keys and tokens
api_key = st.text_input("Enter your Groq API key:", type="password")
hf_api_key = st.text_input("Enter your Hugging Face API key:", type="password")
astra_db_application_token = st.text_input("Enter your Astra DB Application Token:", type="password")
astra_db_id = st.text_input("Enter your Astra DB Id:", type="password")

# Initialize session state for chat and processed hashes
if 'store' not in st.session_state:
    st.session_state.store = {}
if 'processed_hashes' not in st.session_state:
    st.session_state.processed_hashes = set()

# -------------------------------
# Main Logic: Only run if all tokens are provided
# -------------------------------
if api_key and hf_api_key and astra_db_application_token and astra_db_id:

    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"use_auth_token": hf_api_key}
    )

    # Initialize Cassandra (Astra DB)
    cassio.init(token=astra_db_application_token, database_id=astra_db_id)
    astra_vector_store = Cassandra(
        embedding=embeddings,
        table_name="qa_pdf_demo",
        session=None,
        keyspace=None,
    )

    # Initialize LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=api_key
    )

    # Message trimmer
    trimmer = trim_messages(
        max_tokens=500,
        strategy="last",
        token_counter=llm,
        include_system=True,
        allow_partial=False,
        start_on="human"
    )

    # -------------------------------
    # Session ID
    # -------------------------------
    session_id = st.text_input("Session ID", value="default_session")

    # -------------------------------
    # File Upload
    # -------------------------------
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files", 
        type=["pdf"], 
        accept_multiple_files=True
    )

    new_files = []
    if uploaded_files:
        # Filter out files already processed in this session
        new_files = [f for f in uploaded_files if file_hash(f) not in st.session_state.processed_hashes]
        if new_files:
            for file in new_files:
                st.session_state.processed_hashes.add(file_hash(file))

            # -------------------------------
            # Load PDFs
            # -------------------------------
            all_documents = []
            for file in new_files:
                pdf_path = os.path.join("uploads", file.name)
                os.makedirs("uploads", exist_ok=True)
                with open(pdf_path, "wb") as f:
                    f.write(file.getvalue())
                loader = PyPDFLoader(pdf_path)
                docs = loader.load()
                # Attach file hash to metadata
                for doc in docs:
                    doc.metadata["file_hash"] = file_hash(file)
                all_documents.extend(docs)

            # -------------------------------
            # Split text into chunks
            # -------------------------------
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
            splits = text_splitter.split_documents(all_documents)
            astra_vector_store.add_documents(splits)
            
        # # -------------------------------
        # # Create RAG chain
        # # -------------------------------
        # # Make retriever from vector store
        retriever = astra_vector_store.as_retriever()
        # Prompt Template
        system_prompt = (
           "You are a strict assistant for question-answering tasks based **only** on the retrieved context. "
           "Do not use any prior knowledge. If the answer is not in the context, say 'I don't know'. "
           "Use at most three sentences. Keep the answer concise.\n\n{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
        )
        
        rag_chain = (
        {
            "context": RunnableLambda(lambda x: retriever.invoke(x["input"])),
            "input": RunnablePassthrough(),
            "chat_history": RunnableLambda(lambda x: x.get("chat_history", []))
        }
        | prompt
        | llm
        | StrOutputParser()
        )
        
        conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        preprocess_history=lambda session_id, _: get_trimmed_history(session_id)
        )
        
        # -------------------------------
        # Chat interface
        # -------------------------------
        user_input = st.text_input("Your question:")
        if user_input:
            response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}}
            )
            st.write("Assistant:", response)
            st.write("Chat History:", get_session_history(session_id).messages)

else:
    st.warning("Please enter the Groq API Key, Hugging Face Token, Astra DB Application Token, and Astra DB Id.")
