"""
RAG Chatbot — A production-ready Retrieval-Augmented Generation chatbot.

Built with LangChain, Streamlit, FAISS, and HuggingFace embeddings.

Grounding mechanism
-------------------
The core safety feature is the custom prompt template (GROUNDED_PROMPT).
It explicitly instructs the LLM to:
  1. Answer ONLY from the provided context.
  2. Never use prior knowledge or training data.
  3. Reply with the exact phrase "Not found in document" when no answer
     exists in the context.

This prompt is injected into the retrieval chain so every generation is
constrained by the retrieved document chunks. Combined with temperature=0
for deterministic output, this gives strong hallucination prevention.
"""

import os
import tempfile

from dotenv import load_dotenv

load_dotenv()  # must run before streamlit to pick up env vars

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVAL_K = 4

PROVIDER_GROQ = "Groq"
PROVIDER_GEMINI = "Google Gemini"

# ---------------------------------------------------------------------------
# Grounding prompt template
# ---------------------------------------------------------------------------
# The LLM is told to rely *only* on {context}. If the answer is not there,
# it must output exactly "Not found in document". This is the central
# mechanism that prevents hallucination.
#
# Note: uses {input} (not {question}) because create_retrieval_chain /
# create_stuff_documents_chain pass the user query under the key "input".
# ---------------------------------------------------------------------------

GROUNDED_PROMPT = PromptTemplate(
    input_variables=["context", "input"],
    template="""You are a precise assistant. Answer the question using ONLY the context below.

Rules (strictly enforced):
1. If the answer is in the context, give it directly and concisely.
2. If the answer is NOT in the context, respond with exactly:
   "Not found in document"
3. Do NOT use any prior knowledge or information outside the context.
4. Do NOT speculate, infer, or combine facts not explicitly connected.
5. Do NOT prefix with phrases like "Based on the context" or "According to the document".

Context:
{context}

Question:
{input}

Answer:""",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@st.cache_resource
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return HuggingFace all-MiniLM-L6-v2 embeddings running on CPU.

    Cached via @st.cache_resource so the model is downloaded only once
    per session, not on every sidebar re-render.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm(provider: str, api_key: str):
    """Instantiate the chosen LLM provider with zero temperature."""
    if provider == PROVIDER_GROQ:
        if not api_key:
            st.error("Groq API key is required.")
            st.stop()
        from langchain_groq import ChatGroq

        return ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0)

    if provider == PROVIDER_GEMINI:
        if not api_key:
            st.error("Google Gemini API key is required.")
            st.stop()
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            api_key=api_key, model="gemini-1.5-flash", temperature=0
        )

    st.error(f"Unsupported provider: {provider}")
    st.stop()


def build_vectorstore(pdf_path: str):
    """Load PDF -> split into chunks -> embed -> return FAISS index.

    Returns None when the PDF contains no extractable text.
    """
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    if not documents:
        st.warning("No text could be extracted from this PDF.")
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        st.warning("No text chunks could be created from this PDF.")
        return None

    embeddings = get_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def build_rag_chain(vectorstore, provider, api_key):
    """Build a LangChain expression-language retrieval chain.

    Uses create_retrieval_chain + create_stuff_documents_chain (modern API)
    which supports native streaming of answer tokens.
    """
    llm = get_llm(provider, api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    combine_docs_chain = create_stuff_documents_chain(llm, GROUNDED_PROMPT)
    return create_retrieval_chain(retriever, combine_docs_chain)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("RAG Chatbot")

# Session state -------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# Sidebar -------------------------------------------------------------------

with st.sidebar:
    st.header("Configuration")

    provider = st.selectbox("LLM Provider", [PROVIDER_GROQ, PROVIDER_GEMINI])

    env_key = "GROQ_API_KEY" if provider == PROVIDER_GROQ else "GOOGLE_API_KEY"
    api_key = st.text_input(
        f"{provider} API Key",
        type="password",
        value=os.getenv(env_key, ""),
        help=f"Set via {env_key} env var or type here.",
    )

    st.divider()
    st.header("Document")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        with st.spinner("Indexing document…"):
            try:
                st.session_state.vectorstore = build_vectorstore(tmp_path)
                if st.session_state.vectorstore is not None:
                    st.success(f"Indexed '{uploaded_file.name}'")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")
                st.session_state.vectorstore = None
            finally:
                os.unlink(tmp_path)

    rag_chain = None
    if st.session_state.vectorstore is not None:
        try:
            rag_chain = build_rag_chain(
                st.session_state.vectorstore, provider, api_key
            )
        except Exception as exc:
            st.error(f"Failed to initialise LLM: {exc}")

    st.divider()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# Chat area -----------------------------------------------------------------
# Display existing conversation history

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle new user input

if prompt := st.chat_input("Ask a question about your document…"):
    prompt = prompt.strip()
    if not prompt:
        st.warning("Please enter a non-empty question.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if rag_chain is None:
        response = "Please upload a PDF and configure a valid API key first."
        with st.chat_message("assistant"):
            st.markdown(response)
    else:
        with st.chat_message("assistant"):
            placeholder = st.empty()
            response = ""
            sources = None
            try:
                # Stream answer tokens into the placeholder in real time.
                # The first chunk contains the retrieved documents ("context"),
                # subsequent chunks contain answer tokens ("answer").
                for chunk in rag_chain.stream({"input": prompt}):
                    if "context" in chunk:
                        sources = chunk["context"]
                    elif "answer" in chunk:
                        response += chunk["answer"]
                        placeholder.markdown(response + "▌")
                placeholder.markdown(response)
            except Exception as exc:
                response = f"Error: {exc}"
                placeholder.markdown(response)

            # Show retrieved source chunks in an expander for transparency.
            if sources and response.strip() and response.strip() != "Not found in document":
                with st.expander("Sources"):
                    for i, doc in enumerate(sources):
                        page = doc.metadata.get("page", "?")
                        preview = doc.page_content[:300].replace("\n", " ")
                        st.markdown(f"**[{i+1}] Page {page}**")
                        st.markdown(f"> {preview}…")

    st.session_state.messages.append({"role": "assistant", "content": response})
