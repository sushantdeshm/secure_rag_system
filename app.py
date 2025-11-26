"""
Simplified Streamlit App for Secure RAG System
Auto-loads or auto-builds vector stores on startup
No manual UI actions needed
"""

import streamlit as st
import uuid
from pathlib import Path
from src import SecureRAGSystem, User, UserType


# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="Secure RAG System",
    page_icon="🔐",
    layout="wide"
)


# ------------------------------------------------------------
# AUTO-LOAD OR AUTO-CREATE VECTOR STORES
# ------------------------------------------------------------
@st.cache_resource
def load_rag():
    """Create RAG instance and load/build vector stores automatically."""

    rag = SecureRAGSystem(
        model_name="llama3.2",
        embedding_model="nomic-embed-text",
        persist_directory="./chroma_db"
    )

    public_path = Path("./chroma_db/public")
    confidential_path = Path("./chroma_db/confidential")

    # CASE 1: Stores already exist → load them
    if public_path.exists() and confidential_path.exists():
        try:
            rag.load_existing_vectorstores()
            return rag
        except:
            pass  # fallback to rebuilding

    # CASE 2: Stores missing or corrupted → auto-create
    public_docs = [
        "data/public/public_doc1.pdf",
        "data/public/public_doc2.pdf",
        "data/public/public_doc3.pdf",
    ]

    confidential_docs = [
        "data/confidential/confidential_doc1.pdf",
        "data/confidential/confidential_doc2.pdf",
        "data/confidential/confidential_doc3.pdf",
    ]

    rag.create_vectorstores(public_docs, confidential_docs)
    return rag


# ------------------------------------------------------------
# SESSION STATE INITIALIZATION
# ------------------------------------------------------------
def init_session():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    if "user_id" not in st.session_state:
        st.session_state.user_id = f"user_{uuid.uuid4().hex[:8]}"

    if "chat" not in st.session_state:
        st.session_state.chat = []

    if "user_type" not in st.session_state:
        st.session_state.user_type = UserType.NON_VERIFIED


init_session()


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    # User access level
    level = st.radio(
        "Choose access level:",
        ["Non-Verified User", "Verified User"],
        index=0 if st.session_state.user_type == UserType.NON_VERIFIED else 1
    )

    st.session_state.user_type = (
        UserType.VERIFIED if level == "Verified User" else UserType.NON_VERIFIED
    )

    st.markdown("---")

    # System status
    st.subheader("📊 System Status")
    rag = load_rag()

    status = rag.check_vectorstore_status()
    st.success("RAG Loaded")
    st.success("Vector Stores Loaded" if status else "Vector Stores Missing")

    st.markdown("---")

    st.subheader("Session Info")
    st.write(f"User ID: `{st.session_state.user_id}`")
    st.write(f"Session ID: `{st.session_state.session_id[:8]}...`")
    st.write(f"Messages: {len(st.session_state.chat)}")

    if st.button("New Session"):
        st.session_state.chat = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()


# ------------------------------------------------------------
# MAIN UI - HEADER
# ------------------------------------------------------------
st.title("🔐 Secure RAG System")
st.caption("Automatic Vector Store Loading • Session Isolation • Access Control")


# ------------------------------------------------------------
# CHAT HISTORY
# ------------------------------------------------------------
for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

        # sources
        if msg.get("sources"):
            for src in msg["sources"]:
                st.info(f"{src.file} (p.{src.page}) — {src.access_level}")

        if msg.get("blocked"):
            st.error("🚫 Access Blocked")


# ------------------------------------------------------------
# USER QUERY INPUT
# ------------------------------------------------------------
query = st.chat_input("Ask your question...")

if query:
    # store user message
    st.session_state.chat.append({"role": "user", "content": query})

    # create user object
    user = User(
        user_id=st.session_state.user_id,
        user_type=st.session_state.user_type,
        session_id=st.session_state.session_id
    )

    with st.spinner("Thinking..."):
        try:
            rag = load_rag()
            result = rag.query(query, user)

            st.session_state.chat.append({
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
                "blocked": result.blocked
            })

        except Exception as e:
            st.session_state.chat.append({
                "role": "assistant",
                "content": f"Error: {str(e)}",
                "sources": [],
                "blocked": True
            })

    st.rerun()
