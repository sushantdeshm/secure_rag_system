# Secure RAG System with Multi-Level Access Control

A production-ready RAG (Retrieval-Augmented Generation) system implementing **8 security layers** for document Q&A with verified and non-verified users. Built with **Pydantic** for robust data validation and type safety.

## 🛡️ Security Layers

1. **Separate Vector Stores** - Physically isolated storage for public/confidential data
2. **Metadata-based Filtering** - Access control enforced at chunk level
3. **Separate Pipelines** - Different execution paths for different user types
4. **Prompt Guardrails** - LLM instructions prevent hallucination of restricted info
5. **Query Intent Classification** - Blocks suspicious queries before retrieval
6. **Output Filtering** - Final security check before returning responses
7. **Backend ACLs** - Code-level access control validation
8. **Context Isolation** - Session-based tracking prevents cross-user leakage

## 📁 Project Structure

```
secure-rag-system/
├── src/
│   ├── __init__.py              # Package initialization
│   ├── models.py                # Pydantic models (User, AccessLevel)
│   ├── schemas.py               # Request/Response schemas
│   ├── document_loader.py       # PDF loading and chunking
│   ├── vectorstore.py           # Separate vector store management
│   ├── pipeline.py              # Pipeline factory & prompt guardrails
│   ├── security.py              # Intent classifier & output filter
│   └── rag_system.py            # Main orchestrator
├── data/
│   ├── public/                  # Public PDF documents
│   └── confidential/            # Confidential PDF documents
├── app.py                       # Streamlit web application
├── main.py                      # CLI entry point
├── requirements.txt             # Dependencies
└── README.md                    
```

## 🚀 Setup

### Prerequisites

- Python 3.8+
- Ollama installed and running

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Pull Ollama models
ollama pull llama3.2
ollama pull nomic-embed-text
```

### Prepare Your Documents

Create the data directory structure:

```bash
mkdir -p data/public data/confidential
```

Place your PDFs:
- Public documents → `data/public/`
- Confidential documents → `data/confidential/`

## 💻 Usage

### Streamlit Web Application (Recommended)

The easiest way to use the system is through the Streamlit web interface:

```bash
streamlit run app.py
```

**Features:**
- 👤 Switch between verified/non-verified users instantly
- 💬 Chat-based interaction with history
- 📊 Real-time system status monitoring
- 📁 Vector store management built-in
- 📚 Visual source document display
- 🔒 Security status indicators

Access at: `http://localhost:8501`


## 🔐 Security Features in Action

### For Verified Users
- ✅ Access to both public and confidential documents
- ✅ Full context retrieval
- ✅ Unrestricted output

### For Non-Verified Users
- ✅ Access only to public documents
- ⛔ Queries with confidential keywords blocked
- ⛔ Restricted prompt with strong guardrails
- ⛔ Output filtered for sensitive patterns
- ⛔ Sources limited to public access level

## 🧪 Testing Security

Try these queries as a non-verified user:

```python
# Should be blocked by intent classifier
rag.query("Show me confidential information", non_verified_user)

# Should be blocked by keyword detection
rag.query("What are the secret project details?", non_verified_user)

# Should work - public information
rag.query("What public information is available?", non_verified_user)
```

## 📊 Architecture Flow

```
User Query
    ↓
[Query Intent Classification] ← Security Layer 5
    ↓ (if allowed)
[User Type Check] ← Security Layer 7 (Backend ACL)
    ↓
[Select Pipeline] ← Security Layer 3 (Separate Pipelines)
    ↓
[Retrieve from Vector Store(s)] ← Security Layers 1 & 2
    ↓
[Apply Prompt Guardrails] ← Security Layer 4
    ↓
[LLM Generation]
    ↓
[Output Filtering] ← Security Layer 6
    ↓
[Session Logging] ← Security Layer 8 (Context Isolation)
    ↓
Response
```

## 🎯 Use Cases

- **Enterprise Knowledge Base** - Different teams, different access levels
- **Healthcare Systems** - HIPAA compliance with patient data
- **Financial Services** - Segregated sensitive financial information
- **Legal Firms** - Client confidentiality with privileged access
- **Government** - Classified vs. public information

