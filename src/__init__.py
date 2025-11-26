"""
Secure RAG System Package
Multi-tenant document Q&A with 8-layer security
"""

from src.models import User, UserType, AccessLevel
from src.rag_system import SecureRAGSystem
from src.schemas import (
    # QueryRequest,
    QueryResponse,
    SourceDocument,
    SessionContext,
    # IntentClassificationResult,
    # DocumentLoadResult,
    # VectorStoreStats
)

__version__ = "1.0.0"

__all__ = [
    "SecureRAGSystem",
    "User",
    "UserType",
    "AccessLevel",
    # "QueryRequest",
    "QueryResponse",
    "SourceDocument",
    "SessionContext",
    # "IntentClassificationResult",
    # "DocumentLoadResult",
    # "VectorStoreStats"
]