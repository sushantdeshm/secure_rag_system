"""
Pydantic schemas for request/response validation
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

# class DocumentMetadata(BaseModel):
#     """Metadata for a document chunk"""
#     access_level: str = Field(..., description="Access level: public or confidential")
#     source_file: str = Field(..., description="Source filename")
#     page: Optional[int] = Field(None, description="Page number")
#     chunk_index: Optional[int] = Field(None, description="Chunk index")
#     doc_hash: Optional[str] = Field(None, description="Document content hash")
#     full_path: Optional[str] = Field(None, description="Full file path")

class SourceDocument(BaseModel):
    """Source document reference in response"""
    file: str = Field(..., description="Source filename")
    page: str = Field(..., description="Page number or N/A")
    access_level: str = Field(..., description="Document access level")
    chunk_index: Optional[str] = Field(None, description="Chunk index")

# class QueryRequest(BaseModel):
#     """Request model for queries"""
#     question: str = Field(..., description="User's question", min_length=1)
#     user_id: str = Field(..., description="User identifier")
#     session_id: str = Field(..., description="Session identifier")

class QueryResponse(BaseModel):
    """Response model for queries"""
    answer: str = Field(..., description="Generated answer")
    sources: List[SourceDocument] = Field(
        default_factory=list,
        description="Source documents used"
    )
    access_level: str = Field(..., description="User access level or BLOCKED")
    user_type: str = Field(..., description="User type")
    blocked: bool = Field(default=False, description="Whether query was blocked")

class SessionQuery(BaseModel):
    """Query history entry"""
    question: str = Field(..., description="Question asked")
    answer: str = Field(..., description="Answer provided")
    sources_count: int = Field(..., description="Number of sources used")
    blocked: bool = Field(..., description="Whether query was blocked")

class SessionContext(BaseModel):
    """Session context for tracking user queries"""
    user_id: str = Field(..., description="User identifier")
    user_type: str = Field(..., description="User type")
    queries: List[SessionQuery] = Field(
        default_factory=list,
        description="Query history"
    )
    created_at: Optional[str] = Field(None, description="Session creation timestamp")
    
    def add_query(self, question: str, answer: str, sources_count: int, blocked: bool):
        """Add a query to the session history"""
        self.queries.append(
            SessionQuery(
                question=question,
                answer=answer,
                sources_count=sources_count,
                blocked=blocked
            )
        )

# class IntentClassificationResult(BaseModel):
#     """Result of query intent classification"""
#     is_allowed: bool = Field(..., description="Whether query is allowed")
#     reason: str = Field(..., description="Reason for decision")
#     confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Classification confidence")

# class DocumentLoadResult(BaseModel):
#     """Result of document loading operation"""
#     success: bool = Field(..., description="Whether loading succeeded")
#     file_path: str = Field(..., description="Path to loaded file")
#     pages_loaded: int = Field(default=0, description="Number of pages loaded")
#     chunks_created: int = Field(default=0, description="Number of chunks created")
#     error_message: Optional[str] = Field(None, description="Error message if failed")

# class VectorStoreStats(BaseModel):
#     """Statistics about vector stores"""
#     public_documents: int = Field(default=0, description="Number of public documents")
#     confidential_documents: int = Field(default=0, description="Number of confidential documents")
#     total_chunks: int = Field(default=0, description="Total number of chunks")