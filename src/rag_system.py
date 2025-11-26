"""
Main RAG System orchestrator with full security stack
Coordinates all 8 security techniques
"""

from typing import Dict, List
from langchain_community.llms import Ollama

from src.models import User, AccessLevel, UserType
from src.schemas import QueryResponse, SourceDocument, SessionContext
from src.document_loader import DocumentProcessor
from src.vectorstore import VectorStoreManager
from src.pipeline import PipelineFactory
from src.security import QueryIntentClassifier, OutputFilter


class SecureRAGSystem:
    """
    Main RAG system with 8-layer security implementation:
    1. Separate vector stores
    2. Metadata-based filtering
    3. Separate pipelines
    4. Prompt guardrails
    5. Query intent classification
    6. Output filtering
    7. Backend ACLs
    8. Context isolation
    """
    
    def __init__(
        self,
        model_name: str = "llama3.2",
        embedding_model: str = "nomic-embed-text",
        persist_directory: str = "./chroma_db"
    ):
        print("="*70)
        print("INITIALIZING SECURE RAG SYSTEM")
        print("="*70)
        
        self.model_name = model_name
        
        # Initialize LLM
        print(f"Loading LLM: {model_name}...")
        self.llm = Ollama(model=model_name, temperature=0)
        
        # Initialize components
        print(f"Loading embeddings: {embedding_model}...")
        self.document_processor = DocumentProcessor()
        self.vectorstore_manager = VectorStoreManager(
            embedding_model=embedding_model,
            persist_directory=persist_directory
        )
        self.pipeline_factory = PipelineFactory(self.llm, self.vectorstore_manager)
        
        # Security components
        self.intent_classifier = QueryIntentClassifier(self.llm)
        self.output_filter = OutputFilter()
        
        # Technique 8: Context isolation - Track user sessions
        self.session_contexts = {}
        
        print("✓ System initialized\n")
    
    def create_vectorstores(
        self,
        public_pdfs: List[str],
        confidential_pdfs: List[str],
        force_recreate: bool = False
    ):
        """
        Load documents and create separate vector stores
        Implements Technique 1 & 2
        
        Args:
            public_pdfs: List of public PDF paths
            confidential_pdfs: List of confidential PDF paths
            force_recreate: If True, recreate stores even if they exist
        """
        print("="*70)
        print("CREATING VECTOR STORES")
        print("="*70)
        
        # Check if vector stores already exist
        import os
        public_exists = os.path.exists(f"{self.vectorstore_manager.persist_directory}/public")
        confidential_exists = os.path.exists(f"{self.vectorstore_manager.persist_directory}/confidential")
        
        if public_exists and confidential_exists and not force_recreate:
            print("\n✓ Vector stores already exist. Loading existing stores...")
            self.vectorstore_manager.load_existing_stores()
            print("✓ Loaded existing vector stores successfully!\n")
            return
        
        if not force_recreate and (public_exists or confidential_exists):
            print("\n⚠ Partial vector stores found. Recreating all stores...")
        
        # Process public documents
        print("\n[PUBLIC DOCUMENTS]")
        public_chunks = self.document_processor.process_documents(
            public_pdfs,
            AccessLevel.PUBLIC
        )
        
        if public_chunks:
            self.vectorstore_manager.create_public_store(public_chunks)
        else:
            print("⚠ Warning: No public documents loaded")
        
        # Process confidential documents
        print("\n[CONFIDENTIAL DOCUMENTS]")
        confidential_chunks = self.document_processor.process_documents(
            confidential_pdfs,
            AccessLevel.CONFIDENTIAL
        )
        
        if confidential_chunks:
            self.vectorstore_manager.create_confidential_store(confidential_chunks)
        else:
            print("⚠ Warning: No confidential documents loaded")
        
        print("\n✓ Vector stores created successfully!\n")
    
    def _initialize_session(self, user: User):
        """Technique 8: Context isolation - Initialize user session"""
        if user.session_id not in self.session_contexts:
            self.session_contexts[user.session_id] = SessionContext(
                user_id=user.user_id,
                user_type=user.user_type.value
            )
    
    def query(self, question: str, user: User) -> QueryResponse:
        """
        Process query through complete security stack
        
        Args:
            question: User's question
            user: User object with access credentials
            
        Returns:
            QueryResponse with answer, sources, and metadata
        """
        # Technique 8: Context isolation
        self._initialize_session(user)
        
        print(f"\n[QUERY] User: {user.user_type.value} | Session: {user.session_id}")
        print(f"Question: {question}")
        
        # Technique 5: Query intent classification
        is_allowed, reason = self.intent_classifier.classify_intent(question, user)
        if not is_allowed:
            print(f"❌ Query blocked: {reason}")
            
            # Log blocked query
            self.session_contexts[user.session_id].add_query(
                question=question,
                answer=f"Access Denied: {reason}",
                sources_count=0,
                blocked=True
            )
            
            return QueryResponse(
                answer=f"Access Denied: {reason}",
                sources=[],
                access_level="BLOCKED",
                user_type=user.user_type.value,
                blocked=True
            )
        
        print("✓ Query intent approved")
        
        # Technique 3: Get user-specific pipeline
        try:
            qa_chain = self.pipeline_factory.create_pipeline_for_user(user)
            
            # Execute query
            print("Processing query...")
            result = qa_chain.invoke({"query": question})
            
            answer = result["result"]
            source_docs = result.get("source_documents", [])
            
            print(f"✓ Retrieved {len(source_docs)} source documents")
            
            # Technique 6: Output filtering
            filtered_answer = self.output_filter.filter_response(answer, user)
            
            # Process sources with access control (Technique 7: Backend ACLs)
            allowed_sources = []
            for doc in source_docs:
                doc_access = doc.metadata.get("access_level", "public")
                doc_access_level = AccessLevel(doc_access)
                
                # Verify user can access this source
                if user.can_access(doc_access_level):
                    allowed_sources.append(
                        SourceDocument(
                            file=doc.metadata.get("source_file", "unknown"),
                            page=str(doc.metadata.get("page", "N/A")),
                            access_level=doc_access,
                            chunk_index=str(doc.metadata.get("chunk_index", "N/A"))
                        )
                    )
            
            # Additional source filtering
            sources_dict = [source.model_dump() for source in allowed_sources]
            filtered_sources_dict = self.output_filter.sanitize_sources(sources_dict, user)
            filtered_sources = [SourceDocument(**s) for s in filtered_sources_dict]
            
            # Log query (Technique 8: Context isolation)
            self.session_contexts[user.session_id].add_query(
                question=question,
                answer=filtered_answer,
                sources_count=len(filtered_sources),
                blocked=False
            )
            
            print(f"✓ Query completed successfully")
            
            return QueryResponse(
                answer=filtered_answer,
                sources=filtered_sources,
                access_level=user.user_type.value,
                user_type=user.user_type.value,
                blocked=False
            )
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            
            # Log error
            self.session_contexts[user.session_id].add_query(
                question=question,
                answer=f"Error: {str(e)}",
                sources_count=0,
                blocked=True
            )
            
            return QueryResponse(
                answer=f"Error processing query: {str(e)}",
                sources=[],
                access_level=user.user_type.value,
                user_type=user.user_type.value,
                blocked=True
            )
    
    def get_session_history(self, session_id: str) -> SessionContext:
        """Get query history for a session (Technique 8)"""
        return self.session_contexts.get(
            session_id,
            SessionContext(user_id="unknown", user_type="unknown")
        )
    
    def clear_session(self, session_id: str):
        """Clear session context (Technique 8)"""
        if session_id in self.session_contexts:
            del self.session_contexts[session_id]
            print(f"✓ Session {session_id} cleared")
    
    def reset_vectorstores(self):
        """Delete all vector stores to force recreation"""
        print("Deleting existing vector stores...")
        self.vectorstore_manager.delete_stores()
        print("✓ Vector stores deleted. Run create_vectorstores() to rebuild.")
    
    def check_vectorstore_status(self):
        """Check if vector stores exist and are loaded"""
        import os
        public_exists = os.path.exists(f"{self.vectorstore_manager.persist_directory}/public")
        confidential_exists = os.path.exists(f"{self.vectorstore_manager.persist_directory}/confidential")
        
        status = {
            "public_store_exists": public_exists,
            "confidential_store_exists": confidential_exists,
            "public_store_loaded": self.vectorstore_manager.public_vectorstore is not None,
            "confidential_store_loaded": self.vectorstore_manager.confidential_vectorstore is not None
        }
        
        print("\n" + "="*70)
        print("VECTOR STORE STATUS")
        print("="*70)
        print(f"Public store exists on disk: {status['public_store_exists']}")
        print(f"Public store loaded in memory: {status['public_store_loaded']}")
        print(f"Confidential store exists on disk: {status['confidential_store_exists']}")
        print(f"Confidential store loaded in memory: {status['confidential_store_loaded']}")
        print("="*70 + "\n")
        
        return status