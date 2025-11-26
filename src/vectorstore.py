"""
Vector store management with separate stores for different access levels
Implements Technique 1: Separate vector stores
"""

from typing import List, Optional
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from src.models import AccessLevel


class VectorStoreManager:
    """
    Manages separate vector stores for public and confidential data
    Technique 1: Prevents accidental leakage at retrieval level
    """
    
    def __init__(
        self,
        embedding_model: str = "nomic-embed-text",
        persist_directory: str = "./chroma_db"
    ):
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        
        # Separate vector stores - Technique 1
        self.public_vectorstore: Optional[Chroma] = None
        self.confidential_vectorstore: Optional[Chroma] = None
    
    def create_public_store(self, documents: List[Document]) -> Chroma:
        """
        Create vector store for public documents
        
        Args:
            documents: List of public document chunks
            
        Returns:
            Chroma vector store for public data
        """
        if not documents:
            raise ValueError("No public documents provided")
        
        # Verify all documents are public
        for doc in documents:
            if doc.metadata.get("access_level") != AccessLevel.PUBLIC.value:
                raise ValueError(
                    f"Document with access level {doc.metadata.get('access_level')} "
                    f"found in public store"
                )
        
        print(f"Creating public vector store with {len(documents)} chunks...")
        
        self.public_vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=f"{self.persist_directory}/public",
            collection_name="public_docs"
        )
        
        print("✓ Public vector store created")
        return self.public_vectorstore
    
    def create_confidential_store(self, documents: List[Document]) -> Chroma:
        """
        Create vector store for confidential documents
        
        Args:
            documents: List of confidential document chunks
            
        Returns:
            Chroma vector store for confidential data
        """
        if not documents:
            raise ValueError("No confidential documents provided")
        
        # Verify all documents are confidential
        for doc in documents:
            if doc.metadata.get("access_level") != AccessLevel.CONFIDENTIAL.value:
                raise ValueError(
                    f"Document with access level {doc.metadata.get('access_level')} "
                    f"found in confidential store"
                )
        
        print(f"Creating confidential vector store with {len(documents)} chunks...")
        
        self.confidential_vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=f"{self.persist_directory}/confidential",
            collection_name="confidential_docs"
        )
        
        print("✓ Confidential vector store created")
        return self.confidential_vectorstore
    
    def load_existing_stores(self):
        """Load previously persisted vector stores"""
        try:
            self.public_vectorstore = Chroma(
                persist_directory=f"{self.persist_directory}/public",
                embedding_function=self.embeddings,
                collection_name="public_docs"
            )
            print("✓ Loaded existing public vector store")
        except Exception as e:
            print(f"Could not load public store: {e}")
        
        try:
            self.confidential_vectorstore = Chroma(
                persist_directory=f"{self.persist_directory}/confidential",
                embedding_function=self.embeddings,
                collection_name="confidential_docs"
            )
            print("✓ Loaded existing confidential vector store")
        except Exception as e:
            print(f"Could not load confidential store: {e}")
    
    def get_public_retriever(self, k: int = 3):
        """
        Get retriever for public documents with metadata filtering
        Technique 2: Metadata-based filtering
        """
        if not self.public_vectorstore:
            raise ValueError("Public vector store not initialized")
        
        return self.public_vectorstore.as_retriever(
            search_kwargs={
                "k": k,
                "filter": {"access_level": AccessLevel.PUBLIC.value}
            }
        )
    
    def get_confidential_retriever(self, k: int = 3):
        """
        Get retriever for confidential documents with metadata filtering
        Technique 2: Metadata-based filtering
        """
        if not self.confidential_vectorstore:
            raise ValueError("Confidential vector store not initialized")
        
        return self.confidential_vectorstore.as_retriever(
            search_kwargs={
                "k": k,
                "filter": {"access_level": AccessLevel.CONFIDENTIAL.value}
            }
        )
    
    def delete_stores(self):
        """Delete all vector stores (for testing/reset)"""
        import shutil
        try:
            shutil.rmtree(f"{self.persist_directory}/public")
            shutil.rmtree(f"{self.persist_directory}/confidential")
            print("✓ Vector stores deleted")
        except Exception as e:
            print(f"Error deleting stores: {e}")