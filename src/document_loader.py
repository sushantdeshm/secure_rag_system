"""
Document loading and processing with metadata tagging
"""

import os
import hashlib
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from src.models import AccessLevel


class DocumentProcessor:
    """
    Handles document loading, chunking, and metadata tagging
    Implements Technique 2: Metadata-based filtering
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_pdf(self, pdf_path: str, access_level: AccessLevel) -> List[Document]:
        """
        Load a single PDF and add metadata
        
        Args:
            pdf_path: Path to PDF file
            access_level: Access level for this document
            
        Returns:
            List of Document objects with metadata
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        # Load PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # Add metadata to each page
        for doc in documents:
            doc.metadata["access_level"] = access_level.value
            doc.metadata["source_file"] = os.path.basename(pdf_path)
            doc.metadata["full_path"] = pdf_path
            
            # Create content hash for tracking
            content_hash = hashlib.md5(
                doc.page_content.encode('utf-8')
            ).hexdigest()[:8]
            doc.metadata["doc_hash"] = content_hash
        
        return documents
    
    def load_multiple_pdfs(
        self,
        pdf_paths: List[str],
        access_level: AccessLevel
    ) -> List[Document]:
        """
        Load multiple PDFs with same access level
        
        Args:
            pdf_paths: List of PDF file paths
            access_level: Access level for these documents
            
        Returns:
            Combined list of all documents
        """
        all_documents = []
        
        for pdf_path in pdf_paths:
            try:
                docs = self.load_pdf(pdf_path, access_level)
                all_documents.extend(docs)
                print(f"✓ Loaded: {os.path.basename(pdf_path)} ({len(docs)} pages)")
            except Exception as e:
                print(f"✗ Error loading {pdf_path}: {str(e)}")
        
        return all_documents
    
    def chunk_documents(
        self,
        documents: List[Document]
    ) -> List[Document]:
        """
        Split documents into chunks while preserving metadata
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of chunked documents with preserved metadata
        """
        chunks = self.text_splitter.split_documents(documents)
        
        # Ensure all chunks retain access level metadata
        for i, chunk in enumerate(chunks):
            if "access_level" not in chunk.metadata:
                raise ValueError(f"Chunk {i} missing access_level metadata!")
            
            # Add chunk index for tracking
            chunk.metadata["chunk_index"] = i
        
        return chunks
    
    def process_documents(
        self,
        pdf_paths: List[str],
        access_level: AccessLevel
    ) -> List[Document]:
        """
        Complete pipeline: Load PDFs -> Chunk -> Add metadata
        
        Args:
            pdf_paths: List of PDF paths
            access_level: Access level to assign
            
        Returns:
            Processed and chunked documents ready for vectorization
        """
        # Load documents
        documents = self.load_multiple_pdfs(pdf_paths, access_level)
        
        if not documents:
            print(f"Warning: No documents loaded for {access_level.value}")
            return []
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        print(f"Processed {len(documents)} pages into {len(chunks)} chunks "
              f"(Access: {access_level.value})")
        
        return chunks