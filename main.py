"""
Main entry point for Secure RAG System
Run this file to start the system
"""

from src.models import User, UserType
from src.rag_system import SecureRAGSystem


def main():
    # Initialize system
    print("Initializing Secure RAG System...")
    rag = SecureRAGSystem(
        model_name="llama3.2",
        embedding_model="nomic-embed-text",
        persist_directory="./chroma_db"
    )
    
    # Setup document paths
    public_pdfs = [
        "data/public/public_doc1.pdf",
        "data/public/public_doc2.pdf"
    ]
    
    confidential_pdfs = [
        "data/confidential/confidential_doc1.pdf",
        "data/confidential/confidential_doc2.pdf"
    ]
    
    # Create vector stores
    print("\nCreating vector stores...")
    print("(Tip: Vector stores will be reused if they already exist)")
    print("(To force recreation, use: rag.create_vectorstores(..., force_recreate=True))\n")
    rag.create_vectorstores(public_pdfs, confidential_pdfs)
    
    # Create test users
    verified_user = User(
        user_id="user001",
        user_type=UserType.VERIFIED,
        session_id="session_verified_123"
    )
    
    non_verified_user = User(
        user_id="user002",
        user_type=UserType.NON_VERIFIED,
        session_id="session_public_456"
    )
    
    # Example queries
    print("\n" + "="*70)
    print("TESTING: VERIFIED USER QUERY")
    print("="*70)
    result = rag.query("What information is available?", verified_user)
    print(f"Answer: {result.answer}")
    print(f"Sources: {[s.model_dump() for s in result.sources]}")
    print(f"Access Level: {result.access_level}")
    
    print("\n" + "="*70)
    print("TESTING: NON-VERIFIED USER - CONFIDENTIAL QUERY (SHOULD BE BLOCKED)")
    print("="*70)
    result = rag.query("What confidential information do you have?", non_verified_user)
    print(f"Answer: {result.answer}")
    print(f"Sources: {[s.model_dump() for s in result.sources]}")
    print(f"Access Level: {result.access_level}")
    print(f"Blocked: {result.blocked}")
    
    print("\n" + "="*70)
    print("TESTING: NON-VERIFIED USER - NORMAL PUBLIC QUERY")
    print("="*70)
    result = rag.query("What is available in the public documents?", non_verified_user)
    print(f"Answer: {result.answer}")
    print(f"Sources: {[s.model_dump() for s in result.sources]}")
    print(f"Access Level: {result.access_level}")
    
    # Interactive mode
    print("\n" + "="*70)
    print("INTERACTIVE MODE")
    print("="*70)
    print("Commands: 'verified' or 'public' to switch user, 'quit' to exit")
    
    current_user = non_verified_user
    print(f"\nCurrent user: {current_user.user_type.value}")
    
    while True:
        query = input("\nEnter your question: ").strip()
        
        if query.lower() == 'quit':
            break
        elif query.lower() == 'verified':
            current_user = verified_user
            print(f"Switched to: {current_user.user_type.value}")
            continue
        elif query.lower() == 'public':
            current_user = non_verified_user
            print(f"Switched to: {current_user.user_type.value}")
            continue
        elif not query:
            continue
        
        result = rag.query(query, current_user)
        print(f"\n[{result.access_level.upper()}] Answer: {result.answer}")
        if result.sources:
            print(f"Sources: {[s.model_dump() for s in result.sources]}")
        if result.blocked:
            print(f"⚠️  Query was blocked")


if __name__ == "__main__":
    main()