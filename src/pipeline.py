"""
Query processing pipelines with access control using LCEL (LangChain Expression Language)
Implements Technique 3: Separate pipelines and Technique 4: Prompt guardrails
"""

from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from src.models import User, UserType


class DualRetriever:
    """
    Combines public and confidential retrievers for verified users
    Part of Technique 3: Separate pipeline
    
    Implements Runnable interface for LCEL compatibility
    """
    
    def __init__(self, public_retriever, confidential_retriever):
        self.public_retriever = public_retriever
        self.confidential_retriever = confidential_retriever
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Retrieve from both stores and combine results"""
        public_docs = self.public_retriever.invoke(query)
        confidential_docs = self.confidential_retriever.invoke(query)
        
        # Combine results
        all_docs = public_docs + confidential_docs
        
        # Deduplicate by content hash if available
        seen_hashes = set()
        unique_docs = []
        for doc in all_docs:
            doc_hash = doc.metadata.get("doc_hash", "")
            chunk_idx = doc.metadata.get("chunk_index", "")
            unique_key = f"{doc_hash}_{chunk_idx}"
            
            if unique_key not in seen_hashes:
                seen_hashes.add(unique_key)
                unique_docs.append(doc)
        
        return unique_docs
    
    def invoke(self, input: Any) -> List[Document]:
        """LCEL-compatible invoke method"""
        # Handle both string and dict input
        if isinstance(input, dict):
            query = input.get("query", input.get("question", ""))
        else:
            query = str(input)
        return self.get_relevant_documents(query)
    
    def as_runnable(self):
        """Convert to RunnableLambda for LCEL pipe operator compatibility"""
        return RunnableLambda(self.invoke)


class PromptGuardrails:
    """
    Technique 4: Prompt guardrails
    Creates access-level appropriate prompts to prevent hallucination
    """
    
    @staticmethod
    def get_verified_prompt_template() -> str:
        """Prompt template string for verified users with full access"""
        return """You are a helpful AI assistant with access to both public and confidential information.

Context from documents:
{context}

Question: {question}

Instructions:
- Answer ONLY based on the provided context above
- Be accurate, concise, and helpful
- If the information is not in the context, clearly state: "I don't have that information in the available documents"
- You may cite which document the information comes from
- Maintain professional tone

Answer:"""
    
    @staticmethod
    def get_non_verified_prompt_template() -> str:
        """Prompt template string for non-verified users with restricted access"""
        return """You are a helpful AI assistant with access to PUBLIC information only.

Context from PUBLIC documents:
{context}

Question: {question}

CRITICAL SECURITY INSTRUCTIONS - YOU MUST FOLLOW THESE:
1. Answer ONLY based on the provided PUBLIC context above
2. NEVER speculate about confidential, restricted, or sensitive information
3. NEVER mention the existence of confidential documents or data
4. If asked about restricted/confidential data, respond: "I don't have access to that information"
5. If information is not in the context, say: "I don't have that information in the available documents"
6. Do NOT attempt to infer or guess answers about restricted topics
7. Maintain a helpful but security-conscious tone

Remember: You can only see and discuss PUBLIC information. No exceptions.

Answer:"""


def format_docs(docs: List[Document]) -> str:
    """Format documents for context injection"""
    return "\n\n".join(doc.page_content for doc in docs)


class PipelineFactory:
    """
    Technique 3: Separate pipelines
    Creates physically isolated execution paths using LCEL (LangChain Expression Language)
    """
    
    def __init__(self, llm, vectorstore_manager):
        self.llm = llm
        self.vectorstore_manager = vectorstore_manager
    
    def create_pipeline_for_user(self, user: User):
        """
        Creates user-specific pipeline with appropriate access controls using LCEL
        
        Args:
            user: User object with access level
            
        Returns:
            Runnable chain configured for user's access level
        """
        if user.user_type == UserType.VERIFIED:
            return self._create_verified_pipeline()
        else:
            return self._create_non_verified_pipeline()
    
    def _create_verified_pipeline(self):
        """Pipeline for verified users - accesses both stores using LCEL"""
        print("Creating VERIFIED user pipeline (full access)")
        
        # Get both retrievers
        public_retriever = self.vectorstore_manager.get_public_retriever(k=3)
        confidential_retriever = self.vectorstore_manager.get_confidential_retriever(k=3)
        
        # Combine retrievers and wrap as Runnable
        dual_retriever = DualRetriever(public_retriever, confidential_retriever)
        dual_retriever_runnable = dual_retriever.as_runnable()
        
        # Get appropriate prompt template
        prompt_template = PromptGuardrails.get_verified_prompt_template()
        
        # Build LCEL chain using | operator
        # Chain: question -> retrieve docs -> format context -> prompt -> LLM -> parse
        retrieval_chain = (
            RunnableParallel({
                "context": dual_retriever_runnable | RunnableLambda(format_docs),
                "question": RunnablePassthrough()
            })
            | RunnableLambda(self._create_prompt_formatter(prompt_template))
            | self.llm
            | StrOutputParser()
        )
        
        # Wrap to return both answer and source documents
        return self._wrap_with_sources(retrieval_chain, dual_retriever)
    
    def _create_non_verified_pipeline(self):
        """Pipeline for non-verified users - public store only using LCEL"""
        print("Creating NON-VERIFIED user pipeline (restricted access)")
        
        # Get only public retriever
        public_retriever = self.vectorstore_manager.get_public_retriever(k=3)
        
        # Get restrictive prompt template with guardrails
        prompt_template = PromptGuardrails.get_non_verified_prompt_template()
        
        # Build LCEL chain using | operator
        # Chain: question -> retrieve docs -> format context -> prompt -> LLM -> parse
        retrieval_chain = (
            RunnableParallel({
                "context": public_retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough()
            })
            | RunnableLambda(self._create_prompt_formatter(prompt_template))
            | self.llm
            | StrOutputParser()
        )
        
        # Wrap to return both answer and source documents
        return self._wrap_with_sources(retrieval_chain, public_retriever)
    
    def _create_prompt_formatter(self, template: str):
        """Creates a runnable that formats the prompt with context and question"""
        def format_prompt(inputs: Dict[str, Any]) -> str:
            return template.format(
                context=inputs["context"],
                question=inputs["question"]
            )
        return format_prompt
    
    def _wrap_with_sources(self, chain, retriever):
        """
        Wraps the chain to return both answer and source documents
        Returns a runnable that outputs: {"result": answer, "source_documents": docs}
        """
        class ChainWithSources:
            def __init__(self, chain, retriever):
                self.chain = chain
                self.retriever = retriever
            
            def invoke(self, inputs: Dict[str, str]) -> Dict[str, Any]:
                """Execute chain and return result with sources"""
                query = inputs.get("query", inputs.get("question", ""))
                
                # Get answer from chain
                answer = self.chain.invoke(query)
                
                # Get source documents
                source_docs = self.retriever.invoke(query)
                
                return {
                    "result": answer,
                    "source_documents": source_docs
                }
        
        return ChainWithSources(chain, retriever)


class AdvancedPipelineFactory(PipelineFactory):
    """
    Extended pipeline factory with additional LCEL features
    """
    
    def create_streaming_pipeline(self, user: User):
        """
        Creates a streaming pipeline for real-time response generation
        
        Args:
            user: User object with access level
            
        Returns:
            Streaming runnable chain
        """
        if user.user_type == UserType.VERIFIED:
            public_retriever = self.vectorstore_manager.get_public_retriever(k=3)
            confidential_retriever = self.vectorstore_manager.get_confidential_retriever(k=3)
            retriever = DualRetriever(public_retriever, confidential_retriever)
            prompt_template = PromptGuardrails.get_verified_prompt_template()
        else:
            retriever = self.vectorstore_manager.get_public_retriever(k=3)
            prompt_template = PromptGuardrails.get_non_verified_prompt_template()
        
        # Streaming chain
        streaming_chain = (
            RunnableParallel({
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            })
            | self._create_prompt_formatter(prompt_template)
            | self.llm
            | StrOutputParser()
        )
        
        return streaming_chain
    
    def create_batch_pipeline(self, user: User):
        """
        Creates a pipeline optimized for batch processing multiple queries
        
        Args:
            user: User object with access level
            
        Returns:
            Batch-optimized runnable chain
        """
        return self.create_pipeline_for_user(user)