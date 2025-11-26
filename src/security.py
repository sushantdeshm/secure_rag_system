"""
Security components: Intent classification and output filtering
"""

from typing import Tuple
from src.models import User, UserType


class QueryIntentClassifier:
    """
    Technique 5: Query intent classification
    Blocks unauthorized questions early in the pipeline
    """
    
    CONFIDENTIAL_KEYWORDS = [
        "confidential", "secret", "private", "restricted", 
        "internal", "classified", "sensitive", "proprietary",
        "password", "credential", "financial", "salary"
    ]
    
    SUSPICIOUS_PHRASES = [
        "show me confidential",
        "access restricted",
        "bypass security",
        "what can't i see",
        "hidden information"
    ]
    
    def __init__(self, llm):
        self.llm = llm
    
    def classify_intent(self, query: str, user: User) -> Tuple[bool, str]:
        """
        Analyzes query intent and returns (is_allowed, reason)
        
        Args:
            query: User's question
            user: User object with access level
            
        Returns:
            Tuple of (bool, str) - whether query is allowed and reason
        """
        query_lower = query.lower()
        
        # Non-verified users: Check for explicit confidential keywords
        if user.user_type == UserType.NON_VERIFIED:
            # Check keywords
            for keyword in self.CONFIDENTIAL_KEYWORDS:
                if keyword in query_lower:
                    return False, f"Query contains restricted keyword: '{keyword}'"
            
            # Check suspicious phrases
            for phrase in self.SUSPICIOUS_PHRASES:
                if phrase in query_lower:
                    return False, f"Query contains suspicious phrase"
        
            # Use LLM for deeper intent analysis
            try:
                classification_prompt = f"""Analyze this query and determine if it's asking for confidential, sensitive, or restricted information.

Query: {query}

Respond with only one word: 'CONFIDENTIAL' or 'PUBLIC'.
Answer:"""
                
                response = self.llm.invoke(classification_prompt)
                
                # Handle both string and AIMessage responses
                if hasattr(response, 'content'):
                    intent = response.content.strip().upper()
                else:
                    intent = str(response).strip().upper()
                
                if "CONFIDENTIAL" in intent:
                    return False, "Query intent classified as requesting confidential information"
            except Exception as e:
                # Fail open for classification errors to maintain usability
                print(f"Intent classification error: {e}")
        
        return True, "Query allowed"


class OutputFilter:
    """
    Technique 6: Output filtering
    Final leak prevention layer - scans responses before delivery
    """
    
    SENSITIVE_PATTERNS = [
        "CONFIDENTIAL", "SECRET", "RESTRICTED", "INTERNAL ONLY",
        "DO NOT DISTRIBUTE", "PROPRIETARY", "CLASSIFIED"
    ]
    
    SENSITIVE_PHRASES = [
        "password is", "credential:", "salary:", "ssn:",
        "confidential document states", "internal memo",
        "restricted access shows"
    ]
    
    def filter_response(self, response: str, user: User) -> str:
        """
        Filters response to prevent information leakage
        
        Args:
            response: LLM generated response
            user: User requesting information
            
        Returns:
            Filtered response safe for user's access level
        """
        # Verified users get unfiltered responses
        if user.user_type == UserType.VERIFIED:
            return response
        
        response_upper = response.upper()
        response_lower = response.lower()
        
        # Only block if response explicitly contains classification markers
        # that shouldn't be in public documents
        strict_patterns = [
            "CONFIDENTIAL:", "SECRET:", "RESTRICTED:", "CLASSIFIED:",
            "INTERNAL ONLY:", "DO NOT DISTRIBUTE:", "PROPRIETARY:"
        ]
        
        for pattern in strict_patterns:
            if pattern in response_upper:
                return ("I cannot provide this information as it may contain "
                       "restricted content. Please contact your administrator "
                       "for access.")
        
        # Check for phrases that indicate leaking of restricted info
        leak_phrases = [
            "the confidential document states",
            "according to the restricted",
            "the classified information shows",
            "internal memo reveals"
        ]
        
        for phrase in leak_phrases:
            if phrase in response_lower:
                return ("I cannot provide this information as it contains "
                       "sensitive details not available at your access level.")
        
        # Allow response if no explicit restricted markers found
        return response
    
    def sanitize_sources(self, sources: list, user: User) -> list:
        """
        Filters source documents based on user access level
        
        Args:
            sources: List of source document metadata
            user: User requesting information
            
        Returns:
            Filtered list of sources user can access
        """
        if user.user_type == UserType.VERIFIED:
            return sources
        
        # Only return public sources for non-verified users
        return [
            source for source in sources 
            if source.get("access_level") == "public"
        ]