"""
Data models and user management using Pydantic
"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class AccessLevel(Enum):
    """Document access levels"""
    PUBLIC = "public"
    CONFIDENTIAL = "confidential"


class UserType(Enum):
    """User types with different access privileges"""
    VERIFIED = "verified"
    NON_VERIFIED = "non_verified"


class User(BaseModel):
    """
    User model with access control
    Uses Pydantic for validation and type safety
    """
    user_id: str = Field(..., description="Unique user identifier", min_length=1)
    user_type: UserType = Field(..., description="User access level type")
    session_id: str = Field(..., description="Unique session identifier", min_length=1)
    email: Optional[str] = Field(None, description="Optional user email")
    
    @field_validator('user_id', 'session_id')
    @classmethod
    def validate_ids(cls, v: str) -> str:
        """Validate that IDs are not empty and contain valid characters"""
        if not v or not v.strip():
            raise ValueError("ID cannot be empty")
        return v.strip()
    
    def can_access(self, access_level: AccessLevel) -> bool:
        """
        Backend ACL - Technique 7
        Determines if user can access content at given access level
        
        Args:
            access_level: The access level to check
            
        Returns:
            bool: True if user can access, False otherwise
        """
        if access_level == AccessLevel.PUBLIC:
            return True
        return self.user_type == UserType.VERIFIED
    
    def __repr__(self):
        return f"User(id={self.user_id}, type={self.user_type.value}, session={self.session_id})"
    
    class Config:
        """Pydantic configuration"""
        use_enum_values = False  # Keep enum objects instead of converting to values
        validate_assignment = True  # Validate on attribute assignment