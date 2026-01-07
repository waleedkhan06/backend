from typing import Optional
from pydantic import BaseModel, Field, validator
import re


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    book_id: Optional[str] = Field(default="001-ai-robotics-textbook", max_length=255)
    max_results: int = Field(default=5, ge=1, le=20)

    @validator('query')
    def validate_query(cls, v):
        if not v or not v.strip():
            raise ValueError('Query cannot be empty')
        return v.strip()

    @validator('book_id')
    def validate_book_id(cls, v):
        # Only validate if book_id is provided (not None)
        if v is not None:
            if not v or not v.strip():
                raise ValueError('Book ID cannot be empty')
            return v.strip()
        return v


class SelectedQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    selected_text: str = Field(..., min_length=1, max_length=5000)
    book_id: str = Field(..., min_length=1, max_length=255)

    @validator('query')
    def validate_query(cls, v):
        if not v or not v.strip():
            raise ValueError('Query cannot be empty')
        return v.strip()

    @validator('selected_text')
    def validate_selected_text(cls, v):
        if not v or not v.strip():
            raise ValueError('Selected text cannot be empty')
        return v.strip()

    @validator('book_id')
    def validate_book_id(cls, v):
        if not v or not v.strip():
            raise ValueError('Book ID cannot be empty')
        return v.strip()


class IngestRequest(BaseModel):
    book_title: str = Field(..., min_length=1, max_length=500)
    author: str = Field(..., min_length=1, max_length=250)
    book_content: str = Field(..., min_length=1)
    chunk_size: int = Field(default=512, ge=256, le=2048)

    @validator('book_title')
    def validate_title(cls, v):
        if not v or not v.strip():
            raise ValueError('Book title cannot be empty')
        return v.strip()

    @validator('author')
    def validate_author(cls, v):
        if not v or not v.strip():
            raise ValueError('Author cannot be empty')
        return v.strip()

    @validator('book_content')
    def validate_content(cls, v):
        if not v or len(v.strip()) < 10:  # Require at least 10 characters
            raise ValueError('Book content is too short')
        return v


class APIKeyValidator:
    @staticmethod
    def validate_api_key(api_key: Optional[str]) -> bool:
        """
        Validate the API key format.
        In a real implementation, this would check against stored keys.
        """
        if not api_key:
            return False
        # Basic validation: API key should be non-empty
        return len(api_key.strip()) > 0


def validate_book_content(content: str) -> bool:
    """
    Validate book content for basic requirements.
    """
    if not content or len(content.strip()) < 10:
        return False
    return True


def validate_query_text(query: str) -> bool:
    """
    Validate query text for basic requirements.
    """
    if not query or len(query.strip()) < 1:
        return False
    if len(query) > 2000:
        return False
    return True


def validate_selected_text(text: str) -> bool:
    """
    Validate selected text for basic requirements.
    """
    if not text or len(text.strip()) < 1:
        return False
    if len(text) > 5000:
        return False
    return True