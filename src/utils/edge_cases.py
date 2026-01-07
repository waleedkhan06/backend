from typing import List, Dict, Any, Optional
import logging
from ..utils.logger import get_logger

logger = get_logger("edge_cases")

def handle_empty_query(query: str) -> Optional[Dict[str, Any]]:
    """
    Handle cases where the query is empty or contains only whitespace.
    """
    if not query or not query.strip():
        logger.warning("Empty query received", query=query)
        return {
            "answer": "Please provide a question to answer.",
            "sources": [],
            "confidence": 0.0,
            "processing_time": 0.0
        }
    return None

def handle_very_long_query(query: str, max_length: int = 2000) -> Optional[Dict[str, Any]]:
    """
    Handle cases where the query is very long.
    """
    if len(query) > max_length:
        logger.warning("Very long query received, truncating",
                      query_length=len(query), max_length=max_length)
        return {
            "answer": "The question is too long. Please provide a shorter question.",
            "sources": [],
            "confidence": 0.0,
            "processing_time": 0.0
        }
    return None

def handle_no_search_results(results: List[Dict[str, Any]], query: str) -> Optional[Dict[str, Any]]:
    """
    Handle cases where no search results are found.
    """
    if not results:
        logger.info("No search results found for query", query=query)
        return {
            "answer": "I couldn't find relevant information in the provided content to answer your question.",
            "sources": [],
            "confidence": 0.0,
            "processing_time": 0.0
        }
    return None

def handle_low_confidence_response(confidence: float, threshold: float = 0.3) -> Optional[str]:
    """
    Handle cases where the response confidence is low.
    """
    if confidence < threshold:
        return "The confidence in this answer is low, so please verify the information."
    return None

def validate_book_id(book_id: str) -> bool:
    """
    Validate the book ID format.
    """
    if not book_id or not book_id.strip():
        logger.warning("Invalid book ID provided", book_id=book_id)
        return False
    return True

def handle_api_rate_limit_exceeded() -> Dict[str, Any]:
    """
    Handle cases where API rate limits are exceeded.
    """
    logger.warning("API rate limit exceeded")
    return {
        "error": "Rate limit exceeded. Please try again later.",
        "status_code": 429
    }

def handle_cohere_service_error(error: Exception) -> Dict[str, Any]:
    """
    Handle errors from Cohere service.
    """
    logger.error("Error from Cohere service", error=str(error))
    return {
        "answer": "There was an issue processing your request. Please try again later.",
        "sources": [],
        "confidence": 0.0,
        "processing_time": 0.0
    }

def handle_qdrant_service_error(error: Exception) -> Dict[str, Any]:
    """
    Handle errors from Qdrant service.
    """
    logger.error("Error from Qdrant service", error=str(error))
    return {
        "answer": "There was an issue searching the knowledge base. Please try again later.",
        "sources": [],
        "confidence": 0.0,
        "processing_time": 0.0
    }

def handle_postgres_service_error(error: Exception) -> Dict[str, Any]:
    """
    Handle errors from Postgres service.
    """
    logger.error("Error from Postgres service", error=str(error))
    return {
        "answer": "There was an issue with the database. Please try again later.",
        "sources": [],
        "confidence": 0.0,
        "processing_time": 0.0
    }

def handle_timeout_error(error: Exception) -> Dict[str, Any]:
    """
    Handle timeout errors.
    """
    logger.warning("Request timed out", error=str(error))
    return {
        "answer": "The request took too long to process. Please try again with a simpler question.",
        "sources": [],
        "confidence": 0.0,
        "processing_time": 0.0
    }

def sanitize_input(text: str) -> str:
    """
    Sanitize input text to prevent injection or other issues.
    """
    if not text:
        return ""

    # Remove null bytes and other potentially problematic characters
    sanitized = text.replace('\x00', '').strip()
    return sanitized