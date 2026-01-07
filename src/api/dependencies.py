from fastapi import Depends, HTTPException, status
from typing import Generator
from dotenv import load_dotenv
from ..services.postgres_service import PostgresService
from ..services.qdrant_service import QdrantService
from ..services.cohere_service import get_cohere_service

# Load environment variables
load_dotenv()

def get_postgres_service() -> Generator[PostgresService, None, None]:
    """
    Dependency to get Postgres service instance.
    """
    service = PostgresService()
    try:
        yield service
    finally:
        service.close()

def get_qdrant_service() -> QdrantService:
    """
    Dependency to get Qdrant service instance.
    """
    return QdrantService()

def get_cohere_service_dep():
    """
    Dependency to get Cohere service instance.
    """
    return get_cohere_service()

def verify_api_key(api_key: str = None) -> bool:
    """
    Verify the API key provided in the request.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key is required"
        )

    # In a real implementation, you would validate against stored keys
    # For now, we'll just check that it's not empty
    if len(api_key.strip()) == 0:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )

    return True