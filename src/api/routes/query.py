import uuid
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Request, Depends
from ...models.query import QueryCreate
from ...models.response import ResponseCreate
from ...services.qdrant_service import QdrantService
from ...services.embedding_service import get_rag_service
from ...utils.validators import QueryRequest, SelectedQueryRequest
from ...utils.chunker import create_chunker
import time
from collections import defaultdict

# Simple rate limiting implementation
request_counts = defaultdict(list)

def check_rate_limit(client_id: str, max_requests: int = 100, window_seconds: int = 60) -> bool:
    """
    Simple rate limiting: max_requests per window_seconds.
    """
    now = time.time()
    # Remove old requests outside the window
    request_counts[client_id] = [req_time for req_time in request_counts[client_id]
                                 if now - req_time < window_seconds]

    # Check if we're under the limit
    if len(request_counts[client_id]) < max_requests:
        request_counts[client_id].append(now)
        return True

    return False

router = APIRouter()

@router.post("/query")
async def query_book(request: QueryRequest,
                    qdrant_service: QdrantService = Depends(lambda: QdrantService())):
    """
    Query the book content and get a response based on the context.
    """
    # Simple rate limiting using client IP
    client_id = "default_client"  # In real implementation, use actual client IP
    if not check_rate_limit(client_id):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later."
        )

    try:
        # Initialize embedding service
        embedding_service = get_rag_service()

        # Create query record (no longer storing in PostgreSQL)
        query_id = str(uuid.uuid4())

        start_time = datetime.now()

        # Simple timeout using a timeout mechanism (not using signal in web app)
        import time
        from threading import Timer

        # Track start time
        start_operation = time.time()
        timeout_duration = 30  # 30 seconds timeout

        # Embed the query with query prefix for retrieval
        query_embedding = embedding_service.embed_single(request.query, is_query=True)

        # Check if timeout occurred during embedding
        if time.time() - start_operation > timeout_duration:
            raise TimeoutError("Query processing timed out")

        # Prepare filters for Qdrant search
        filters = {}
        # Use provided book_id or default to "001-ai-robotics-textbook"
        book_id_to_use = request.book_id if request.book_id else "001-ai-robotics-textbook"
        filters["book_id"] = book_id_to_use

        # Search in Qdrant for relevant chunks with increased top_k for better retrieval
        search_results = qdrant_service.search(
            query_vector=query_embedding,
            top_k=20,  # Increased from 10 to 20 for better retrieval of relevant content
            filters=filters
        )

        if not search_results:
            # No relevant results found - still try to provide a helpful response
            response_content = f"I couldn't find specific information about '{request.query}' in the book, but I'll provide what I can based on general knowledge."
            confidence = 0.3  # Lower confidence but still provide some response
            sources = []
        else:
            # Build context from search results
            context_parts = []
            sources = []
            for result in search_results:
                payload = result["payload"]
                chunk_content = payload.get("content", "") if "content" in payload else payload.get("text", "")
                context_parts.append(chunk_content)

                sources.append({
                    "chunk_id": result["id"],
                    "similarity_score": result["similarity_score"],
                    "content_preview": chunk_content[:200] + "..." if len(chunk_content) > 200 else chunk_content
                })

            context = "\n\n".join(context_parts)

            # Log retrieved chunks for debugging with similarity scores
            print(f"Retrieved {len(context_parts)} context chunks for query: {request.query}")
            for i, (result, chunk) in enumerate(zip(search_results, context_parts)):
                similarity_score = result["similarity_score"]
                print(f"Chunk {i+1} (score: {similarity_score:.4f}): {chunk[:150]}...")  # Log similarity score and more content

            # Generate response using OpenRouter
            response_content = embedding_service.generate_with_context(
                context=context,
                query=request.query
            )

            # Calculate confidence based on similarity scores
            avg_similarity = sum(r["similarity_score"] for r in search_results) / len(search_results)
            confidence = min(avg_similarity, 1.0)  # Ensure confidence is between 0 and 1

        processing_time = (datetime.now() - start_time).total_seconds()

        # Create response record (no longer storing in PostgreSQL)
        response_id = str(uuid.uuid4())

        return {
            "response_id": response_id,
            "query": request.query,
            "answer": response_content,
            "sources": sources,
            "confidence": confidence,
            "processing_time": processing_time
        }

    except TimeoutError:
        raise HTTPException(status_code=408, detail="Request timed out")
    except Exception as e:
        # Log the error for debugging
        print(f"Error processing query '{request.query}': {str(e)}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")

        # Return a graceful error response instead of raising an exception
        return {
            "response_id": str(uuid.uuid4()),
            "query": request.query,
            "answer": "I found relevant information but encountered a temporary issue generating a response.",
            "sources": [{"chunk_id": "error", "similarity_score": 0.0, "content_preview": "Error occurred during processing"}],
            "confidence": 0.0,
            "processing_time": 0.0,
            "error": True
        }


@router.post("/selected-query")
async def query_with_selected_text(request: SelectedQueryRequest,
                                 qdrant_service: QdrantService = Depends(lambda: QdrantService())):
    """
    Query with user-provided selected text as context.
    """
    # Simple rate limiting using client IP
    client_id = "default_client"  # In real implementation, use actual client IP
    if not check_rate_limit(client_id):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later."
        )

    try:
        # Initialize embedding service
        embedding_service = get_rag_service()

        # Create query record (no longer storing in PostgreSQL)
        query_id = str(uuid.uuid4())

        start_time = datetime.now()

        # Simple timeout using a timeout mechanism (not using signal in web app)
        import time

        # Track start time
        start_operation = time.time()
        timeout_duration = 30  # 30 seconds timeout

        # Use the selected text directly as context
        context = request.selected_text

        # Log the selected text context for debugging
        print(f"Using selected text as context for query: {request.query}")
        print(f"Context preview: {context[:100]}...")  # Log first 100 chars of context

        # Generate response using OpenRouter with the selected text as context
        response_content = embedding_service.generate_with_context(
            context=context,
            query=request.query
        )

        # Check if timeout occurred during generation
        if time.time() - start_operation > timeout_duration:
            raise TimeoutError("Query processing timed out")

        processing_time = (datetime.now() - start_time).total_seconds()

        # For this endpoint, we're using the selected text as context, so sources will be different
        sources = [{
            "context_type": "selected_text",
            "content_preview": context[:200] + "..." if len(context) > 200 else context
        }]

        # Create response record (no longer storing in PostgreSQL)
        response_id = str(uuid.uuid4())

        return {
            "response_id": response_id,
            "query": request.query,
            "selected_text": request.selected_text,
            "answer": response_content,
            "context_used": context,
            "sources": sources,
            "confidence": 0.8,
            "processing_time": processing_time
        }

    except TimeoutError:
        raise HTTPException(status_code=408, detail="Request timed out")
    except Exception as e:
        # Log the error for debugging
        print(f"Error processing selected query '{request.query}': {str(e)}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")

        # Return a graceful error response instead of raising an exception
        return {
            "response_id": str(uuid.uuid4()),
            "query": request.query,
            "selected_text": request.selected_text,
            "answer": "I found relevant information but encountered a temporary issue generating a response.",
            "context_used": "",
            "sources": [{"chunk_id": "error", "similarity_score": 0.0, "content_preview": "Error occurred during processing"}],
            "confidence": 0.0,
            "processing_time": 0.0,
            "error": True
        }


@router.get("/health")
async def query_health_check():
    """
    Health check for the query service.
    """
    return {"status": "healthy", "service": "Query API"}