import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
from ..services.embedding_service import get_rag_service
from ..services.qdrant_service import QdrantService
from ..utils.logger import get_logger
import time

# Set up structured logging
logger = get_logger("rag_pipeline")

# Import configuration
try:
    from ...config.tuning_config import RAG_CONFIG
except ImportError:
    # Fallback configuration if config module is not available
    RAG_CONFIG = {
        "default_top_k": 25,
        "max_top_k": 30,
        "min_top_k": 1,
        "default_chunk_size": 512,
        "min_chunk_size": 256,
        "max_chunk_size": 2048,
        "default_overlap": 200,
        "max_overlap_ratio": 0.5,
        "timeout_seconds": 30,
        "max_retries": 3,
        "rate_limit_requests": 100,
        "rate_limit_window": 60,
        "min_confidence_score": 0.3,
        "context_similarity_threshold": 0.1,
    }

class RAGPipeline:
    def __init__(self, embedding_service=None, qdrant_service=None,
                 top_k=None, chunk_size=None, overlap=None):
        self.embedding_service = embedding_service or get_rag_service()
        self.qdrant_service = qdrant_service or QdrantService()

        # Set configuration values
        self.top_k = top_k or RAG_CONFIG["default_top_k"]
        self.chunk_size = chunk_size or RAG_CONFIG["default_chunk_size"]
        self.overlap = overlap or RAG_CONFIG["default_overlap"]

    def query(self, query_text: str, book_id: str, top_k: int = None) -> Dict[str, Any]:
        """
        Execute the full RAG pipeline: embed query → Qdrant search → build context → Cohere generation.
        """
        # Use instance's default top_k if not provided
        if top_k is None:
            top_k = self.top_k

        start_time = time.time()

        try:
            # Step 1: Embed the query with query prefix for retrieval
            query_embedding = self.embedding_service.embed_single(query_text, is_query=True)

            # Step 2: Search in Qdrant for relevant chunks
            search_results = self.qdrant_service.search(
                query_vector=query_embedding,
                top_k=top_k,
                filters={"book_id": book_id} if book_id else None
            )

            if not search_results:
                # No relevant results found
                logger.warning(f"No relevant results found for query: {query_text}")
                response_content = "I couldn't find relevant information in the provided content to answer your question."
                confidence = 0.0
                sources = []
            else:
                # Log retrieval details for debugging
                logger.info(f"Retrieved {len(search_results)} results for query: {query_text}")

                # Step 3: Build context from search results
                context_parts = []
                sources = []
                for i, result in enumerate(search_results):
                    payload = result["payload"]
                    chunk_content = payload.get("content", "") if "content" in payload else payload.get("text", "")
                    context_parts.append(chunk_content)

                    sources.append({
                        "chunk_id": result["id"],
                        "content": chunk_content[:200] + "..." if len(chunk_content) > 200 else chunk_content,
                        "similarity_score": result["similarity_score"],
                        "metadata": payload
                    })

                    # Log each retrieved chunk with its similarity score for debugging
                    logger.debug(f"Chunk {i+1}/{len(search_results)} - Score: {result['similarity_score']:.4f} - Content: {chunk_content[:150]}...")

                context = "\n\n".join(context_parts)

                # Log context details for debugging
                logger.info(f"Built context with {len(context_parts)} chunks, total length: {len(context)} characters")
                logger.debug(f"Full context sent to model (first 500 chars): {context[:500]}...")

                # Step 4: Generate response using model with context, with error handling
                try:
                    response_content = self.embedding_service.generate_with_context(
                        context=context,
                        query=query_text
                    )
                    logger.info(f"Generated response successfully for query: {query_text[:50]}...")
                except Exception as gen_error:
                    logger.error(f"Error generating response with AI model: {str(gen_error)}")
                    # Provide a fallback response based on the retrieved context
                    if context_parts:
                        # If we have context but model failed, return the context with a note
                        response_content = f"I found relevant information in the textbook but encountered an issue generating a response. Here's what I found:\n\n{context[:500]}..."
                    else:
                        response_content = "I found relevant information in the textbook but encountered an issue generating a detailed response. The system may be experiencing temporary issues."

                # Calculate confidence based on similarity scores
                avg_similarity = sum(r["similarity_score"] for r in search_results) / len(search_results)
                confidence = min(avg_similarity, 1.0)  # Ensure confidence is between 0 and 1

            processing_time = time.time() - start_time

            # Log performance metrics
            logger.info(f"Query processed in {processing_time:.2f} seconds")
            if processing_time > 5.0:
                logger.warning(f"Query took {processing_time:.2f} seconds, exceeding 5s target")

            return {
                "answer": response_content,
                "sources": sources,
                "confidence": confidence,
                "processing_time": processing_time,
                "query_text": query_text,
                "book_id": book_id
            }
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error in RAG pipeline: {str(e)}, processing time: {processing_time:.2f}s")
            # Return a graceful error response instead of raising
            return {
                "answer": "I'm sorry, I encountered an error processing your request. The system may be temporarily unavailable. Please try again later.",
                "sources": [],
                "confidence": 0.0,
                "processing_time": processing_time,
                "query_text": query_text,
                "book_id": book_id
            }

    def query_with_selected_text(self, query_text: str, selected_text: str, book_id: str) -> Dict[str, Any]:
        """
        Query with user-provided selected text as context.
        """
        start_time = time.time()

        try:
            # Use the selected text directly as context
            context = selected_text

            # Generate response using model with the selected text as context, with error handling
            try:
                response_content = self.embedding_service.generate_with_context(
                    context=context,
                    query=query_text
                )
            except Exception as gen_error:
                logger.error(f"Error generating response with AI model for selected text: {str(gen_error)}")
                # Provide a fallback response
                response_content = f"I found the selected text but encountered an issue generating a response. Here's the selected text:\n\n{context[:500]}..."

            processing_time = time.time() - start_time

            # Log performance metrics
            logger.info(f"Selected-text query processed in {processing_time:.2f} seconds")
            if processing_time > 5.0:
                logger.warning(f"Selected-text query took {processing_time:.2f} seconds, exceeding 5s target")

            # For this endpoint, we're using the selected text as context
            sources = [{
                "context_type": "selected_text",
                "content": context[:200] + "..." if len(context) > 200 else context,
                "original_text_length": len(context)
            }]

            return {
                "answer": response_content,
                "sources": sources,
                "confidence": 0.8,  # Default confidence for selected text queries
                "processing_time": processing_time,
                "query_text": query_text,
                "selected_text": selected_text,
                "book_id": book_id
            }
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error in selected-text RAG pipeline: {str(e)}, processing time: {processing_time:.2f}s")
            # Return a graceful error response instead of raising
            return {
                "answer": "I'm sorry, I encountered an error processing your request. The system may be temporarily unavailable. Please try again later.",
                "sources": [],
                "confidence": 0.0,
                "processing_time": processing_time,
                "query_text": query_text,
                "selected_text": selected_text,
                "book_id": book_id
            }

    def ingest_content(self, book_id: str, title: str, author: str, content: str,
                      chunk_size: int = None, chunk_overlap: int = None) -> Dict[str, Any]:
        """
        Ingest content into the RAG system: chunk → embed → store in Qdrant → store metadata in Postgres.
        """
        from ..utils.chunker import create_chunker

        # Use instance defaults if not provided
        if chunk_size is None:
            chunk_size = self.chunk_size
        if chunk_overlap is None:
            chunk_overlap = self.overlap

        start_time = time.time()

        try:
            # Initialize chunker with markdown splitter enabled by default for better structure preservation
            chunker = create_chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap, use_markdown_splitter=True)


            # Chunk the content
            chunks_with_metadata = chunker.chunk_with_metadata(content, book_id)

            # Process each chunk
            chunk_ids = []
            chunk_payloads = []
            chunk_texts = []

            for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
                chunk_id = f"{book_id}_chunk_{i}"

                # Add to lists for batch processing
                chunk_ids.append(chunk_id)
                chunk_texts.append(chunk_text)
                chunk_payloads.append({
                    "book_id": book_id,
                    "chunk_index": i,
                    "chunk_size": len(chunk_text),
                    "total_chunks": metadata["total_chunks"],
                    "content": chunk_text  # Include content for retrieval
                })

            # Generate embeddings using local model (for document chunks, no query prefix needed)
            if chunk_texts:
                embeddings = self.embedding_service.embed(chunk_texts)

                # Ensure collection exists and upsert to Qdrant with 384 dimensions for all-MiniLM-L6-v2 model
                self.qdrant_service.create_collection(vector_size=384)
                self.qdrant_service.upsert_vectors(embeddings, chunk_payloads, chunk_ids)


            processing_time = time.time() - start_time

            # Log performance metrics
            logger.info(f"Content ingestion completed in {processing_time:.2f} seconds for {len(chunks_with_metadata)} chunks")
            if processing_time > 60.0:  # Warning if ingestion takes more than 60 seconds
                logger.warning(f"Content ingestion took {processing_time:.2f} seconds, which is quite long")

            return {
                "book_id": book_id,
                "title": title,
                "author": author,
                "chunks_created": len(chunks_with_metadata),
                "processing_time": processing_time,
                "status": "completed"
            }
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error in content ingestion: {str(e)}, processing time: {processing_time:.2f}s")
            raise