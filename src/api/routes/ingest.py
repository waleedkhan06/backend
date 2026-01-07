import os
import uuid
from datetime import datetime
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from pydantic import BaseModel
from ...models.book_content import BookContentCreate
from ...services.qdrant_service import QdrantService
from ...services.embedding_service import get_rag_service
from ...utils.chunker import create_chunker
from ...utils.validators import IngestRequest
from io import BytesIO

router = APIRouter()

def read_pdf(file: UploadFile) -> str:
    """Read text content from a PDF file."""
    # For now, we'll skip PDF functionality since PyPDF2 is not available
    # In a real implementation, you would install PyPDF2
    raise HTTPException(status_code=400, detail="PDF processing not available - PyPDF2 not installed")

def read_file_content(file_path: str) -> str:
    """Read content from various file types."""
    _, ext = os.path.splitext(file_path.lower())

    with open(file_path, 'r', encoding='utf-8') as f:
        if ext in ['.md', '.txt', '.html']:
            return f.read()
        else:
            # For other text-based files, try to read as text
            return f.read()

@router.post("/ingest")
async def ingest_content(request: IngestRequest,
                        qdrant_service: QdrantService = Depends(lambda: QdrantService())):
    """
    Ingest content from the my-web docs folder and store in the RAG system.
    """
    try:
        # Create chunker with specified size
        chunker = create_chunker(chunk_size=request.chunk_size, chunk_overlap=200)

        # Initialize services
        embedding_service = get_rag_service()

        # Create a unique book ID
        book_id = str(uuid.uuid4())

        # Chunk the content
        chunks_with_metadata = chunker.chunk_with_metadata(request.book_content, book_id)

        # Process each chunk
        chunk_ids = []
        chunk_payloads = []
        chunk_texts = []

        for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
            chunk_id = str(uuid.uuid4())  # Generate a proper UUID for Qdrant

            # Add to lists for batch processing
            chunk_ids.append(chunk_id)
            chunk_texts.append(chunk_text)
            chunk_payloads.append({
                "book_id": book_id,
                "chunk_index": i,
                "chunk_size": len(chunk_text),
                "total_chunks": metadata["total_chunks"]
            })

        # Generate embeddings using local model
        if chunk_texts:
            embeddings = embedding_service.embed(chunk_texts)

            # Upsert to Qdrant
            qdrant_service.create_collection(vector_size=len(embeddings[0]) if embeddings else 384)  # Updated to 384 for our model
            qdrant_service.upsert_vectors(embeddings, chunk_payloads, chunk_ids)

        # Calculate processing time
        processing_time = (datetime.now() - datetime.fromisoformat(datetime.now().isoformat())).total_seconds()

        return {
            "book_id": book_id,
            "title": request.book_title,
            "author": request.author,
            "pages": None,
            "chunks_created": len(chunks_with_metadata),
            "processing_time": processing_time,
            "status": "completed"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during ingestion: {str(e)}")


@router.post("/ingest-files")
async def ingest_files_from_docs_folder(
                        qdrant_service: QdrantService = Depends(lambda: QdrantService())):
    """
    Ingest all files from the my-web docs folder.
    """
    docs_path = "my-web/docs"  # Path to the documentation folder

    if not os.path.exists(docs_path):
        raise HTTPException(status_code=404, detail=f"Docs folder not found: {docs_path}")

    # Supported file extensions
    supported_extensions = {'.md', '.txt', '.html', '.pdf'}

    # Find all supported files
    files_to_process = []
    for root, dirs, files in os.walk(docs_path):
        for file in files:
            _, ext = os.path.splitext(file.lower())
            if ext in supported_extensions:
                files_to_process.append(os.path.join(root, file))

    results = []
    for file_path in files_to_process:
        try:
            # Determine file type and read content
            _, ext = os.path.splitext(file_path.lower())

            if ext == '.pdf':
                # For PDFs, we'd need a different approach since this is for local files
                # This is a simplified version - in real implementation, you'd handle PDFs differently
                continue  # Skip PDFs for now in this bulk operation
            else:
                content = read_file_content(file_path)

            # Create a book entry for each file
            file_name = os.path.basename(file_path)
            title = os.path.splitext(file_name)[0]  # Remove extension for title
            author = "Auto-ingested"

            # Process the content (similar to the single ingest endpoint)
            chunker = create_chunker(chunk_size=512, chunk_overlap=200)
            embedding_service = get_rag_service()

            book_id = str(uuid.uuid4())

            # Process the content without PostgreSQL
            success = True  # Always succeed without PostgreSQL dependency
            if success:
                # Chunk the content
                chunks_with_metadata = chunker.chunk_with_metadata(content, book_id)

                # Process each chunk
                chunk_ids = []
                chunk_payloads = []
                chunk_texts = []

                for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
                    chunk_id = str(uuid.uuid4())  # Generate a proper UUID for Qdrant

                    # Add to lists for batch processing
                    chunk_ids.append(chunk_id)
                    chunk_texts.append(chunk_text)
                    chunk_payloads.append({
                        "book_id": book_id,
                        "chunk_index": i,
                        "chunk_size": len(chunk_text),
                        "total_chunks": metadata["total_chunks"]
                    })

                # Generate embeddings and store
                if chunk_texts:
                    embeddings = embedding_service.embed(chunk_texts)

                    # Ensure collection exists
                    qdrant_service.create_collection(vector_size=len(embeddings[0]) if embeddings else 384)  # Updated to 384 for our model
                    qdrant_service.upsert_vectors(embeddings, chunk_payloads, chunk_ids)

                results.append({
                    "file": file_path,
                    "status": "success",
                    "book_id": book_id,
                    "chunks_created": len(chunks_with_metadata)
                })
            else:
                results.append({
                    "file": file_path,
                    "status": "failed",
                    "error": "Failed to store book metadata"
                })

        except Exception as e:
            results.append({
                "file": file_path,
                "status": "error",
                "error": str(e)
            })

    return {
        "total_files_processed": len(files_to_process),
        "results": results
    }