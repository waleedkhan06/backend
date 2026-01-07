import os
import pydantic
from typing import List, Optional, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import PointStruct
from dotenv import load_dotenv

load_dotenv()

class QdrantService:
    def __init__(self):
        self.api_key = os.getenv("QDRANT_API_KEY")
        self.cluster_endpoint = os.getenv("QDRANT_CLUSTER_ENDPOINT")

        if not self.api_key or not self.cluster_endpoint:
            raise ValueError("QDRANT_API_KEY and QDRANT_CLUSTER_ENDPOINT environment variables must be set")

        self.client = QdrantClient(
            url=self.cluster_endpoint,
            api_key=self.api_key,
            prefer_grpc=False,  # Using REST API
            timeout=30  # Add timeout for operations
        )

        # Default collection name for content chunks
        self.collection_name = "content_chunks"

    def create_collection(self, vector_size: int = 1024, distance: str = "Cosine"):
        """
        Create a collection for storing content chunk embeddings.
        """
        try:
            # Check if collection already exists
            self.client.get_collection(self.collection_name)
            print(f"Collection {self.collection_name} already exists")
        except Exception as e:
            # Check if it's the specific pydantic parsing error we expect
            error_str = str(e).lower()
            if ("validation" in error_str or "parsing" in error_str or
                "parse_as_type" in error_str or "obj.result" in error_str):
                # This is likely the response parsing issue, collection likely exists
                print(f"Qdrant response parsing issue (collection likely exists): {e}")
            elif "not found" in error_str or "not_found" in error_str:
                # Collection doesn't exist, so create it
                try:
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=vector_size,
                            distance=models.Distance[distance.upper()]
                        )
                    )
                    print(f"Created collection {self.collection_name}")
                except Exception as create_error:
                    # Check if it's the parsing error again
                    create_error_str = str(create_error).lower()
                    if ("validation" in create_error_str or "parsing" in create_error_str or
                        "parse_as_type" in create_error_str or "obj.result" in create_error_str):
                        print(f"Qdrant response parsing issue during creation (likely succeeded): {create_error}")
                    elif "already exists" in create_error_str or "already_exists" in create_error_str:
                        print(f"Collection {self.collection_name} already exists (race condition handled)")
                    else:
                        raise create_error
            else:
                # Re-raise if it's a different error (like connection issues)
                raise e

        # Create index for book_id field to enable filtering
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="book_id",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            print("Created index for 'book_id' field")
        except Exception as e:
            # Index might already exist, that's OK
            error_str = str(e).lower()
            if "already exists" in error_str or "already_exists" in error_str:
                print("Index for 'book_id' field already exists")
            else:
                print(f"Warning: Could not create index for 'book_id' field: {e}")

    def upsert_vectors(self, vectors: List[List[float]], payloads: List[Dict[str, Any]], ids: List[str]):
        """
        Upsert vectors with their payloads to the collection.
        """
        points = [
            PointStruct(
                id=idx,
                vector=vector,
                payload=payload
            ) for idx, vector, payload in zip(ids, vectors, payloads)
        ]

        try:
            # Use a more basic approach to avoid response parsing issues
            # Just make the upsert call and ignore specific response parsing errors
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
        except Exception as e:
            # Check if it's the specific pydantic parsing error we expect
            error_str = str(e).lower()
            if ("validation" in error_str or "parsing" in error_str or
                "parse_as_type" in error_str or "obj.result" in error_str):
                # This is likely the response parsing issue, but upsert may have succeeded
                print(f"Qdrant response parsing issue (upsert may have succeeded): {e}")
            else:
                # This is a different error that should be raised
                print(f"Error during upsert: {e}")
                raise

    def search(self, query_vector: List[float], top_k: int = 5, filters: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in the collection.
        """
        # Convert filters to Qdrant filter format if provided
        qdrant_filters = None
        if filters:
            filter_conditions = []
            for key, value in filters.items():
                filter_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value)
                    )
                )
            if filter_conditions:
                qdrant_filters = models.Filter(must=filter_conditions)

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filters
        )

        # Format results to return payload and similarity score
        formatted_results = []
        for result in results:
            formatted_results.append({
                "id": result.id,
                "payload": result.payload,
                "similarity_score": result.score
            })

        return formatted_results

    def delete_collection(self):
        """
        Delete the collection (useful for testing/resetting).
        """
        self.client.delete_collection(self.collection_name)

    def count_points(self) -> int:
        """
        Count the number of points in the collection.
        """
        count_result = self.client.count(
            collection_name=self.collection_name
        )
        return count_result.count