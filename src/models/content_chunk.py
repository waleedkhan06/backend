from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class ContentChunkBase(BaseModel):
    book_id: str
    content: str
    chunk_index: int
    metadata: Optional[dict] = None


class ContentChunkCreate(ContentChunkBase):
    pass


class ContentChunkUpdate(BaseModel):
    content: Optional[str] = None
    chunk_index: Optional[int] = None
    metadata: Optional[dict] = None
    embedding_vector: Optional[List[float]] = None


class ContentChunk(ContentChunkBase):
    id: str
    embedding_vector: Optional[List[float]] = None
    created_at: datetime

    class Config:
        from_attributes = True