from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class ResponseBase(BaseModel):
    query_id: str
    content: str
    confidence: Optional[float] = None
    sources: Optional[List[str]] = []
    processing_time: Optional[float] = None


class ResponseCreate(ResponseBase):
    pass


class ResponseUpdate(BaseModel):
    content: Optional[str] = None
    confidence: Optional[float] = None
    sources: Optional[List[str]] = None
    processing_time: Optional[float] = None


class Response(ResponseBase):
    id: str
    created_at: datetime

    class Config:
        from_attributes = True