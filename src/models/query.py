from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class QueryBase(BaseModel):
    content: str
    book_id: str
    selected_text: Optional[str] = None
    metadata: Optional[dict] = None


class QueryCreate(QueryBase):
    pass


class QueryUpdate(BaseModel):
    content: Optional[str] = None
    selected_text: Optional[str] = None
    metadata: Optional[dict] = None


class Query(QueryBase):
    id: str
    created_at: datetime

    class Config:
        from_attributes = True