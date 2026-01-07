from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class BookContentBase(BaseModel):
    title: str
    author: str
    content: Optional[str] = None
    pages: Optional[int] = None


class BookContentCreate(BookContentBase):
    pass


class BookContentUpdate(BaseModel):
    title: Optional[str] = None
    author: Optional[str] = None
    content: Optional[str] = None
    pages: Optional[int] = None


class BookContent(BookContentBase):
    id: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True