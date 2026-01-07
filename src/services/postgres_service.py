import os
import psycopg2
from psycopg2.extras import RealDictCursor
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv
from datetime import datetime
import json

load_dotenv()

class PostgresService:
    def __init__(self):
        self.connection_string = os.getenv("NEON_DATABASE_URL")
        if not self.connection_string:
            raise ValueError("NEON_DATABASE_URL environment variable is not set")

        self.connection = None
        self.connect()
        self.ensure_tables()  # Create tables if they don't exist

    def connect(self):
        """Establish connection to the database."""
        try:
            self.connection = psycopg2.connect(
                self.connection_string,
                cursor_factory=RealDictCursor
            )
            print("Connected to Neon Postgres database successfully")
        except Exception as e:
            print(f"Error connecting to database: {e}")
            raise

    def ensure_tables(self):
        """Create necessary tables if they don't exist."""
        with self.connection.cursor() as cursor:
            # Create books table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS books (
                    id VARCHAR(255) PRIMARY KEY,
                    title VARCHAR(500) NOT NULL,
                    author VARCHAR(250) NOT NULL,
                    content TEXT,
                    pages INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create content_chunks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS content_chunks (
                    id VARCHAR(255) PRIMARY KEY,
                    book_id VARCHAR(255) REFERENCES books(id),
                    content TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create queries table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS queries (
                    id VARCHAR(255) PRIMARY KEY,
                    content TEXT NOT NULL,
                    book_id VARCHAR(255) REFERENCES books(id),
                    selected_text TEXT,
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create responses table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS responses (
                    id VARCHAR(255) PRIMARY KEY,
                    query_id VARCHAR(255) REFERENCES queries(id),
                    content TEXT NOT NULL,
                    confidence FLOAT,
                    sources JSONB,
                    processing_time FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            self.connection.commit()
            print("Database tables created/verified successfully")

    def insert_book(self, book_id: str, title: str, author: str, content: Optional[str] = None, pages: Optional[int] = None) -> bool:
        """Insert a new book record."""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO books (id, title, author, content, pages, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """, (book_id, title, author, content, pages))
                self.connection.commit()
                return True
        except Exception as e:
            print(f"Error inserting book: {e}")
            self.connection.rollback()
            return False

    def insert_content_chunk(self, chunk_id: str, book_id: str, content: str, chunk_index: int, metadata: Optional[Dict] = None) -> bool:
        """Insert a new content chunk record."""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO content_chunks (id, book_id, content, chunk_index, metadata, created_at)
                    VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                """, (chunk_id, book_id, content, chunk_index, json.dumps(metadata) if metadata else None))
                self.connection.commit()
                return True
        except Exception as e:
            print(f"Error inserting content chunk: {e}")
            self.connection.rollback()
            return False

    def insert_query(self, query_id: str, content: str, book_id: str, selected_text: Optional[str] = None, metadata: Optional[Dict] = None) -> bool:
        """Insert a new query record."""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO queries (id, content, book_id, selected_text, metadata, created_at)
                    VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                """, (query_id, content, book_id, selected_text, json.dumps(metadata) if metadata else None))
                self.connection.commit()
                return True
        except Exception as e:
            print(f"Error inserting query: {e}")
            self.connection.rollback()
            return False

    def insert_response(self, response_id: str, query_id: str, content: str, confidence: Optional[float] = None,
                      sources: Optional[List[str]] = None, processing_time: Optional[float] = None) -> bool:
        """Insert a new response record."""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO responses (id, query_id, content, confidence, sources, processing_time, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                """, (response_id, query_id, content, confidence, json.dumps(sources) if sources else None, processing_time))
                self.connection.commit()
                return True
        except Exception as e:
            print(f"Error inserting response: {e}")
            self.connection.rollback()
            return False

    def get_book(self, book_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a book by ID."""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT * FROM books WHERE id = %s", (book_id,))
                result = cursor.fetchone()
                return dict(result) if result else None
        except Exception as e:
            print(f"Error getting book: {e}")
            return None

    def get_content_chunks_by_book(self, book_id: str) -> List[Dict[str, Any]]:
        """Retrieve all content chunks for a book."""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT * FROM content_chunks WHERE book_id = %s ORDER BY chunk_index", (book_id,))
                results = cursor.fetchall()
                return [dict(row) for row in results]
        except Exception as e:
            print(f"Error getting content chunks: {e}")
            return []

    def close(self):
        """Close the database connection."""
        if self.connection:
            self.connection.close()
            print("Database connection closed")