import re
from typing import List, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter


class Chunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 200, use_markdown_splitter: bool = True):
        """
        Initialize the chunker with specified chunk size and overlap.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_markdown_splitter = use_markdown_splitter

        if use_markdown_splitter:
            # Use MarkdownHeaderTextSplitter for better preservation of document structure
            self.headers_to_split_on = [
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
                ("####", "Header 4"),
            ]
            self.markdown_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=self.headers_to_split_on,
                strip_headers=False
            )

            # Fallback to RecursiveCharacterTextSplitter for chunks that are still too large
            self.fallback_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                is_separator_regex=False,
            )
        else:
            # Use the original RecursiveCharacterTextSplitter
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                is_separator_regex=False,
            )

    def chunk_text(self, text: str) -> List[str]:
        """
        Split the input text into chunks of specified size with overlap.
        """
        if self.use_markdown_splitter:
            # Use markdown header splitter first to preserve document structure
            md_results = self.markdown_splitter.split_text(text)

            # Process each markdown chunk, and if any is still too large, split further
            chunks = []
            for md_chunk in md_results:
                chunk_content = md_chunk.page_content
                if len(chunk_content) > self.chunk_size:
                    # If chunk is still too large, use fallback splitter
                    sub_chunks = self.fallback_splitter.split_text(chunk_content)
                    chunks.extend(sub_chunks)
                else:
                    chunks.append(chunk_content)
            return chunks
        else:
            chunks = self.text_splitter.split_text(text)
            return chunks

    def chunk_with_metadata(self, text: str, book_id: str) -> List[Tuple[str, dict]]:
        """
        Split the text and return chunks with metadata including index.
        """
        if self.use_markdown_splitter:
            # Use markdown header splitter to preserve document structure
            md_results = self.markdown_splitter.split_text(text)

            result = []
            chunk_index = 0

            for md_chunk in md_results:
                chunk_content = md_chunk.page_content
                if len(chunk_content) > self.chunk_size:
                    # If chunk is still too large, use fallback splitter and add metadata
                    sub_chunks = self.fallback_splitter.split_text(chunk_content)
                    for sub_chunk in sub_chunks:
                        metadata = {
                            "book_id": book_id,
                            "chunk_index": chunk_index,
                            "chunk_size": len(sub_chunk),
                            "total_chunks": 0,  # Will be updated later
                            "headers": md_chunk.metadata  # Preserve header metadata
                        }
                        result.append((sub_chunk, metadata))
                        chunk_index += 1
                else:
                    # Single chunk from markdown splitter
                    metadata = {
                        "book_id": book_id,
                        "chunk_index": chunk_index,
                        "chunk_size": len(chunk_content),
                        "total_chunks": 0,  # Will be updated later
                        "headers": md_chunk.metadata  # Preserve header metadata
                    }
                    result.append((chunk_content, metadata))
                    chunk_index += 1

            # Update total_chunks in all metadata entries
            total_chunks = len(result)
            for i in range(total_chunks):
                result[i][1]["total_chunks"] = total_chunks

            return result
        else:
            chunks = self.chunk_text(text)
            result = []

            for i, chunk in enumerate(chunks):
                metadata = {
                    "book_id": book_id,
                    "chunk_index": i,
                    "chunk_size": len(chunk),
                    "total_chunks": len(chunks)
                }
                result.append((chunk, metadata))

            return result

    def chunk_preserving_paragraphs(self, text: str) -> List[str]:
        """
        Split text while trying to preserve paragraphs and sentences.
        """
        # First try to split by paragraphs
        paragraphs = text.split('\n\n')

        # If paragraphs are too large, further split them
        chunks = []
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                chunks.append(para)
            else:
                # Split large paragraphs using the text splitter
                para_chunks = self.chunk_text(para)
                chunks.extend(para_chunks)

        # Final pass to ensure all chunks are within size limits
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > self.chunk_size:
                # If still too large, force split
                sub_chunks = self.chunk_text(chunk)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)

        return final_chunks


def create_chunker(chunk_size: int = 512, chunk_overlap: int = 200, use_markdown_splitter: bool = True) -> Chunker:
    """
    Factory function to create a chunker instance.
    """
    return Chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap, use_markdown_splitter=use_markdown_splitter)