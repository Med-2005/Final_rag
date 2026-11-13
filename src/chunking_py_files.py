"""Module for chunking Python source files using AST parsing."""

from typing import Any, Dict, List, Optional
from .chunker import ChunkAll, chunk_all


class PythonChunker:
    """Specialized chunker for parsing and splitting Python source files."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize PythonChunker.

        Args:
            max_chunk_size: Maximum character length per chunk.
        """
        self.unified_chunker = ChunkAll(max_chunk_size=max_chunk_size)

    def chunk(
        self,
        file_path: str,
        content: str,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk a Python source string into code blocks.

        Args:
            file_path: Path to the Python file.
            content: Python source code string.
            max_chunk_size: Maximum character length per chunk.
        """
        return self.unified_chunker.chunk_py_files(
            file_path, content, max_chunk_size
        )

    def chunk_py_files(
        self,
        file_path: str,
        content: str,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk Python files matching legacy signature.

        Args:
            file_path: Path to the Python file.
            content: Python source code string.
            max_chunk_size: Maximum character length per chunk.
        """
        return self.chunk(file_path, content, max_chunk_size)


default_py_chunker = PythonChunker()


def chunk_py_files(
    file_path: str,
    content: str,
    max_chunk_size: int = 2000,
) -> List[Dict[str, Any]]:
    """Legacy function to chunk Python source files.

    Args:
        file_path: Path to the Python file.
        content: Python source code string.
        max_chunk_size: Maximum characters per chunk.
    """
    return default_py_chunker.chunk(file_path, content, max_chunk_size)


__all__ = ["PythonChunker", "ChunkAll", "chunk_all", "chunk_py_files"]
