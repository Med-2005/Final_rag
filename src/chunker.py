"""Chunking module for document segmentation across multiple file formats."""

import ast
from typing import Any, Dict, List, Optional, Tuple


class ChunkAll:
    """Unified chunker for text, markdown, and Python source files."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize chunker with maximum chunk size.

        Args:
            max_chunk_size: Maximum character length per chunk.
        """
        self.max_chunk_size = (
            min(max_chunk_size, 2000) if max_chunk_size > 0 else 0
        )

    def chunk_txt_files(
        self,
        file_path: str,
        content: str,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk plain text content by paragraphs, newlines, or spaces.

        Args:
            file_path: Path to the source file.
            content: Raw string text of the file.
            max_chunk_size: Maximum character length per chunk.
        """
        if max_chunk_size is None:
            max_chunk_size = self.max_chunk_size
        if max_chunk_size <= 0:
            return []
        max_chunk_size = min(max_chunk_size, 2000)

        chunks: List[Dict[str, Any]] = []
        first_character_index = 0
        size_data = len(content)

        while first_character_index < size_data:
            last_character_index = min(
                first_character_index + max_chunk_size, size_data
            )
            original_end = last_character_index

            if last_character_index < size_data:
                best_cut = content.rfind(
                    "\n\n", first_character_index, last_character_index
                )
                if best_cut == -1:
                    best_cut = content.rfind(
                        "\n", first_character_index, last_character_index
                    )
                if best_cut == -1:
                    best_cut = content.rfind(
                        " ", first_character_index, last_character_index
                    )

                if best_cut != -1 and best_cut > first_character_index:
                    last_character_index = best_cut + 1
                else:
                    last_character_index = original_end

            if content[first_character_index:last_character_index].strip():
                chunks.append({
                    "file_path": file_path,
                    "first_character_index": first_character_index,
                    "last_character_index": last_character_index,
                    "content": content[
                        first_character_index:last_character_index
                    ],
                })

            first_character_index = last_character_index

        return chunks

    def chunk_md_files(
        self,
        file_path: str,
        content: str,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk Markdown content respecting headers and code blocks.

        Args:
            file_path: Path to the markdown file.
            content: Raw markdown text content.
            max_chunk_size: Maximum character length per chunk.
        """
        if max_chunk_size is None:
            max_chunk_size = self.max_chunk_size
        if max_chunk_size <= 0:
            return []
        max_chunk_size = min(max_chunk_size, 2000)

        sections: List[Tuple[int, int, str]] = []
        first_character_index = 0
        pos = 0
        heading = ""
        size_data = len(content)
        is_code_block = False

        for line in content.splitlines(True):
            if line.strip().startswith("```"):
                is_code_block = not is_code_block
            if not is_code_block and line.startswith(
                ("# ", "## ", "### ", "#### ", "##### ", "###### ")
            ):
                if pos > first_character_index:
                    sections.append((first_character_index, pos, heading))
                    first_character_index = pos
                heading = line.lstrip("# ").strip()
            pos += len(line)

        sections.append((first_character_index, size_data, heading))
        chunks: List[Dict[str, Any]] = []

        for first_character_index, size_data, heading in sections:
            section_content = content[first_character_index:size_data]
            section_chunks = self.chunk_txt_files(
                file_path, section_content, max_chunk_size
            )

            for chunk in section_chunks:
                chunk["first_character_index"] += first_character_index
                chunk["last_character_index"] += first_character_index
                chunk["heading"] = heading

            chunks.extend(section_chunks)

        return chunks

    chunk_markdown_files = chunk_md_files

    def chunk_py_files(
        self,
        file_path: str,
        content: str,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk Python source code based on top-level AST nodes.

        Args:
            file_path: Path to the Python source file.
            content: Raw Python code string.
            max_chunk_size: Maximum character length per chunk.
        """
        if max_chunk_size is None:
            max_chunk_size = self.max_chunk_size
        if max_chunk_size <= 0:
            return []
        max_chunk_size = min(max_chunk_size, 2000)

        try:
            tree = ast.parse(content)
        except SyntaxError:
            return self.chunk_txt_files(file_path, content, max_chunk_size)

        lines = [0]
        for line in content.splitlines(True):
            lines.append(lines[-1] + len(line))

        chunks: List[Dict[str, Any]] = []

        for node in tree.body:
            start_line = node.lineno
            end_line = node.end_lineno
            if end_line is None:
                continue

            start = lines[start_line - 1]
            end = lines[end_line]

            text = content[start:end]

            if len(text) <= max_chunk_size:
                if text.strip():
                    chunks.append({
                        "file_path": file_path,
                        "first_character_index": start,
                        "last_character_index": end,
                        "content": text,
                    })
            else:
                text_chunks = self.chunk_txt_files(
                    file_path,
                    text,
                    max_chunk_size,
                )

                for chunk in text_chunks:
                    chunk["first_character_index"] += start
                    chunk["last_character_index"] += start
                    chunks.append(chunk)

        return chunks

    def chunk_file(
        self,
        file_path: str,
        content: str,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk file content based on file extension.

        Args:
            file_path: Path of the file to inspect and chunk.
            content: Raw text content to process.
            max_chunk_size: Maximum character length per chunk.
        """
        if file_path.endswith(".py"):
            return self.chunk_py_files(file_path, content, max_chunk_size)
        if file_path.endswith(".md"):
            return self.chunk_md_files(file_path, content, max_chunk_size)
        return self.chunk_txt_files(file_path, content, max_chunk_size)

    chunk = chunk_file
