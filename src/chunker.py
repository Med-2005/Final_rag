"""Chunking module for document segmentation across multiple file formats."""

import ast
from typing import Any, Dict, List, Optional


class ChunkAll:
    """Unified chunker for text, markdown, and python source files."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the chunker.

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
        limit = (
            self.max_chunk_size if max_chunk_size is None else max_chunk_size
        )
        if limit <= 0:
            return []
        limit = min(limit, 2000)

        chunks: List[Dict[str, Any]] = []
        first_character_index = 0
        size_data = len(content)

        while first_character_index < size_data:
            last_character_index = min(
                first_character_index + limit, size_data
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

            chunk_text = content[first_character_index:last_character_index]
            if chunk_text.strip():
                chunks.append({
                    "file_path": file_path,
                    "first_character_index": first_character_index,
                    "last_character_index": last_character_index,
                    "content": chunk_text,
                })

            first_character_index = last_character_index

        return chunks

    def chunk_md_files(
        self,
        file_path: str,
        content: str,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk Markdown content respecting headers and code fences.

        Args:
            file_path: Path to the markdown file.
            content: Raw markdown text content.
            max_chunk_size: Maximum character length per chunk.
        """
        limit = (
            self.max_chunk_size if max_chunk_size is None else max_chunk_size
        )
        if limit <= 0:
            return []
        limit = min(limit, 2000)

        sections: List[tuple[int, int, str]] = []
        first_character_index = 0
        pos = 0
        heading = ""
        size_data = len(content)
        is_code_block = False
        header_prefixes = ("# ", "## ", "### ", "#### ", "##### ", "###### ")

        for line in content.splitlines(True):
            if line.strip().startswith("```"):
                is_code_block = not is_code_block
            if not is_code_block and line.startswith(header_prefixes):
                if pos > first_character_index:
                    sections.append((first_character_index, pos, heading))
                    first_character_index = pos
                heading = line.lstrip("# ").strip()
            pos += len(line)

        sections.append((first_character_index, size_data, heading))
        chunks: List[Dict[str, Any]] = []

        for start_idx, end_idx, sec_heading in sections:
            section_content = content[start_idx:end_idx]
            section_chunks = self.chunk_txt_files(
                file_path, section_content, limit
            )

            for chunk in section_chunks:
                chunk["first_character_index"] += start_idx
                chunk["last_character_index"] += start_idx
                chunk["heading"] = sec_heading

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
        limit = (
            self.max_chunk_size if max_chunk_size is None else max_chunk_size
        )
        if limit <= 0:
            return []
        limit = min(limit, 2000)

        try:
            tree = ast.parse(content)
        except SyntaxError:
            return self.chunk_txt_files(file_path, content, limit)

        lines = [0]
        for line in content.splitlines(True):
            lines.append(lines[-1] + len(line))

        chunks: List[Dict[str, Any]] = []

        for node in tree.body:
            start_line = node.lineno
            end_line = getattr(node, "end_lineno", start_line)
            if end_line is None:
                end_line = start_line

            start = lines[start_line - 1]
            end = lines[end_line]
            text = content[start:end]

            if len(text) <= limit:
                chunks.append({
                    "file_path": file_path,
                    "first_character_index": start,
                    "last_character_index": end,
                    "content": text,
                })
            else:
                text_chunks = self.chunk_txt_files(
                    file_path, text, limit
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
        """Chunk file content by delegating to format-specific handler.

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


chunk_all = ChunkAll
