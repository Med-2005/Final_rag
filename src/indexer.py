"""Indexer module for building, persisting, and loading inverted indexes."""

import json
import pathlib
import string
from typing import Any, Dict, List, Optional, Tuple, Union
from tqdm import tqdm

from .chunker import ChunkAll
from .stop_words import stop_words


class Indexer:
    """Orchestrates corpus ingestion, chunking, and index construction."""

    def __init__(
        self,
        raw_dir: Union[str, pathlib.Path] = "data/raw",
        processed_dir: Union[str, pathlib.Path] = "data/processed",
        max_chunk_size: int = 2000,
        chunker: Optional[ChunkAll] = None,
    ) -> None:
        """Initialize the Indexer.

        Args:
            raw_dir: Directory containing raw input corpus files.
            processed_dir: Output directory for saving indexes.
            max_chunk_size: Maximum character length per chunk.
            chunker: Chunker instance used to split files.
        """
        self.raw_dir = pathlib.Path(raw_dir)
        self.processed_dir = pathlib.Path(processed_dir)
        self.max_chunk_size = max_chunk_size
        self.chunker = chunker or ChunkAll(max_chunk_size=max_chunk_size)
        self.stop_words = stop_words
        self.all_chunks: List[Dict[str, Any]] = []
        self.inverted_index: Dict[str, Dict[int, int]] = {}

    def load_chunks(
        self,
        directory: Optional[Union[str, pathlib.Path]] = None,
        max_chunk_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Traverse directory and chunk all supported source files.

        Args:
            directory: Directory path to scan for source files.
            max_chunk_size: Maximum character length per chunk.
        """
        all_chunks: List[Dict[str, Any]] = []
        limit = (
            self.max_chunk_size if max_chunk_size is None else max_chunk_size
        )
        limit = min(limit, 2000)

        dir_path = pathlib.Path(directory) if directory else self.raw_dir
        if not dir_path.exists():
            raise FileNotFoundError(
                f"Directory '{dir_path}' does not exist. "
                "Please ensure the raw corpus is in place."
            )

        for file in dir_path.rglob("*"):
            if file.suffix not in [".md", ".py", ".txt"]:
                continue
            if not file.is_file():
                continue
            try:
                with open(
                    file, "r", encoding="utf-8", errors="ignore"
                ) as f:
                    content = f.read()

                if file.suffix == ".txt":
                    chunks = self.chunker.chunk_txt_files(
                        str(file), content, limit
                    )
                elif file.suffix == ".md":
                    chunks = self.chunker.chunk_md_files(
                        str(file), content, limit
                    )
                elif file.suffix == ".py":
                    chunks = self.chunker.chunk_py_files(
                        str(file), content, limit
                    )
                else:
                    continue
                all_chunks.extend(chunks)

            except Exception as e:
                print(f"Error processing {file}: {e}")

        self.all_chunks = all_chunks
        return all_chunks

    def tokenize_text(self, text: str) -> List[str]:
        """Convert raw text to normalized, stop-word filtered tokens.

        Args:
            text: Input string to tokenize.
        """
        text = text.lower()
        clean_text = "".join(
            ch if ch not in string.punctuation else " "
            for ch in text
        )
        tokens = clean_text.split()
        return [t for t in tokens if t not in self.stop_words]

    def tokenize_chunks(
        self, all_chunks: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """Tokenize content for each chunk and record token length.

        Args:
            all_chunks: List of chunk dictionaries to tokenize.
        """
        target_chunks = self.all_chunks if all_chunks is None else all_chunks
        for chunk in tqdm(target_chunks, desc="Tokenizing Chunks"):
            text = (
                chunk.get("file_path", "") + " "
                + chunk.get("heading", "") + " "
                + chunk["content"]
            )
            filtered_tokens = self.tokenize_text(text)
            chunk["tokens"] = filtered_tokens
            chunk["token_length"] = len(filtered_tokens)

    def build_inverted_index(
        self, all_chunks: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Dict[int, int]]:
        """Construct inverted index mapping tokens to chunk IDs and counts.

        Args:
            all_chunks: List of tokenized chunk dictionaries.
        """
        target_chunks = self.all_chunks if all_chunks is None else all_chunks
        inverted_index: Dict[str, Dict[int, int]] = {}

        for chunk_id, chunk in enumerate(
            tqdm(target_chunks, desc="Building Inverted Index")
        ):
            for token in chunk.get("tokens", []):
                if token not in inverted_index:
                    inverted_index[token] = {}

                inverted_index[token][chunk_id] = (
                    inverted_index[token].get(chunk_id, 0) + 1
                )
        self.inverted_index = inverted_index
        return inverted_index

    def load_index(
        self, processed_dir: Optional[Union[str, pathlib.Path]] = None
    ) -> Tuple[Dict[str, Dict[int, int]], List[Dict[str, Any]]]:
        """Load persisted index and chunks from storage.

        Args:
            processed_dir: Directory containing saved index files.
        """
        processed_path = (
            pathlib.Path(processed_dir) if processed_dir
            else self.processed_dir
        )

        with open(processed_path / "chunks.json", "r", encoding="utf-8") as f:
            self.all_chunks = json.load(f)

        with open(
            processed_path / "inverted_index.json", "r", encoding="utf-8"
        ) as f:
            data: Dict[str, Dict[str, int]] = json.load(f)

        self.inverted_index = {
            word: {
                int(chunk_id): frequency
                for chunk_id, frequency in chunks.items()
            }
            for word, chunks in data.items()
        }

        return self.inverted_index, self.all_chunks

    def index(self, max_chunk_size: Union[int, str] = 2000) -> None:
        """Run complete end-to-end indexing pipeline with input validation.

        Args:
            max_chunk_size: Maximum character length per chunk.
        """
        min_chunk_size = 50

        try:
            parsed_size = int(max_chunk_size)
            if parsed_size <= 0:
                raise ValueError
        except (ValueError, TypeError):
            print(
                "Error: '--max_chunk_size' must be a positive integer, "
                f"but got '{max_chunk_size}'."
            )
            return

        if parsed_size < min_chunk_size:
            print(
                f"Warning: max_chunk_size={parsed_size} is too small to "
                f"index safely. Clamping to {min_chunk_size}."
            )
            parsed_size = min_chunk_size

        self.max_chunk_size = parsed_size
        self.chunker = ChunkAll(max_chunk_size=parsed_size)

        if not self.raw_dir.exists():
            raise FileNotFoundError(
                f"Input directory '{self.raw_dir}' does not exist. "
                "Please ensure the raw corpus is available."
            )

        all_chunks = self.load_chunks(self.raw_dir, self.max_chunk_size)
        if not all_chunks:
            raise ValueError(
                f"No chunks could be extracted from '{self.raw_dir}'. "
                "Index creation aborted to avoid creating empty files."
            )

        self.tokenize_chunks(all_chunks)

        inverted_index = self.build_inverted_index(all_chunks)

        self.processed_dir.mkdir(parents=True, exist_ok=True)

        with open(
            self.processed_dir / "chunks.json", "w", encoding="utf-8"
        ) as f:
            json.dump(all_chunks, f, indent=2)

        with open(
            self.processed_dir / "inverted_index.json", "w", encoding="utf-8"
        ) as f:
            json.dump(inverted_index, f, indent=2)

        print(
            f"Ingestion complete! Indexed {len(all_chunks)} chunks under "
            f"{self.processed_dir}/"
        )
