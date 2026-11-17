"""BM25 retrieval module for scoring and ranking indexed chunks."""

import math
from typing import Any, Dict, List, Optional, Set
from .models import MinimalSearchResults, MinimalSource


def validate_k(k: Any) -> int:
    """Validate that k is a non-negative integer and not a boolean.

    Args:
        k: The k parameter to validate.
    """
    if isinstance(k, bool):
        raise ValueError(f"k must be an integer, got {type(k)}")
    if isinstance(k, str):
        try:
            val = int(k)
        except ValueError:
            raise ValueError(f"k must be an integer, got {type(k)}")
    elif isinstance(k, int):
        val = k
    else:
        raise ValueError(f"k must be an integer, got {type(k)}")
    if val < 0:
        raise ValueError("k cannot be negative")
    return val


class BM25Retriever:
    """BM25 retrieval engine encapsulating index, corpus, and scoring logic."""

    def __init__(
        self,
        inverted_index: Optional[Dict[str, Dict[int, int]]] = None,
        all_chunks: Optional[List[Dict[str, Any]]] = None,
        k1: float = 1.2,
        b: float = 0.40
    ) -> None:
        """Initialize the retriever with inverted index and corpus chunks.

        Args:
            inverted_index: Mapping of terms to chunk IDs and counts.
            all_chunks: List of all indexed chunk dictionaries.
            k1: BM25 term frequency saturation parameter.
            b: BM25 document length normalization parameter.
        """
        self.inverted_index = inverted_index or {}
        self.all_chunks = all_chunks or []
        self.k1 = k1
        self.b = b
        self.doc_count = len(self.all_chunks)
        self.avgdl = self.compute_avgdl()

    def compute_avgdl(self) -> float:
        """Calculate average token length across all chunks."""
        if not self.all_chunks:
            return 1.0
        total_tokens = sum(
            chunk.get("token_length", len(chunk.get("tokens", [])))
            for chunk in self.all_chunks
        )
        return total_tokens / self.doc_count if self.doc_count > 0 else 1.0

    def get_tf(self, word: str, chunk_id: int) -> int:
        """Get term frequency of word in specific chunk.

        Args:
            word: Search term string.
            chunk_id: Chunk index.
        """
        return self.inverted_index.get(word, {}).get(chunk_id, 0)

    def get_df(self, word: str) -> int:
        """Get document frequency (chunk count) for a term.

        Args:
            word: Search term string.
        """
        return len(self.inverted_index.get(word, {}))

    def calculate_idf(self, df: int) -> float:
        """Compute Robertson-Spärck Jones IDF for a given document count.

        Args:
            df: Document frequency count.
        """
        n = self.doc_count
        return math.log(((n - df + 0.5) / (df + 0.5)) + 1.0)

    def get_document_length(self, chunk_id: int) -> int:
        """Get length in tokens of the specified chunk.

        Args:
            chunk_id: Chunk index.
        """
        chunk = self.all_chunks[chunk_id]
        if "token_length" in chunk:
            return int(chunk["token_length"])
        return len(chunk.get("tokens", []))

    def calculate_bm25_term(
        self, tf: float, idf: float, dln: float, k1: Optional[float] = None
    ) -> float:
        """Compute the BM25 contribution for an individual query term.

        Args:
            tf: Term frequency in chunk.
            idf: Inverse document frequency score.
            dln: Normalized document length.
            k1: Term frequency saturation constant.
        """
        param_k1 = self.k1 if k1 is None else k1
        return idf * ((tf * (param_k1 + 1.0)) / (tf + param_k1 * dln))

    def calculate_bm25_score(
        self, query_tokens: List[str], chunk_id: int
    ) -> float:
        """Calculate aggregate BM25 relevance score for a chunk.

        Args:
            query_tokens: Tokenized words of the query.
            chunk_id: Chunk index to score.
        """
        dl = self.get_document_length(chunk_id)
        dln = 1.0 - self.b + self.b * (dl / self.avgdl)
        score = 0.0

        for word in query_tokens:
            posting = self.inverted_index.get(word)
            if posting and chunk_id in posting:
                tf = self.get_tf(word, chunk_id)
                df = self.get_df(word)
                idf = self.calculate_idf(df)
                term_score = self.calculate_bm25_term(tf, idf, dln, self.k1)
                score += term_score

        return score

    def rank(
        self,
        question_id: str,
        question: str,
        query_tokens: List[str],
        k: int = 5,
    ) -> MinimalSearchResults:
        """Rank chunks against query tokens and return top-k search results.

        Args:
            question_id: Identifier of the query.
            question: Query text.
            query_tokens: Tokenized query words.
            k: Number of results to retrieve.
        """
        parsed_k = validate_k(k)

        candidate_chunks: Set[int] = set()
        for token in query_tokens:
            if token in self.inverted_index:
                candidate_chunks.update(self.inverted_index[token].keys())

        scored_chunks: Dict[int, float] = {}
        for chunk_id in candidate_chunks:
            scored_chunks[chunk_id] = self.calculate_bm25_score(
                query_tokens, chunk_id
            )

        ranked = sorted(
            scored_chunks.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:parsed_k]

        retrieved_sources: List[MinimalSource] = []
        for chunk_id, _ in ranked:
            chunk_data = self.all_chunks[chunk_id]
            retrieved_sources.append(
                MinimalSource(
                    file_path=chunk_data["file_path"],
                    first_character_index=chunk_data["first_character_index"],
                    last_character_index=chunk_data["last_character_index"]
                )
            )
        return MinimalSearchResults(
            question_id=question_id,
            question=question,
            retrieved_sources=retrieved_sources
        )


    def extract_chunk_text(source: MinimalSource) -> str:
        """Read content span directly from source file on disk.

        Args:
            source: Source object with file path and spans.
        """
        with open(
            source.file_path, "r", encoding="utf-8", errors="replace"
        ) as f:
            data = f.read()
        return data[source.first_character_index:source.last_character_index]
