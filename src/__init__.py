"""RAG (Retrieval-Augmented Generation) package.

This package provides an object-oriented pipeline for indexing codebases,
retrieving relevant snippets using BM25 lexical search, generating
grounded answers with causal language models, and evaluating retrieval
recall.
"""

from .chunker import ChunkAll
from .cli import RAGPipeline
from .evaluator import Evaluator
from .generator import RAGGenerator
from .indexer import Indexer
from .models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from .retriever import BM25Retriever
from .stop_words import stop_words

__all__ = [
    "ChunkAll",
    "Indexer",
    "BM25Retriever",
    "RAGGenerator",
    "Evaluator",
    "RAGPipeline",
    "stop_words",
    "MinimalSource",
    "UnansweredQuestion",
    "AnsweredQuestion",
    "RagDataset",
    "MinimalSearchResults",
    "MinimalAnswer",
    "StudentSearchResults",
    "StudentSearchResultsAndAnswer",
]
