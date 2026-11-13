"""Pydantic data models for the RAG pipeline."""

import uuid
from typing import List, Union
from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Represents a text span in a specific source file.

    Attributes:
        file_path: Relative path to the source file.
        first_character_index: Starting character index of the span.
        last_character_index: Ending character index of the span.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represents an unanswered question with a generated UUID.

    Attributes:
        question_id: Unique question identifier string.
        question: Question query text.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represents a question with ground-truth sources and answer.

    Attributes:
        sources: List of reference source spans.
        answer: Reference ground-truth answer text.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Dataset container holding evaluation questions.

    Attributes:
        rag_questions: List of answered or unanswered questions.
    """

    rag_questions: List[Union[AnsweredQuestion, UnansweredQuestion]]


class MinimalSearchResults(BaseModel):
    """Top-k retrieval results for a single query.

    Attributes:
        question_id: Identifier of the query.
        question: Query question text.
        retrieved_sources: Retrieved source spans.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieval results along with the generated answer.

    Attributes:
        answer: Generated answer text.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Output artifact for batch search evaluation.

    Attributes:
        search_results: List of retrieved search results.
        k: Number of retrieved items per question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output artifact for batch question answering evaluation.

    Attributes:
        search_results: List of answers and sources.
        k: Number of retrieved items per question.
    """

    search_results: List[MinimalAnswer]
    k: int
