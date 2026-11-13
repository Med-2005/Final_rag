"""Service and command-line execution layer for RAG operations."""

import pathlib
from typing import Any, Dict, List, Optional, Union

from .generator import RAGGenerator
from .indexer import Indexer
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from .retriever import BM25Retriever, rank_chunks, validate_k


class RAGPipeline:
    """Service layer orchestrating search, answering, and dataset batches."""

    def __init__(
        self,
        processed_dir: Union[str, pathlib.Path] = "data/processed",
        model_name: str = "Qwen/Qwen3-0.6B",
        indexer: Optional[Indexer] = None,
        generator: Optional[RAGGenerator] = None,
    ) -> None:
        """Initialize RAGPipeline.

        Args:
            processed_dir: Path to directory storing index files.
            model_name: Pretrained model name for answer generation.
            indexer: Indexer instance for document processing.
            generator: Generator instance for LLM answer generation.
        """
        self.processed_dir = pathlib.Path(processed_dir)
        self.model_name = model_name
        self.indexer = indexer or Indexer(processed_dir=self.processed_dir)
        self.generator = generator or RAGGenerator(model_name=self.model_name)
        self.retriever: Optional[BM25Retriever] = None

    def get_retriever(
        self,
        inverted_index: Optional[Dict[str, Dict[int, int]]] = None,
        all_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> BM25Retriever:
        """Obtain retriever instance with loaded index.

        Args:
            inverted_index: Inverted index mapping terms to chunks.
            all_chunks: List of indexed chunk dictionaries.
        """
        if inverted_index is not None and all_chunks is not None:
            return BM25Retriever(
                inverted_index=inverted_index, all_chunks=all_chunks
            )
        if self.retriever is None:
            inv_idx, chunks = self.indexer.load_index(self.processed_dir)
            self.retriever = BM25Retriever(
                inverted_index=inv_idx, all_chunks=chunks
            )
        return self.retriever

    def search(
        self,
        query: str,
        k: int = 5,
        inverted_index: Optional[Dict[str, Dict[int, int]]] = None,
        all_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> MinimalSearchResults:
        """Execute top-k search for a single query.

        Args:
            query: Query text string.
            k: Number of sources to retrieve.
            inverted_index: Preloaded inverted index mapping.
            all_chunks: Preloaded list of corpus chunks.
        """
        question = UnansweredQuestion(question=query)
        retriever = self.get_retriever(inverted_index, all_chunks)
        query_tokens = self.indexer.tokenize_text(query)
        return retriever.rank(
            question_id=question.question_id,
            question=question.question,
            query_tokens=query_tokens,
            k=k,
        )

    def answer(self, query: str, k: int = 5) -> MinimalAnswer:
        """Retrieve context and generate an answer for a single query.

        Args:
            query: Question text string.
            k: Number of context sources to retrieve.
        """
        search_res = self.search(query, k)
        ans = self.generator.generate_answer(
            search_res.question,
            search_res.retrieved_sources[:3],
        )
        answer_result = MinimalAnswer(
            question_id=search_res.question_id,
            question=search_res.question,
            retrieved_sources=search_res.retrieved_sources,
            answer=ans,
        )
        print(answer_result.model_dump_json(indent=4))
        return answer_result

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
    ) -> StudentSearchResults:
        """Search across all questions in dataset and save results.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Number of retrieved results per question.
            save_directory: Output directory for search results.
        """
        validate_k(k)
        path = pathlib.Path(dataset_path)
        data_set = RagDataset.model_validate_json(
            path.read_text(encoding="utf-8")
        )
        inv_idx, chunks = self.indexer.load_index(self.processed_dir)

        results: List[MinimalSearchResults] = []
        for q in data_set.rag_questions:
            res = self.search(q.question, k, inv_idx, chunks)
            res.question_id = q.question_id
            results.append(res)

        out_dir = pathlib.Path(save_directory)
        if out_dir.name != path.parent.name:
            out_dir = out_dir / path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)

        output_data = StudentSearchResults(search_results=results, k=k)
        output_file = out_dir / path.name
        output_file.write_text(
            output_data.model_dump_json(indent=2), encoding="utf-8"
        )

        print(f"Saved student_search_results to {output_file}")
        return output_data

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> StudentSearchResultsAndAnswer:
        """Generate answers for dataset questions and save output.

        Args:
            student_search_results_path: Path to search results JSON.
            save_directory: Output directory for answers.
        """
        path = pathlib.Path(student_search_results_path)
        search_res = StudentSearchResults.model_validate_json(
            path.read_text(encoding="utf-8")
        )

        results: List[MinimalAnswer] = []
        for i, q in enumerate(search_res.search_results):
            print(f"Answering {i + 1}/{len(search_res.search_results)}")
            ans = self.generator.generate_answer(
                q.question, q.retrieved_sources[:2]
            )
            results.append(
                MinimalAnswer(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=q.retrieved_sources,
                    answer=ans,
                )
            )

        out_dir = pathlib.Path(save_directory)
        if out_dir.name != path.parent.name:
            out_dir = out_dir / path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)

        output_data = StudentSearchResultsAndAnswer(
            search_results=results, k=search_res.k
        )
        output_file = out_dir / path.name
        output_file.write_text(
            output_data.model_dump_json(indent=2), encoding="utf-8"
        )

        print(f"Saved student_search_results_and_answer to {output_file}")
        return output_data


default_pipeline = RAGPipeline()


def search(
    query: str,
    k: int = 5,
    inverted_index: Optional[Dict[str, Dict[int, int]]] = None,
    all_chunks: Optional[List[Dict[str, Any]]] = None,
) -> MinimalSearchResults:
    """Legacy function to search the index.

    Args:
        query: Query string.
        k: Number of results.
        inverted_index: Preloaded index.
        all_chunks: Preloaded chunks.
    """
    if inverted_index is not None and all_chunks is not None:
        question = UnansweredQuestion(question=query)
        return rank_chunks(
            question_id=question.question_id,
            question=question.question,
            query_tokens=default_pipeline.indexer.tokenize_text(query),
            inverted_index=inverted_index,
            all_chunks=all_chunks,
            k=k,
        )
    return default_pipeline.search(query, k, inverted_index, all_chunks)


def answer(query: str, k: int = 5) -> MinimalAnswer:
    """Legacy function to retrieve and answer a query.

    Args:
        query: Query string.
        k: Number of retrieved results.
    """
    return default_pipeline.answer(query, k)


def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str = "data/output/search_results",
) -> StudentSearchResults:
    """Legacy function to search over a dataset.

    Args:
        dataset_path: Dataset JSON file path.
        k: Number of results per query.
        save_directory: Output directory.
    """
    return default_pipeline.search_dataset(dataset_path, k, save_directory)


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
) -> StudentSearchResultsAndAnswer:
    """Legacy function to answer dataset questions.

    Args:
        student_search_results_path: Search results JSON path.
        save_directory: Output directory.
    """
    return default_pipeline.answer_dataset(
        student_search_results_path, save_directory
    )
