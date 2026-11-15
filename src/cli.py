"""Service and command-line execution layer for RAG operations."""
from tqdm import tqdm
import pathlib
from typing import Any, Dict, List, Optional, Union

from .generator import RAGGenerator
from .indexer import Indexer
from .models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from .retriever import BM25Retriever, validate_k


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
        parsed_k = validate_k(k)
        search_res = self.search(query, parsed_k)
        if parsed_k == 0:
            return MinimalAnswer(
                question_id=search_res.question_id,
                question=search_res.question,
                retrieved_sources=[],
                answer="No context sources requested (k=0).",
            )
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
        return answer_result

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results"
    ) -> StudentSearchResults:
        """Search across all questions in dataset and save results.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Number of retrieved results per question.
            save_directory: Output directory for search results.
        """
        parsed_k = validate_k(k)
        path = pathlib.Path(dataset_path)
        data_set = RagDataset.model_validate_json(
            path.read_text()
        )
        if any(
            isinstance(q, AnsweredQuestion) for q in data_set.rag_questions
        ):
            raise ValueError(
                "Dataset contains answered questions with reference answers/"
                "sources. 'search_dataset' requires an UnansweredQuestions "
                "dataset."
            )
        inv_idx, chunks = self.indexer.load_index(self.processed_dir)

        results: List[MinimalSearchResults] = []
        for q in tqdm(data_set.rag_questions, desc="Search dataset"):
            res = self.search(q.question, parsed_k, inv_idx, chunks)
            res.question_id = q.question_id
            results.append(res)

        out_dir = pathlib.Path(save_directory)
        if out_dir.name != path.parent.name:
            out_dir = out_dir / path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)

        output_data = StudentSearchResults(search_results=results, k=parsed_k)
        output_file = out_dir / path.name
        output_file.write_text(
            output_data.model_dump_json(indent=2))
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
            path.read_text()
        )
        self.generator.load_model()
        results: List[MinimalAnswer] = []
        for q in tqdm(search_res.search_results, desc="Generating answers"):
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
            output_data.model_dump_json(indent=2))

        print(f"Saved student_search_results_and_answer to {output_file}")
        return output_data
