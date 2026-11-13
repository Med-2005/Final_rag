"""Main CLI entry point for the RAG package."""

import sys
from typing import Dict, List, Optional, Union

from .cli import RAGPipeline
from .evaluator import Evaluator
from .indexer import Indexer
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


class RAGCLI:
    """Command-line interface exposing all RAG operations."""

    def __init__(self) -> None:
        """Initialize CLI with pipeline, indexer, and evaluator."""
        self.pipeline = RAGPipeline()
        self.indexer = Indexer()
        self.evaluator = Evaluator()

    def index(self, max_chunk_size: Union[int, str] = 2000) -> None:
        """Ingest raw documents and build inverted index.

        Args:
            max_chunk_size: Maximum character length per chunk.
        """
        self.indexer.index(max_chunk_size)

    def search(self, query: str, k: int = 5) -> MinimalSearchResults:
        """Search top-k matching sources for a query.

        Args:
            query: Query text string.
            k: Number of sources to retrieve.
        """
        return self.pipeline.search(query, k)

    def answer(self, query: str, k: int = 5) -> MinimalAnswer:
        """Retrieve sources and generate an answer for a query.

        Args:
            query: Question text string.
            k: Number of retrieved context sources.
        """
        return self.pipeline.answer(query, k)

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
    ) -> StudentSearchResults:
        """Search across questions in a dataset and save results.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Number of sources per question.
            save_directory: Output directory for search results.
        """
        return self.pipeline.search_dataset(dataset_path, k, save_directory)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> StudentSearchResultsAndAnswer:
        """Generate answers for retrieved results in a dataset.

        Args:
            student_search_results_path: Path to search results JSON.
            save_directory: Output directory for answers.
        """
        return self.pipeline.answer_dataset(
            student_search_results_path, save_directory
        )

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        k_values: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        """Evaluate retrieval performance (Recall@K) against reference data.

        Args:
            student_search_results_path: Path to predicted results JSON.
            dataset_path: Path to ground-truth dataset JSON.
            k_values: Cutoff ranks for computing Recall@K.
        """
        return self.evaluator.evaluate(
            student_search_results_path, dataset_path, k_values
        )


def main() -> None:
    """Run CLI application using Python Fire."""
    try:
        import fire
        cli_app = RAGCLI()
        fire.Fire(cli_app)
    except KeyboardInterrupt:
        print("\nExit Safely")
        sys.exit(1)
    except FileNotFoundError as e:
        filename = getattr(e, "filename", None) or str(e)
        print(f"Error: File not found: {filename}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"an error occurred: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
