"""Main CLI entry point for the RAG package."""

import pathlib
import sys
from typing import Any, List, Optional, Tuple, Union

from .cli import RAGPipeline
from .evaluator import Evaluator
from .indexer import Indexer
from .models import StudentSearchResultsAndAnswer
from .retriever import validate_k


class RAGCLI:
    """Command-line interface exposing all RAG operations."""

    def __init__(self) -> None:
        """Initialize CLI with pipeline, indexer, and evaluator."""
        self.pipeline = RAGPipeline()
        self.indexer = Indexer()
        self.evaluator = Evaluator()

    def index(
        self, max_chunk_size: Union[int, str] = 2000, *args: Any
    ) -> None:
        """Ingest raw documents and build inverted index.

        Args:
            max_chunk_size: Maximum character length per chunk.
        """
        if isinstance(max_chunk_size, bool):
            raise ValueError("Missing required value for '--max_chunk_size'")
        if args:
            extra = " ".join(str(a) for a in args)
            raise ValueError(f"Unexpected extra argument(s): {extra}")
        self.indexer.index(max_chunk_size)

    def search(
        self, query: str = "", k: Union[int, str] = 5, *args: Any
    ) -> str:
        """Search top-k matching sources for a query.

        Args:
            query: Query text string.
            k: Number of sources to retrieve.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Missing required argument: 'query'")
        if args:
            extra = " ".join(str(a) for a in args)
            raise ValueError(f"Unexpected extra argument(s): {extra}")
        parsed_k = validate_k(k)
        results = self.pipeline.search(query, parsed_k)
        if not results.retrieved_sources:
            return (
                f"No relevant sources found for this query: "
                f"{results.question}."
            )
        return "\n".join(
            f"{s.file_path} "
            f"[{s.first_character_index}:{s.last_character_index}]"
            for s in results.retrieved_sources
        )

    def answer(
        self, query: str = "", k: Union[int, str] = 5, *args: Any
    ) -> str:
        """Retrieve sources and generate an answer for a query.

        Args:
            query: Question text string.
            k: Number of retrieved context sources.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Missing required argument: 'query'")
        if args:
            extra = " ".join(str(a) for a in args)
            raise ValueError(f"Unexpected extra argument(s): {extra}")
        parsed_k = validate_k(k)
        result = self.pipeline.answer(query, parsed_k)
        output = StudentSearchResultsAndAnswer(
            search_results=[result],
            k=parsed_k,
        )
        return output.model_dump_json(indent=2)

    def search_dataset(
        self,
        dataset_path: str = "",
        k: Union[int, str] = 5,
        save_directory: str = "data/output/search_results",
        *args: Any,
    ) -> None:
        """Search across questions in a dataset and save results.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Number of sources per question.
            save_directory: Output directory for search results.
        """
        if not isinstance(dataset_path, str) or not dataset_path.strip():
            raise ValueError("Missing required argument: 'dataset_path'")
        if not isinstance(save_directory, str) or not save_directory.strip():
            raise ValueError("Missing required value for '--save_directory'")
        if args:
            extra = " ".join(str(a) for a in args)
            raise ValueError(f"Unexpected extra argument(s): {extra}")
        parsed_k = validate_k(k)
        self.pipeline.search_dataset(dataset_path, parsed_k, save_directory)

    def answer_dataset(
        self,
        student_search_results_path: str = "",
        save_directory: str = "data/output/search_results_and_answer",
        *args: Any,
    ) -> None:
        """Generate answers for retrieved results in a dataset.

        Args:
            student_search_results_path: Path to search results JSON.
            save_directory: Output directory for answers.
        """
        if (
            not isinstance(student_search_results_path, str)
            or not student_search_results_path.strip()
        ):
            raise ValueError(
                "Missing required argument: 'student_search_results_path'"
            )
        if not isinstance(save_directory, str) or not save_directory.strip():
            raise ValueError("Missing required value for '--save_directory'")
        if args:
            extra = " ".join(str(a) for a in args)
            raise ValueError(f"Unexpected extra argument(s): {extra}")
        self.pipeline.answer_dataset(
            student_search_results_path, save_directory
        )

    def evaluate(
        self,
        student_search_results_path: str = "",
        dataset_path: str = "",
        k_values: Optional[Union[int, List[int], Tuple[int, ...]]] = None,
        *args: Any,
    ) -> None:
        """Evaluate retrieval performance (Recall@K) against reference data.

        Args:
            student_search_results_path: Path to predicted results JSON.
            dataset_path: Path to ground-truth dataset JSON.
            k_values: Cutoff ranks for computing Recall@K.
        """
        if (
            not isinstance(student_search_results_path, str)
            or not student_search_results_path.strip()
        ):
            raise ValueError(
                "Missing required argument: 'student_search_results_path'"
            )
        if not isinstance(dataset_path, str) or not dataset_path.strip():
            raise ValueError("Missing required argument: 'dataset_path'")
        if not pathlib.Path(student_search_results_path).exists():
            raise FileNotFoundError(student_search_results_path)
        if not pathlib.Path(dataset_path).exists():
            raise FileNotFoundError(dataset_path)
        if args:
            extra = " ".join(str(a) for a in args)
            raise ValueError(f"Unexpected extra argument(s): {extra}")

        parsed_k_values: Optional[List[int]] = None
        if k_values is not None:
            if isinstance(k_values, bool):
                raise ValueError("Missing required value for '--k_values'")
            if isinstance(k_values, int):
                parsed_k_values = [k_values]
            elif isinstance(k_values, str):
                try:
                    parsed_k_values = [int(k_values)]
                except ValueError:
                    raise ValueError(
                        "'--k_values' must be an integer or list of "
                        f"integers, got '{k_values}'"
                    )
            elif isinstance(k_values, (list, tuple)):
                try:
                    parsed_k_values = [int(x) for x in k_values]
                except (ValueError, TypeError):
                    raise ValueError(
                        "'--k_values' elements must be integers, "
                        f"got {k_values}"
                    )
            else:
                raise ValueError(
                    f"'--k_values' must be an integer or list of integers, "
                    f"got '{k_values}'"
                )

        self.evaluator.evaluate(
            student_search_results_path, dataset_path, parsed_k_values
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
