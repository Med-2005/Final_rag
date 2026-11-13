"""Evaluation module for computing Recall@K against ground-truth datasets."""

import json
from typing import Any, Dict, List, Optional


class Evaluator:
    """Evaluates retrieval quality by measuring Recall@K with IoU matching."""

    DEFAULT_K_VALUES: List[int] = [1, 3, 5, 10]

    def __init__(self, iou_threshold: float = 0.05) -> None:
        """Initialize Evaluator with an IoU threshold.

        Args:
            iou_threshold: Minimum overlap ratio required for a match.
        """
        self.iou_threshold = iou_threshold

    def calculate_iou(
        self, source_a: Dict[str, Any], source_b: Dict[str, Any]
    ) -> float:
        """Compute Intersection over Union between two source spans.

        Args:
            source_a: First source span dictionary.
            source_b: Second source span dictionary.
        """
        if source_a.get("file_path") != source_b.get("file_path"):
            return 0.0

        start_a = int(source_a["first_character_index"])
        end_a = int(source_a["last_character_index"])

        start_b = int(source_b["first_character_index"])
        end_b = int(source_b["last_character_index"])

        intersection = max(0, min(end_a, end_b) - max(start_a, start_b))
        union = (end_a - start_a) + (end_b - start_b) - intersection

        return intersection / union if union > 0 else 0.0

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        k_values: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        """Compute Recall@K against a reference dataset.

        Args:
            student_search_results_path: Path to predicted results JSON.
            dataset_path: Path to reference dataset JSON.
            k_values: Cutoff ranks for computing Recall@K.
        """
        target_k = k_values if k_values is not None else self.DEFAULT_K_VALUES

        try:
            with open(
                student_search_results_path, "r", encoding="utf-8"
            ) as f:
                student_data = json.load(f)

            with open(dataset_path, "r", encoding="utf-8") as f:
                dataset = json.load(f)
        except Exception as e:
            print(f"Error loading files: {e}")
            return {}

        results_map: Dict[str, List[Dict[str, Any]]] = {
            item["question_id"]: item["retrieved_sources"]
            for item in student_data.get("search_results", [])
        }
        recall_scores: Dict[int, List[float]] = {k: [] for k in target_k}

        for question in dataset.get("rag_questions", []):
            correct_sources = question.get("sources", [])
            if not correct_sources:
                continue

            found_sources = results_map.get(question["question_id"], [])

            for k in target_k:
                matched_count = 0
                for correct_source in correct_sources:
                    if any(
                        self.calculate_iou(found_source, correct_source)
                        >= self.iou_threshold
                        for found_source in found_sources[:k]
                    ):
                        matched_count += 1
                recall_scores[k].append(
                    matched_count / len(correct_sources)
                )

        final_results = {
            f"Recall@{k}": (
                sum(scores) / len(scores) if scores else 0.0
            )
            for k, scores in recall_scores.items()
        }

        print(" ".join(
            f"{key}: {value:.3f}"
            for key, value in final_results.items()
        ))

        return final_results


default_evaluator = Evaluator()


def calculate_iou(
    source_a: Dict[str, Any], source_b: Dict[str, Any]
) -> float:
    """Legacy helper to calculate IoU between two source spans.

    Args:
        source_a: First source span.
        source_b: Second source span.
    """
    return default_evaluator.calculate_iou(source_a, source_b)


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
    k_values: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Legacy entry point to evaluate search results.

    Args:
        student_search_results_path: Path to predicted results JSON.
        dataset_path: Path to reference dataset JSON.
        k_values: List of k thresholds for Recall@k.
    """
    evaluator = Evaluator()
    return evaluator.evaluate(
        student_search_results_path,
        dataset_path,
        k_values,
    )
