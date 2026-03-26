"""
Retrieval evaluation metrics for SemRAG (used by retrieval_pipeline).

Extracted from the integration package so core retrieval stays self-contained.
"""

import logging
from typing import Dict, List, Any, Tuple, Callable, Optional
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    """Evaluate retrieval quality with metrics and confusion matrix."""

    def __init__(
        self,
        relevance_threshold: float = 0.5,
        high_confidence_threshold: float = 0.7,
        medium_confidence_threshold: float = 0.5,
        embedding_function: Optional[Callable] = None
    ):
        self.relevance_threshold = relevance_threshold
        self.high_confidence_threshold = high_confidence_threshold
        self.medium_confidence_threshold = medium_confidence_threshold
        self.embedding_function = embedding_function

    def get_confidence_level(self, score: float) -> str:
        if score >= self.high_confidence_threshold:
            return "HIGH"
        elif score >= self.medium_confidence_threshold:
            return "MEDIUM"
        else:
            return "LOW"

    def evaluate_chunks(
        self,
        retrieved_chunks: List[str],
        chunk_scores: List[Tuple[str, float]],
        top_k: int = 5
    ) -> Dict[str, Any]:
        if not chunk_scores:
            return {
                "num_retrieved": 0,
                "average_confidence": 0.0,
                "confidence_distribution": {},
                "chunks_with_confidence": [],
                "high_confidence_count": 0,
                "medium_confidence_count": 0,
                "low_confidence_count": 0,
            }

        top_results = chunk_scores[:top_k]

        confidences = []
        confidence_distribution = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        chunks_with_confidence = []

        for i, (chunk_id, score) in enumerate(top_results):
            confidence_level = self.get_confidence_level(score)
            confidence_distribution[confidence_level] += 1
            confidences.append(score)

            chunks_with_confidence.append({
                "rank": i + 1,
                "chunk_id": chunk_id,
                "confidence_score": round(float(score), 4),
                "confidence_level": confidence_level,
            })

        avg_confidence = np.mean(confidences) if confidences else 0.0

        return {
            "num_retrieved": len(top_results),
            "average_confidence": round(float(avg_confidence), 4),
            "confidence_distribution": confidence_distribution,
            "chunks_with_confidence": chunks_with_confidence,
            "high_confidence_count": confidence_distribution["HIGH"],
            "medium_confidence_count": confidence_distribution["MEDIUM"],
            "low_confidence_count": confidence_distribution["LOW"],
        }

    def evaluate_communities(
        self,
        community_scores: List[Tuple[int, float]],
        top_k: int = 3
    ) -> Dict[str, Any]:
        if not community_scores:
            return {
                "num_retrieved": 0,
                "average_confidence": 0.0,
                "confidence_distribution": {},
                "communities_with_confidence": [],
                "high_confidence_count": 0,
                "medium_confidence_count": 0,
                "low_confidence_count": 0,
            }

        top_results = community_scores[:top_k]

        confidences = []
        confidence_distribution = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        communities_with_confidence = []

        for i, (comm_id, score) in enumerate(top_results):
            confidence_level = self.get_confidence_level(score)
            confidence_distribution[confidence_level] += 1
            confidences.append(score)

            communities_with_confidence.append({
                "rank": i + 1,
                "community_id": int(comm_id),
                "confidence_score": round(float(score), 4),
                "confidence_level": confidence_level,
            })

        avg_confidence = np.mean(confidences) if confidences else 0.0

        return {
            "num_retrieved": len(top_results),
            "average_confidence": round(float(avg_confidence), 4),
            "confidence_distribution": confidence_distribution,
            "communities_with_confidence": communities_with_confidence,
            "high_confidence_count": confidence_distribution["HIGH"],
            "medium_confidence_count": confidence_distribution["MEDIUM"],
            "low_confidence_count": confidence_distribution["LOW"],
        }

    def compute_semantic_similarity(
        self,
        query: str,
        texts: List[str]
    ) -> List[float]:
        if not self.embedding_function or not texts:
            return [0.5] * len(texts)

        try:
            query_embedding = np.array(self.embedding_function(query)).reshape(1, -1)
            similarities = []

            for text in texts:
                text_embedding = np.array(self.embedding_function(text)).reshape(1, -1)
                similarity = cosine_similarity(query_embedding, text_embedding)[0][0]
                similarity = max(0.0, min(1.0, similarity))
                similarities.append(similarity)

            return similarities
        except Exception as e:
            logger.warning(f"Error computing semantic similarity: {e}")
            return [0.5] * len(texts)

    def create_confusion_matrix(
        self,
        local_scores: List[float],
        global_scores: List[float],
        entity_count: int = None,
        query: str = None,
        retrieved_texts: Dict[str, List[str]] = None
    ) -> Dict[str, Any]:
        if not retrieved_texts:
            retrieved_texts = {}

        chunk_texts = retrieved_texts.get("chunks", [])
        summary_texts = retrieved_texts.get("summaries", [])

        if query and self.embedding_function and (chunk_texts or summary_texts):
            chunk_sims = self.compute_semantic_similarity(query, chunk_texts) if chunk_texts else []
            summary_sims = self.compute_semantic_similarity(query, summary_texts) if summary_texts else []

            local_truth = [1 if sim >= 0.6 else 0 for sim in chunk_sims] if chunk_sims else []
            global_truth = [1 if sim >= 0.5 else 0 for sim in summary_sims] if summary_sims else []
        else:
            local_truth = [1 if s >= self.high_confidence_threshold else 0 for s in local_scores]
            global_truth = [1 if s >= self.high_confidence_threshold else 0 for s in global_scores]

        local_predictions = [1 if s >= self.relevance_threshold else 0 for s in local_scores]
        global_predictions = [1 if s >= self.relevance_threshold else 0 for s in global_scores]

        min_local_len = min(len(local_truth), len(local_predictions))
        min_global_len = min(len(global_truth), len(global_predictions))

        local_truth = local_truth[:min_local_len]
        local_predictions = local_predictions[:min_local_len]
        global_truth = global_truth[:min_global_len]
        global_predictions = global_predictions[:min_global_len]

        max_len = max(
            len(local_predictions) if local_predictions else 0,
            len(global_predictions) if global_predictions else 0
        )

        if max_len > 0:
            local_pred_padded = (local_predictions + [0] * max_len)[:max_len]
            global_pred_padded = (global_predictions + [0] * max_len)[:max_len]
            local_truth_padded = (local_truth + [0] * max_len)[:max_len]
            global_truth_padded = (global_truth + [0] * max_len)[:max_len]

            combined_predictions = [max(l, g) for l, g in zip(local_pred_padded, global_pred_padded)]
            combined_truth = [max(l, g) for l, g in zip(local_truth_padded, global_truth_padded)]
        else:
            combined_predictions = []
            combined_truth = []

        if len(local_predictions) > 0 and len(local_truth) > 0:
            cm_local = confusion_matrix(
                local_truth,
                local_predictions,
                labels=[0, 1]
            )
            local_metrics = self._get_metrics(local_truth, local_predictions)
        else:
            cm_local = np.array([[0, 0], [0, 0]])
            local_metrics = {}

        if len(global_predictions) > 0 and len(global_truth) > 0:
            cm_global = confusion_matrix(
                global_truth,
                global_predictions,
                labels=[0, 1]
            )
            global_metrics = self._get_metrics(global_truth, global_predictions)
        else:
            cm_global = np.array([[0, 0], [0, 0]])
            global_metrics = {}

        if len(combined_predictions) > 0 and len(combined_truth) > 0 and len(combined_predictions) == len(combined_truth):
            cm_combined = confusion_matrix(
                combined_truth,
                combined_predictions,
                labels=[0, 1]
            )
            combined_metrics = self._get_metrics(combined_truth, combined_predictions)
        else:
            cm_combined = np.array([[0, 0], [0, 0]])
            combined_metrics = {}

        return {
            "local_search": {
                "confusion_matrix": {
                    "tn": int(cm_local[0, 0]),
                    "fp": int(cm_local[0, 1]),
                    "fn": int(cm_local[1, 0]),
                    "tp": int(cm_local[1, 1]),
                },
                "metrics": local_metrics,
            },
            "global_search": {
                "confusion_matrix": {
                    "tn": int(cm_global[0, 0]),
                    "fp": int(cm_global[0, 1]),
                    "fn": int(cm_global[1, 0]),
                    "tp": int(cm_global[1, 1]),
                },
                "metrics": global_metrics,
            },
            "hybrid_search": {
                "confusion_matrix": {
                    "tn": int(cm_combined[0, 0]),
                    "fp": int(cm_combined[0, 1]),
                    "fn": int(cm_combined[1, 0]),
                    "tp": int(cm_combined[1, 1]),
                },
                "metrics": combined_metrics,
            },
            "entity_count": entity_count or 0,
        }

    def _get_metrics(self, y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
        try:
            if not y_true or not y_pred:
                return {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1_score": 0.0,
                    "accuracy": 0.0,
                }

            metrics = {}
            metrics["precision"] = round(float(precision_score(y_true, y_pred, zero_division=1)), 4)
            metrics["recall"] = round(float(recall_score(y_true, y_pred, zero_division=1)), 4)
            metrics["f1_score"] = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
            metrics["accuracy"] = round(sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true), 4)

            return metrics
        except Exception as e:
            logger.warning(f"Error computing metrics: {e}")
            return {
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "accuracy": 0.0,
            }


def format_evaluation_report(
    query: str,
    chunk_eval: Dict[str, Any],
    community_eval: Dict[str, Any],
    confusion_matrix: Dict[str, Any],
    mode: str = "hybrid"
) -> str:
    """Format evaluation metrics as readable report."""
    report = []
    report.append("\n" + "=" * 70)
    report.append("RETRIEVAL EVALUATION REPORT")
    report.append("=" * 70)
    report.append(f"Query: {query}")
    report.append(f"Search Mode: {mode.upper()}")

    if chunk_eval.get("num_retrieved", 0) > 0:
        report.append("\n" + "-" * 70)
        report.append("CHUNK RETRIEVAL CONFIDENCE")
        report.append("-" * 70)
        report.append(f"Chunks Retrieved: {chunk_eval['num_retrieved']}")
        report.append(f"Average Confidence Score: {chunk_eval['average_confidence']}")
        report.append(f"Confidence Distribution: {chunk_eval['confidence_distribution']}")
        report.append("\nChunk Details:")
        for chunk in chunk_eval.get("chunks_with_confidence", []):
            report.append(
                f"  [{chunk['rank']}] ID: {chunk['chunk_id']} | "
                f"Score: {chunk['confidence_score']} | "
                f"Level: {chunk['confidence_level']}"
            )

    if community_eval.get("num_retrieved", 0) > 0:
        report.append("\n" + "-" * 70)
        report.append("COMMUNITY RETRIEVAL CONFIDENCE")
        report.append("-" * 70)
        report.append(f"Communities Retrieved: {community_eval['num_retrieved']}")
        report.append(f"Average Confidence Score: {community_eval['average_confidence']}")
        report.append(f"Confidence Distribution: {community_eval['confidence_distribution']}")
        report.append("\nCommunity Details:")
        for comm in community_eval.get("communities_with_confidence", []):
            report.append(
                f"  [{comm['rank']}] ID: {comm['community_id']} | "
                f"Score: {comm['confidence_score']} | "
                f"Level: {comm['confidence_level']}"
            )

    report.append("\n" + "-" * 70)
    report.append("CONFUSION MATRIX & METRICS")
    report.append("-" * 70)

    mode_map = {
        "local": "local_search",
        "global": "global_search",
        "hybrid": "hybrid_search"
    }
    matrix_key = mode_map.get(mode.lower(), "hybrid_search")

    if matrix_key in confusion_matrix:
        data = confusion_matrix[matrix_key]
        cm = data["confusion_matrix"]
        metrics = data["metrics"]

        report.append(f"\n{mode.upper()} SEARCH:")
        report.append(f"  Confusion Matrix:")
        report.append(f"    TN: {cm['tn']:4d}  |  FP: {cm['fp']:4d}")
        report.append(f"    FN: {cm['fn']:4d}  |  TP: {cm['tp']:4d}")

        if metrics:
            report.append(f"  Metrics:")
            report.append(f"    Precision: {metrics.get('precision', 0.0):.4f}")
            report.append(f"    Recall:    {metrics.get('recall', 0.0):.4f}")
            report.append(f"    F1-Score:  {metrics.get('f1_score', 0.0):.4f}")
            report.append(f"    Accuracy:  {metrics.get('accuracy', 0.0):.4f}")

    report.append("\n" + "=" * 70)

    return "\n".join(report)
