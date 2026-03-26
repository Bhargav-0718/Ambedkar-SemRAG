"""
Modified RAGAS Evaluator for SemRAG

This evaluator checks if ground truth answers are present in retrieved chunks.
No LLM answer generation - purely chunk validation.

Metrics (all equally weighted):
1. Relevance: Are retrieved chunks relevant to the query?
2. Faithfulness: Do chunks contain the ground truth answer?
3. Context Recall: What % of GT content is covered in chunks?
4. Answer Correctness: Binary - is GT found in chunks?
5. Overall Score: Mean of all metrics
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import sys
from datetime import datetime
from xml.sax.saxutils import escape

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHUNKS_FILE, EMBEDDING_MODEL, GOOGLE_API_KEY
from src.retrieval.embedder import Embedder
from evaluation.run_retrieval_for_questions import initialize_retriever, get_retrieval_for_question

try:
    from google import genai
except ImportError:
    raise SystemExit("google-genai is required")

# Paths
EVAL_DIR = Path(__file__).parent
QUESTIONS_FILE = EVAL_DIR / "datasets" / "retrieval_questions.json"
GROUND_TRUTH_FILE = EVAL_DIR / "datasets" / "ground_truth_chunks.json"
RETRIEVAL_RUNS_FILE = EVAL_DIR / "results" / "retrieval_runs.json"
CHUNK_EMBEDDINGS_FILE = PROJECT_ROOT / "data" / "entities" / "chunk_embeddings.pkl"
RESULTS_DIR = EVAL_DIR / "results"


class RAGASEvaluatorModified:
    """Modified RAGAS evaluator - checks if GT is in retrieved chunks."""
    
    def __init__(self, embedder: Embedder, retriever, include_chunk_text: bool = False):
        """Initialize evaluator.
        
        Args:
            embedder: Embedder instance
            retriever: SemRAG retriever instance
            include_chunk_text: If True, include full chunk text in results
        """
        self.embedder = embedder
        self.retriever = retriever
        self.include_chunk_text = include_chunk_text
        self.questions = self._load_questions()
        self.ground_truth = self._load_ground_truth()
        self.chunks = self._load_chunks()
        self.chunk_embeddings = self._load_embeddings()
        
        print(f"[OK] Loaded {len(self.questions)} questions")
        print(f"[OK] Loaded {len(self.ground_truth)} ground truth entries")
        print(f"[OK] Loaded {len(self.chunks)} chunks")
        print(f"[OK] Loaded {len(self.chunk_embeddings)} chunk embeddings")
        print(f"[OK] Include chunk text: {include_chunk_text}")
    
    def _load_questions(self) -> List[Dict]:
        """Load retrieval questions."""
        with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _load_ground_truth(self) -> Dict[str, Dict]:
        """Load ground truth chunks."""
        with open(GROUND_TRUTH_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {item['question_id']: item for item in data}
    
    def _load_chunks(self) -> Dict[str, str]:
        """Load all chunks."""
        with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {chunk['chunk_id']: chunk['text'] for chunk in data}
    
    def _load_embeddings(self) -> Dict[str, np.ndarray]:
        """Load precomputed chunk embeddings."""
        with open(CHUNK_EMBEDDINGS_FILE, 'rb') as f:
            embeddings = pickle.load(f)
        # Convert to numpy arrays
        return {k: np.array(v) if isinstance(v, list) else v for k, v in embeddings.items()}
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text."""
        emb = self.embedder(text)
        if isinstance(emb, list):
            emb = np.array(emb)
        return emb.reshape(1, -1)
    
    def _retrieve_chunks_for_question(self, query: str) -> List[str]:
        """Use actual SemRAG retrieval pipeline to get chunks."""
        return get_retrieval_for_question(self.retriever, query)
    
    def compute_relevance(self, query: str, chunk_ids: List[str]) -> float:
        """
        Relevance: Are retrieved chunks relevant to the query?
        
        Method: Compute average cosine similarity between query and each chunk.
        Score: 0-1 (higher = more relevant)
        """
        if not chunk_ids:
            return 0.0
        
        query_embedding = self._get_embedding(query)
        
        similarities = []
        for chunk_id in chunk_ids:
            if chunk_id in self.chunk_embeddings:
                chunk_emb = self.chunk_embeddings[chunk_id].reshape(1, -1)
                sim = cosine_similarity(query_embedding, chunk_emb)[0][0]
                similarities.append(float(sim))
        
        return np.mean(similarities) if similarities else 0.0
    
    def compute_faithfulness(self, gt_text: str, chunk_ids: List[str]) -> float:
        """
        Faithfulness: Do chunks contain the ground truth answer?
        
        Method: Compute max cosine similarity between GT and each chunk.
        Score: 0-1 (higher = GT is more present in chunks)
        """
        if not chunk_ids or not gt_text:
            return 0.0
        
        gt_embedding = self._get_embedding(gt_text)
        
        similarities = []
        for chunk_id in chunk_ids:
            if chunk_id in self.chunk_embeddings:
                chunk_emb = self.chunk_embeddings[chunk_id].reshape(1, -1)
                sim = cosine_similarity(gt_embedding, chunk_emb)[0][0]
                similarities.append(float(sim))
        
        return max(similarities) if similarities else 0.0
    
    def compute_context_recall(self, gt_text: str, chunk_ids: List[str]) -> float:
        """
        Context Recall: What % of GT content is covered in retrieved chunks?
        
        Method: Check if any chunk has semantic similarity > 0.7 with GT.
        Score: 1.0 if GT found (sim > 0.7), else 0.0
        """
        if not chunk_ids or not gt_text:
            return 0.0
        
        faithfulness_score = self.compute_faithfulness(gt_text, chunk_ids)
        
        # If faithfulness > 0.7, consider GT fully recalled
        return 1.0 if faithfulness_score > 0.7 else 0.0
    
    def compute_answer_correctness(self, gt_text: str, chunk_ids: List[str]) -> float:
        """
        Answer Correctness: If chunks contain GT, is the content correct?
        
        Method: Binary - 1.0 if faithfulness > 0.7, else 0.0
        Score: 1.0 (correct) or 0.0 (incorrect)
        """
        if not chunk_ids or not gt_text:
            return 0.0
        
        faithfulness_score = self.compute_faithfulness(gt_text, chunk_ids)
        return 1.0 if faithfulness_score > 0.7 else 0.0
    
    def compute_overall_score(self, relevance: float, faithfulness: float, 
                             context_recall: float, answer_correctness: float) -> float:
        """
        Overall Score: Aggregate confidence across all metrics.
        
        Method: Mean of all 4 metrics.
        Score: 0-1 (overall quality of retrieved chunks)
        """
        return np.mean([relevance, faithfulness, context_recall, answer_correctness])
    
    def evaluate_question(self, question_id: str, question: str) -> Dict[str, Any]:
        """Evaluate a single question."""
        # Get ground truth
        gt_entry = self.ground_truth.get(question_id)
        if not gt_entry:
            return {
                'question_id': question_id,
                'error': 'No ground truth found',
                'metrics': {}
            }
        
        gt_text = ' '.join(gt_entry.get('ground_truth_texts', []))
        
        # Get retrieved chunks using actual SemRAG pipeline
        retrieved_chunk_ids = self._retrieve_chunks_for_question(question)
        
        if not retrieved_chunk_ids:
            return {
                'question_id': question_id,
                'question': question,
                'error': 'No retrieved chunks from SemRAG',
                'metrics': {
                    'relevance': 0.0,
                    'faithfulness': 0.0,
                    'context_recall': 0.0,
                    'answer_correctness': 0.0,
                    'overall_score': 0.0
                }
            }
        
        # Compute metrics
        relevance = self.compute_relevance(question, retrieved_chunk_ids)
        faithfulness = self.compute_faithfulness(gt_text, retrieved_chunk_ids)
        context_recall = self.compute_context_recall(gt_text, retrieved_chunk_ids)
        answer_correctness = self.compute_answer_correctness(gt_text, retrieved_chunk_ids)
        overall_score = self.compute_overall_score(relevance, faithfulness, context_recall, answer_correctness)
        
        result = {
            'question_id': question_id,
            'question': question,
            'retrieved_chunks_count': len(retrieved_chunk_ids),
            'retrieved_chunk_ids': retrieved_chunk_ids,
            'ground_truth_text': gt_text[:200] + '...' if len(gt_text) > 200 else gt_text,
            'metrics': {
                'relevance': round(relevance, 4),
                'faithfulness': round(faithfulness, 4),
                'context_recall': round(context_recall, 4),
                'answer_correctness': round(answer_correctness, 4),
                'overall_score': round(overall_score, 4)
            }
        }
        
        # Add chunk text if requested
        if self.include_chunk_text:
            result['retrieved_chunks'] = []
            for chunk_id in retrieved_chunk_ids:
                chunk_text = self.chunks.get(chunk_id, '')
                result['retrieved_chunks'].append({
                    'chunk_id': chunk_id,
                    'text': chunk_text,
                    'text_length': len(chunk_text)
                })
        
        return result
    
    def evaluate_all(self) -> Dict[str, Any]:
        """Evaluate all questions."""
        results = []
        
        print("\n[Evaluating all questions...]")
        for question in tqdm(self.questions, desc="Evaluating"):
            question_id = question['question_id']
            question_text = question['question']
            result = self.evaluate_question(question_id, question_text)
            results.append(result)
        
        # Compute aggregate statistics
        all_metrics = {
            'relevance': [],
            'faithfulness': [],
            'context_recall': [],
            'answer_correctness': [],
            'overall_score': []
        }
        
        for result in results:
            if 'metrics' in result and result['metrics']:
                for metric_name in all_metrics.keys():
                    if metric_name in result['metrics']:
                        all_metrics[metric_name].append(result['metrics'][metric_name])
        
        aggregate_stats = {}
        for metric_name, values in all_metrics.items():
            if values:
                aggregate_stats[metric_name] = {
                    'mean': round(np.mean(values), 4),
                    'median': round(np.median(values), 4),
                    'std': round(np.std(values), 4),
                    'min': round(min(values), 4),
                    'max': round(max(values), 4),
                    'pass_rate': round(sum(1 for v in values if v > 0.7) / len(values), 4)
                }
        
        return {
            'evaluation_metadata': {
                'timestamp': datetime.now().isoformat(),
                'total_questions': len(self.questions),
                'evaluator': 'RAGAS Modified',
                'description': 'Modified RAGAS evaluator checking if GT is in retrieved chunks'
            },
            'per_question_results': results,
            'aggregate_statistics': aggregate_stats
        }

    def generate_pdf_report(self, results: Dict[str, Any], output_file: Path):
        """Generate non-technical PDF report from evaluation results."""
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.enums import TA_LEFT
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        except ImportError:
            raise SystemExit("reportlab is required. Install it with: pip install reportlab")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(output_file),
            pagesize=A4,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        styles = getSampleStyleSheet()
        heading_style = ParagraphStyle(
            name="QuestionHeading",
            parent=styles["Heading2"],
            fontSize=13,
            leading=16,
            spaceAfter=8,
            alignment=TA_LEFT,
        )
        section_style = ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading3"],
            fontSize=11,
            leading=14,
            spaceBefore=6,
            spaceAfter=4,
            alignment=TA_LEFT,
        )
        body_style = ParagraphStyle(
            name="BodyTextWrap",
            parent=styles["BodyText"],
            fontSize=10,
            leading=13,
            spaceAfter=4,
            alignment=TA_LEFT,
        )

        story = []

        for result in results.get("per_question_results", []):
            question_text = result.get("question", "")
            question_id = result.get("question_id", "")

            gt_entry = self.ground_truth.get(question_id, {})
            full_ground_truth = " ".join(gt_entry.get("ground_truth_texts", []))
            if not full_ground_truth:
                full_ground_truth = result.get("ground_truth_text", "")

            story.append(Paragraph("---", body_style))
            story.append(Spacer(1, 4))

            story.append(Paragraph(f"Question: {escape(question_text)}", heading_style))
            story.append(Spacer(1, 6))

            story.append(Paragraph("Ground Truth:", section_style))
            gt_text = escape(full_ground_truth).replace("\n", "<br/>")
            story.append(Paragraph(gt_text, body_style))
            story.append(Spacer(1, 8))

            story.append(Paragraph("Retrieved Chunks:", section_style))
            chunk_ids = result.get("retrieved_chunk_ids", [])
            for index, chunk_id in enumerate(chunk_ids, 1):
                raw_chunk = self.chunks.get(chunk_id, "")
                chunk_text = escape(raw_chunk).replace("\n", "<br/>")
                story.append(Paragraph(f"Chunk {index}: {chunk_text}", body_style))
                story.append(Spacer(1, 4))

            metrics = result.get("metrics", {})
            story.append(Paragraph("Metrics:", section_style))
            story.append(Paragraph(f"Relevance: {metrics.get('relevance', '')}", body_style))
            story.append(Paragraph(f"Faithfulness: {metrics.get('faithfulness', '')}", body_style))
            story.append(Paragraph(f"Context Recall: {metrics.get('context_recall', '')}", body_style))
            story.append(Paragraph(f"Answer Correctness: {metrics.get('answer_correctness', '')}", body_style))
            story.append(Paragraph(f"Overall Score: {metrics.get('overall_score', '')}", body_style))
            story.append(Spacer(1, 10))

        story.append(Paragraph("---", body_style))
        story.append(Spacer(1, 8))
        story.append(Paragraph("Combined Metrics (All Questions)", heading_style))
        story.append(Spacer(1, 6))

        aggregate_stats = results.get("aggregate_statistics", {})
        metric_order = [
            "relevance",
            "faithfulness",
            "context_recall",
            "answer_correctness",
            "overall_score",
        ]

        for metric_name in metric_order:
            metric_data = aggregate_stats.get(metric_name, {})
            if not metric_data:
                continue

            title = metric_name.replace("_", " ").title()
            story.append(Paragraph(f"{title}:", section_style))
            story.append(Paragraph(f"Mean: {metric_data.get('mean', '')}", body_style))
            story.append(Paragraph(f"Median: {metric_data.get('median', '')}", body_style))
            story.append(Paragraph(f"Std: {metric_data.get('std', '')}", body_style))
            story.append(Paragraph(f"Min: {metric_data.get('min', '')}", body_style))
            story.append(Paragraph(f"Max: {metric_data.get('max', '')}", body_style))
            story.append(Paragraph(f"Pass Rate: {metric_data.get('pass_rate', '')}", body_style))
            story.append(Spacer(1, 6))

        doc.build(story)
    
    def save_results(self, results: Dict[str, Any], output_file: Path = None, generate_pdf: bool = False):
        """Save evaluation results."""
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = RESULTS_DIR / f"ragas_modified_evaluation_{timestamp}.json"
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n[OK] Results saved to: {output_file}")

        if generate_pdf:
            timestamp_suffix = output_file.stem.replace("ragas_modified_evaluation_", "")
            pdf_output_file = output_file.parent / f"ragas_modified_report_{timestamp_suffix}.pdf"
            self.generate_pdf_report(results, pdf_output_file)
            print(f"[OK] PDF report saved to: {pdf_output_file}")
        
        # Print summary
        print("\n" + "="*60)
        print("RAGAS MODIFIED EVALUATION SUMMARY")
        print("="*60)
        
        stats = results['aggregate_statistics']
        for metric_name, metric_stats in stats.items():
            print(f"\n{metric_name.upper()}:")
            print(f"  Mean:      {metric_stats['mean']:.4f}")
            print(f"  Median:    {metric_stats['median']:.4f}")
            print(f"  Std Dev:   {metric_stats['std']:.4f}")
            print(f"  Min:       {metric_stats['min']:.4f}")
            print(f"  Max:       {metric_stats['max']:.4f}")
            print(f"  Pass Rate: {metric_stats['pass_rate']:.2%} (score > 0.7)")
        
        print("\n" + "="*60)


def main():
    # Ask user if they want chunk text included
    print("\n" + "="*60)
    print("RAGAS MODIFIED EVALUATION")
    print("="*60)
    print("\nChoose report mode:")
    print("  1. JSON only (chunk IDs only)")
    print("  2. JSON only (with full chunk text)")
    print("  3. JSON + PDF (with full chunk text)")
    
    choice = input("\nEnter choice (1/2/3, default=1): ").strip() or "1"
    include_chunk_text = choice in {"2", "3"}
    generate_pdf = (choice == "3")
    
    if choice == "3":
        mode_text = "JSON + PDF with full chunk text"
    elif choice == "2":
        mode_text = "JSON only with full chunk text"
    else:
        mode_text = "JSON only with chunk IDs"

    print(f"\n[*] Mode: {mode_text}")
    print("[*] Initializing components...")

    if not (GOOGLE_API_KEY or "").strip():
        raise SystemExit(
            "GOOGLE_API_KEY is missing. Set it in a .env file at the project root "
            "(GOOGLE_API_KEY=your_key) or export it in your shell, then run again."
        )

    # Initialize embedder
    client = genai.Client(api_key=GOOGLE_API_KEY)
    embedder = Embedder(genai_client=client, model=EMBEDDING_MODEL, trace_langfuse=False)
    
    # Initialize retriever using API
    print("[*] Initializing SemRAG retriever...")
    retriever = initialize_retriever(embedder)
    print("[OK] Retriever ready\n")
    
    # Initialize evaluator
    evaluator = RAGASEvaluatorModified(embedder, retriever, include_chunk_text=include_chunk_text)
    
    # Run evaluation
    results = evaluator.evaluate_all()
    
    # Save results
    evaluator.save_results(results, generate_pdf=generate_pdf)


if __name__ == '__main__':
    main()
