"""
Answer Generator - Generates answers using different search strategies.

This module provides a clean interface for generating answers from different
retrieval strategies (local, global, hybrid) using LLM with Langfuse observability.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add src directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import GOOGLE_API_KEY, EMBEDDING_MODEL, PROMPTS_DIR

# Configure logging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import Langfuse for observability
try:
    from src.utils.langfuse_client import get_langfuse_client
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False

# Try to import Google GenAI
try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    logger.error("google-genai not available. Install with: pip install google-genai")
    GENAI_AVAILABLE = False


class PromptTemplates:
    """Manages prompt templates for different search strategies."""
    
    def __init__(self, template_dir: Optional[Path] = None):
        """Initialize prompt templates.
        
        Args:
            template_dir: Directory containing prompt template files
        """
        if template_dir is None:
            template_dir = PROMPTS_DIR
        
        self.template_dir = template_dir
        self._templates = {}
        self._load_templates()
    
    def _load_templates(self):
        """Load all prompt templates from files."""
        template_files = {
            "local_search": "answer_generator_local_search.txt",
            "global_search": "answer_generator_global_search.txt",
            "hybrid_search": "answer_generator_hybrid_search.txt",
            "ambedkarite": "answer_generator_pro_bjp.txt",
        }
        
        for key, filename in template_files.items():
            path = self.template_dir / filename
            if path.exists():
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        self._templates[key] = f.read()
                    logger.debug(f"Loaded template: {key}")
                except Exception as e:
                    logger.warning(f"Failed to load template {key}: {e}")
                    self._templates[key] = self._get_default_template(key)
            else:
                logger.debug(f"Template file not found: {path}, using default")
                self._templates[key] = self._get_default_template(key)
    
    def _get_default_template(self, key: str) -> str:
        """Get default template for a given key.
        
        Args:
            key: Template key
            
        Returns:
            Default template string
        """
        if key == "local_search":
            return """You are a helpful assistant answering questions about Indian constitutional and governance matters from an Ambedkarite perspective.

Question: {question}

Relevant entities: {entities}

Context from local sources:
{context}

Please provide a comprehensive answer based on the provided context. Focus on constitutional rights, social equality, and governance principles."""
        
        elif key == "global_search":
            return """You are a helpful assistant answering questions about Indian constitutional and governance matters from an Ambedkarite perspective.

Question: {question}

Context from community analysis:
{context}

Please provide a comprehensive answer based on the provided community analysis and summaries."""
        
        elif key == "hybrid_search":
            return """You are a helpful assistant answering questions about Indian constitutional and governance matters from an Ambedkarite perspective.

Question: {question}

Relevant entities: {entities}

Detailed context (local sources):
{local_context}

High-level context (community summaries):
{global_context}

Please provide a comprehensive answer synthesizing both detailed and high-level perspectives."""
        
        else:  # ambedkarite/bjp
            return """You are an expert on Dr. B.R. Ambedkar's constitutional and political philosophy, particularly regarding nationalism and governance in India.

Question: {question}

Relevant entities: {entities}

Context:
{context}

Please provide a detailed answer based on Dr. Ambedkar's writings and Ambedkarite constitutional nationalism perspective."""
    
    def format_local_search(
        self,
        question: str,
        context: List[str],
        entities: List[str]
    ) -> str:
        """Format prompt for local search (entity-based).
        
        Args:
            question: User question
            context: Context chunks
            entities: Relevant entities
            
        Returns:
            Formatted prompt string
        """
        template = self._templates.get("local_search", self._get_default_template("local_search"))
        context_str = "\n---\n".join(context) if context else "No context available"
        entities_str = ", ".join(entities) if entities else "None identified"
        
        return template.format(
            question=question,
            context=context_str,
            entities=entities_str
        )
    
    def format_global_search(
        self,
        question: str,
        community_summaries: List[str]
    ) -> str:
        """Format prompt for global search (community-based).
        
        Args:
            question: User question
            community_summaries: Community summaries
            
        Returns:
            Formatted prompt string
        """
        template = self._templates.get("global_search", self._get_default_template("global_search"))
        context_str = "\n---\n".join(community_summaries) if community_summaries else "No summaries available"
        
        return template.format(
            question=question,
            context=context_str
        )
    
    def format_hybrid_search(
        self,
        question: str,
        local_context: List[str],
        global_context: List[str],
        entities: List[str]
    ) -> str:
        """Format prompt for hybrid search.
        
        Args:
            question: User question
            local_context: Local search context chunks
            global_context: Global search community summaries
            entities: Relevant entities
            
        Returns:
            Formatted prompt string
        """
        template = self._templates.get("hybrid_search", self._get_default_template("hybrid_search"))
        local_str = "\n---\n".join(local_context) if local_context else "No local context available"
        global_str = "\n---\n".join(global_context) if global_context else "No global context available"
        entities_str = ", ".join(entities) if entities else "None identified"
        
        return template.format(
            question=question,
            local_context=local_str,
            global_context=global_str,
            entities=entities_str
        )
    
    def format_ambedkarite(
        self,
        question: str,
        context: List[str],
        entities: List[str]
    ) -> str:
        """Format prompt for Ambedkarite constitutional nationalism perspective.
        
        Args:
            question: User question
            context: Context chunks
            entities: Relevant entities
            
        Returns:
            Formatted prompt string
        """
        template = self._templates.get("ambedkarite", self._get_default_template("ambedkarite"))
        context_str = "\n---\n".join(context) if context else "No context available"
        entities_str = ", ".join(entities) if entities else "None identified"
        
        return template.format(
            question=question,
            context=context_str,
            entities=entities_str
        )


class AnswerGenerator:
    """Generate answers using different search strategies with LLM."""
    
    def __init__(
        self,
        genai_client,
        model: str = "gemini-2.5-flash-lite",
        trace_langfuse: bool = True,
        prompt_template_dir: Optional[Path] = None
    ):
        """Initialize answer generator.
        
        Args:
            genai_client: Google GenAI client instance
            model: LLM model name
            trace_langfuse: Whether to trace calls to Langfuse
            prompt_template_dir: Directory with prompt templates
        """
        self.genai_client = genai_client
        self.model = model
        self.trace_langfuse = trace_langfuse and LANGFUSE_AVAILABLE
        self.langfuse_client = None
        self.prompts = PromptTemplates(prompt_template_dir)
        
        if self.trace_langfuse:
            try:
                self.langfuse_client = get_langfuse_client()
                logger.info("Langfuse enabled for answer generation")
            except Exception as e:
                logger.warning(f"Failed to get Langfuse client: {e}")
                self.trace_langfuse = False
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        return len(text) // 3 + 1
    
    def _generate_with_langfuse(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> str:
        """Generate answer with Langfuse tracing.
        
        Args:
            prompt: Prompt for LLM
            temperature: Temperature for generation
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated answer
        """
        try:
            # Estimate tokens
            input_tokens = self._estimate_tokens(prompt)
            
            # Generate with GenAI
            response = self.genai_client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens
                }
            )
            
            answer = response.text
            output_tokens = self._estimate_tokens(answer)
            
            # Log to Langfuse using the correct API
            self.langfuse_client.trace_llm_call(
                operation="answer_generation",
                model=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                metadata={
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
            )
            
            return answer
        
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise
    
    def _generate_without_langfuse(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> str:
        """Generate answer without Langfuse tracing.
        
        Args:
            prompt: Prompt for LLM
            temperature: Temperature for generation
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated answer
        """
        response = self.genai_client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "temperature": temperature,
                "max_output_tokens": max_tokens
            }
        )
        
        return response.text
    
    def generate_local_answer(
        self,
        question: str,
        context_chunks: List[str],
        entities: List[str],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Dict[str, Any]:
        """Generate answer using local search (entity-based) context.
        
        Args:
            question: User question
            context_chunks: Retrieved context chunks
            entities: Relevant entities
            temperature: LLM temperature
            max_tokens: Max output tokens
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"Generating local search answer for: {question}")
        
        prompt = self.prompts.format_local_search(
            question=question,
            context=context_chunks,
            entities=entities
        )
        
        if self.trace_langfuse:
            answer = self._generate_with_langfuse(prompt, temperature, max_tokens)
        else:
            answer = self._generate_without_langfuse(prompt, temperature, max_tokens)
        
        return {
            "answer": answer,
            "search_type": "local",
            "num_chunks": len(context_chunks),
            "entities": entities,
            "context": context_chunks,
            "prompt_template": "local_search"
        }
    
    def generate_global_answer(
        self,
        question: str,
        community_summaries: List[str],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Dict[str, Any]:
        """Generate answer using global search (community-based) context.
        
        Args:
            question: User question
            community_summaries: Community summaries
            temperature: LLM temperature
            max_tokens: Max output tokens
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"Generating global search answer for: {question}")
        
        prompt = self.prompts.format_global_search(
            question=question,
            community_summaries=community_summaries
        )
        
        if self.trace_langfuse:
            answer = self._generate_with_langfuse(prompt, temperature, max_tokens)
        else:
            answer = self._generate_without_langfuse(prompt, temperature, max_tokens)
        
        return {
            "answer": answer,
            "search_type": "global",
            "num_communities": len(community_summaries),
            "community_summaries": community_summaries,
            "context": community_summaries,
            "prompt_template": "global_search"
        }
    
    def generate_hybrid_answer(
        self,
        question: str,
        local_context: List[str],
        global_context: List[str],
        entities: List[str],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Dict[str, Any]:
        """Generate answer using hybrid search context.
        
        Args:
            question: User question
            local_context: Local search context chunks
            global_context: Global search community summaries
            entities: Relevant entities
            temperature: LLM temperature
            max_tokens: Max output tokens
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"Generating hybrid search answer for: {question}")
        
        prompt = self.prompts.format_hybrid_search(
            question=question,
            local_context=local_context,
            global_context=global_context,
            entities=entities
        )
        
        if self.trace_langfuse:
            answer = self._generate_with_langfuse(prompt, temperature, max_tokens)
        else:
            answer = self._generate_without_langfuse(prompt, temperature, max_tokens)
        
        return {
            "answer": answer,
            "search_type": "hybrid",
            "num_local_chunks": len(local_context),
            "num_global_communities": len(global_context),
            "entities": entities,
            "local_context": local_context,
            "global_context": global_context,
            "context": local_context,  # Prioritize chunks
            "prompt_template": "hybrid_search"
        }
    
    def generate_answer(
        self,
        question: str,
        retrieval_results: Dict[str, Any],
        search_type: str = "hybrid",
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> Dict[str, Any]:
        """Generate answer based on retrieval results and search type.
        
        Args:
            question: User question
            retrieval_results: Results from retrieval system
            search_type: Type of search (local, global, or hybrid)
            temperature: LLM temperature
            max_tokens: Max output tokens
            
        Returns:
            Dictionary with answer and metadata
        """
        if search_type == "local":
            return self.generate_local_answer(
                question=question,
                context_chunks=retrieval_results.get("chunks", []),
                entities=retrieval_results.get("entities", []),
                temperature=temperature,
                max_tokens=max_tokens
            )
        elif search_type == "global":
            return self.generate_global_answer(
                question=question,
                community_summaries=retrieval_results.get("community_summaries", []),
                temperature=temperature,
                max_tokens=max_tokens
            )
        else:  # hybrid
            return self.generate_hybrid_answer(
                question=question,
                local_context=retrieval_results.get("local_chunks", []),
                global_context=retrieval_results.get("global_summaries", []),
                entities=retrieval_results.get("entities", []),
                temperature=temperature,
                max_tokens=max_tokens
            )
    
    def flush_langfuse(self):
        """Flush pending Langfuse traces to cloud."""
        if self.langfuse_client:
            try:
                self.langfuse_client.flush()
                logger.info("Langfuse traces flushed successfully")
            except Exception as e:
                logger.warning(f"Failed to flush Langfuse: {e}")


def test_answer_generator():
    """Test the answer generator with sample retrieval results."""
    
    print("\n" + "=" * 70)
    print("ANSWER GENERATOR TEST")
    print("=" * 70)
    
    if not GOOGLE_API_KEY:
        print("Error: GOOGLE_API_KEY not set in environment")
        return
    
    # Initialize
    print("\nInitializing Answer Generator...")
    genai_client = genai.Client(api_key=GOOGLE_API_KEY)
    
    generator = AnswerGenerator(
        genai_client=genai_client,
        model="gemini-2.5-flash-lite",
        trace_langfuse=True
    )
    
    print("✓ Generator initialized")
    
    # Sample retrieval results
    mock_results = {
        "chunks": [
            "Caste is a system of social stratification where membership is confined to those born of members.",
            "Dr. B.R. Ambedkar defined caste as a social group with hereditary membership and marriage restrictions.",
            "The caste system divides men into separate communities in a graded social hierarchy."
        ],
        "community_summaries": [
            "Caste system analysis from Ambedkarite perspective emphasizing constitutional solutions.",
            "Social equality and fraternity as core principles against caste-based discrimination."
        ],
        "entities": ["Caste System", "Social Equality", "Dr. B.R. Ambedkar", "Constitutional Rights"]
    }
    
    query = "What is caste according to Dr. Ambedkar's writings?"
    
    print(f"\nQuery: {query}\n")
    
    # Test local search
    print("Testing LOCAL search answer generation...")
    local_result = generator.generate_local_answer(
        question=query,
        context_chunks=mock_results["chunks"],
        entities=mock_results["entities"]
    )
    print("\nLocal Answer:")
    print("-" * 70)
    print(local_result["answer"])
    
    # Test global search
    print("\n\nTesting GLOBAL search answer generation...")
    global_result = generator.generate_global_answer(
        question=query,
        community_summaries=mock_results["community_summaries"]
    )
    print("\nGlobal Answer:")
    print("-" * 70)
    print(global_result["answer"])
    
    # Test hybrid search
    print("\n\nTesting HYBRID search answer generation...")
    hybrid_result = generator.generate_hybrid_answer(
        question=query,
        local_context=mock_results["chunks"],
        global_context=mock_results["community_summaries"],
        entities=mock_results["entities"]
    )
    print("\nHybrid Answer:")
    print("-" * 70)
    print(hybrid_result["answer"])
    
    # Flush Langfuse
    print("\n" + "=" * 70)
    generator.flush_langfuse()
    print("Test complete!")


if __name__ == "__main__":
    test_answer_generator()
