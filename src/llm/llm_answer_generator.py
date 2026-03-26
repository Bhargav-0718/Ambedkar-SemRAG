"""
LLM Answer Generator - Integrates retrieval results with prompts to generate answers.

Takes retrieved context from test_retrieval.py and generates answers using Google GenAI
with Langfuse observability tracking.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional

# Add src directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    PROMPTS_DIR,
)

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
    sys.exit(1)


class LLMAnswerGenerator:
    """Generate answers using LLM with retrieved context and prompt templates."""
    
    def __init__(
        self,
        genai_client,
        model: str = "gemini-2.5-flash-lite",
        prompt_path: Optional[Path] = None,
        trace_langfuse: bool = True
    ):
        """Initialize answer generator.
        
        Args:
            genai_client: Google GenAI client instance
            model: LLM model name (e.g., 'gemini-pro', 'gemini-1.5-pro')
            prompt_path: Path to prompt template file
            trace_langfuse: Whether to trace LLM calls to Langfuse
        """
        self.genai_client = genai_client
        self.model = model
        self.trace_langfuse = trace_langfuse and LANGFUSE_AVAILABLE
        self.langfuse_client = None
        
        # Load prompt template
        if prompt_path is None:
            prompt_path = PROMPTS_DIR / "answer_generator_pro_bjp.txt"
        
        self.prompt_template = self._load_prompt(prompt_path)
        
        if self.trace_langfuse:
            try:
                self.langfuse_client = get_langfuse_client()
            except Exception as e:
                logger.warning(f"Failed to get Langfuse client: {e}")
                self.trace_langfuse = False
    
    def _load_prompt(self, prompt_path: Path) -> str:
        """Load prompt template from file.
        
        Args:
            prompt_path: Path to prompt file
            
        Returns:
            Prompt template string
        """
        try:
            with open(prompt_path, 'r', encoding='utf-8') as f:
                prompt = f.read()
            logger.info(f"Loaded prompt from {prompt_path}")
            return prompt
        except FileNotFoundError:
            logger.error(f"Prompt file not found: {prompt_path}")
            return ""
        except Exception as e:
            logger.error(f"Error loading prompt: {e}")
            return ""
    
    def _format_context(self, retrieval_results: Dict[str, Any]) -> str:
        """Format retrieved context for inclusion in prompt.
        
        Args:
            retrieval_results: Results from retrieval pipeline
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Add retrieved chunks
        chunks = retrieval_results.get("chunks", retrieval_results.get("local_chunks", []))
        if chunks:
            context_parts.append("## RETRIEVED DOCUMENT CONTEXT\n")
            for i, chunk in enumerate(chunks, 1):
                context_parts.append(f"### Chunk {i}\n{chunk}\n")
        
        # Add community summaries
        summaries = retrieval_results.get("summaries", retrieval_results.get("global_summaries", []))
        if summaries:
            context_parts.append("\n## COMMUNITY SUMMARIES\n")
            for i, summary in enumerate(summaries, 1):
                context_parts.append(f"### Summary {i}\n{summary}\n")
        
        # Add entities
        entities = retrieval_results.get("entities", [])
        if entities:
            context_parts.append(f"\n## KEY ENTITIES\n{', '.join(entities)}\n")
        
        return "".join(context_parts)
    
    def generate_answer(
        self,
        query: str,
        retrieval_results: Dict[str, Any],
        custom_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> str:
        """Generate answer using LLM.
        
        Args:
            query: User query
            retrieval_results: Results from retrieval pipeline
            custom_prompt: Optional custom prompt to override template
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens in response
            
        Returns:
            Generated answer
        """
        logger.info(f"Generating answer for query: {query}")
        
        # Format context from retrieval results
        context = self._format_context(retrieval_results)
        
        # Build final prompt
        if custom_prompt is None:
            custom_prompt = self.prompt_template
        
        full_prompt = f"""{custom_prompt}

---

## CONTEXT FROM DOCUMENT RETRIEVAL

{context}

---

## USER QUERY

{query}

---

## RESPONSE

Please provide a comprehensive answer to the user's query based on the retrieved context above. Use the tone, ideological frame, and guidelines specified in the master prompt. Ensure your answer is:

1. Grounded in the retrieved documents
2. Aligned with the specified persona and tone
3. Constitutional and fact-based
4. Clear and direct

Begin your response:

"""
        
        logger.debug(f"Full prompt length: {len(full_prompt)} characters")
        
        try:
            # Call LLM
            response = self.genai_client.models.generate_content(
                model=self.model,
                contents=full_prompt,
                config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                }
            )
            
            answer = response.text
            
            # Log to Langfuse if available
            if self.trace_langfuse and self.langfuse_client:
                try:
                    # Estimate token usage from response
                    input_tokens = len(full_prompt.split())
                    output_tokens = len(answer.split())
                    
                    self.langfuse_client.trace_llm_call(
                        operation="answer_generation",
                        model=self.model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        metadata={
                            "query_length": len(query),
                            "context_length": len(context),
                            "temperature": temperature,
                            "max_tokens": max_tokens
                        }
                    )
                except Exception as e:
                    logger.debug(f"Failed to log LLM call to Langfuse: {e}")
            
            logger.info(f"Answer generated successfully ({len(answer)} characters)")
            return answer
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return f"Error generating answer: {e}"
    
    def flush_langfuse(self) -> None:
        """Flush Langfuse traces."""
        if self.trace_langfuse and self.langfuse_client:
            try:
                self.langfuse_client.flush()
                logger.info("Langfuse traces flushed")
            except Exception as e:
                logger.warning(f"Failed to flush Langfuse: {e}")


def test_answer_generator():
    """Test the answer generator with sample retrieval results."""
    
    print("\n" + "=" * 70)
    print("LLM ANSWER GENERATOR TEST")
    print("=" * 70)
    
    if not GOOGLE_API_KEY:
        print("Error: GOOGLE_API_KEY not set")
        return
    
    # Initialize
    print("\nInitializing LLM Answer Generator...")
    genai_client = genai.Client(api_key=GOOGLE_API_KEY)
    
    generator = LLMAnswerGenerator(
        genai_client=genai_client,
        model="gemini-1.5-pro",
        trace_langfuse=True
    )
    
    print("✓ Generator initialized")
    
    # Sample retrieval results (mock data)
    mock_results = {
        "chunks": [
            "Caste is a system of social stratification where membership is confined to those born of members and includes all persons so born. Members are forbidden by an inexorable social law to marry outside the group.",
            "Dr. B.R. Ambedkar defined caste as a social group having two characteristics: (i) membership is confined to those who are born of members and includes all persons so born; (ii) the members are forbidden by an inexorable social law to marry outside the group.",
            "The caste system divides men into separate communities and places these communities in a graded order one above the other in social status. Each caste takes its pride in the fact that it is above some other caste."
        ],
        "summaries": [
            "Dr. B.R. Ambedkar's writings critique the caste system and advocate for an 'Ideal Society' built on liberty, equality, and fraternity, aiming to dismantle oppressive structures."
        ],
        "entities": ["Caste System", "Social Equality", "Dr. B.R. Ambedkar", "Constitutional Rights"]
    }
    
    # Test query
    query = "What is caste according to Dr. Ambedkar's writings?"
    
    print(f"\nQuery: {query}")
    print("-" * 70)
    
    # Generate answer
    print("\nGenerating answer...")
    answer = generator.generate_answer(
        query=query,
        retrieval_results=mock_results,
        temperature=0.7,
        max_tokens=1500
    )
    
    # Display answer
    print("\n" + "=" * 70)
    print("GENERATED ANSWER")
    print("=" * 70)
    print(answer)
    
    # Flush Langfuse
    print("\n" + "=" * 70)
    generator.flush_langfuse()
    print("Test complete!")


if __name__ == "__main__":
    test_answer_generator()
