"""
RAG-Enhanced Sensitive Function Extractor (Section 4.3.3)

Performs knowledge-enhanced sensitivity judgment by combining:
1. Target function source code
2. Top-3 retrieved sensitive function knowledge from the offline KB
3. LLM-based semantic alignment and logical reasoning

Outputs structured sensitivity results with confidence scores and explanations.
"""
import json
import logging
import time
from typing import List, Optional
from dataclasses import dataclass, field

from tqdm import tqdm

from src.llm.client import chat
from src.llm.prompts import RAG_SENSITIVITY_JUDGE
from src.rag.project_parser import FunctionInfo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SensitivityResult:
    """Result of sensitivity judgment for a single function.

    Attributes:
        function_name: Name of the analyzed function.
        is_sensitive: Whether the function is judged sensitive.
        taint_role: Assigned taint role (Source, Sink, Inter_procedural_API, or None).
        confidence_score: LLM's self-reported confidence (0.0-1.0).
        reasoning: Explanation of the judgment.
        raw_response: Raw LLM response text for auditability.
        retrieved_knowledge: The knowledge entries used as context.
        function_info: Reference to the original parsed FunctionInfo.
    """
    function_name: str
    is_sensitive: bool = False
    taint_role: str = "None"
    confidence_score: float = 0.0
    reasoning: str = ""
    raw_response: str = ""
    retrieved_knowledge: List[dict] = field(default_factory=list)
    function_info: Optional[FunctionInfo] = None


class RAGSensitiveExtractor:
    """RAG-enhanced sensitive function extractor.

    For each target function, retrieves semantically similar known sensitive
    functions from the knowledge base, then uses LLM reasoning with knowledge
    context to determine sensitivity.

    Typical usage:
        extractor = RAGSensitiveExtractor(retriever, embedder)
        results = extractor.extract_batch(function_infos)
    """

    def __init__(self, retriever, embedder, model=None):
        """
        Args:
            retriever: ElasticsearchRetriever instance.
            embedder: EmbeddingModel instance.
            model: LLM model for judgment (None = config default).
        """
        self.retriever = retriever
        self.embedder = embedder
        self.model = model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query_text: str,
        top_k: int = 3,
    ) -> List[dict]:
        """Retrieve relevant sensitive function knowledge (Step 3 of Section 4.3.2).

        This is separated from judgment to follow the paper's three-step structure:
        1. Project parsing → 2. Query generation → 3. Knowledge retrieval → 4. LLM judgment

        Args:
            query_text: The retrieval query text (from QueryBuilder).
            top_k: Number of knowledge entries to retrieve (default: 3).

        Returns:
            List of retrieved knowledge dicts with function_name, semantic_text, source_type, score.
        """
        query_vector = self.embedder.embed_text(query_text)
        return self.retriever.search(query_vector, top_k=top_k)

    def extract(
        self,
        func_info: FunctionInfo,
        retrieved_knowledge: Optional[List[dict]] = None,
        top_k: int = 3,
    ) -> SensitivityResult:
        """Judge sensitivity for a single function using RAG (Section 4.3.3).

        If retrieved_knowledge is provided, it is used directly (retrieval already
        done separately in the pipeline). If not, this method performs retrieval
        internally using a simple code-based query (backward compatibility).

        Args:
            func_info: Parsed function information.
            retrieved_knowledge: Pre-retrieved knowledge entries (from self.retrieve()).
                                 If None, auto-retrieves using simple code query.
            top_k: Number of knowledge entries to retrieve (only used if
                   retrieved_knowledge is None).

        Returns:
            SensitivityResult with judgment and explanation.
        """
        # Step 1: Retrieve knowledge (if not provided externally)
        if retrieved_knowledge is None:
            query_text = self._build_context_query(func_info)
            retrieved_knowledge = self.retrieve(query_text, top_k=top_k)

        # Step 2: Format retrieved knowledge for prompt
        knowledge_text = self._format_knowledge(retrieved_knowledge)

        # Step 3: LLM judgment with knowledge context
        prompt = RAG_SENSITIVITY_JUDGE.format(
            function_name=func_info.name,
            function_code=func_info.definition_body[:6000],
            retrieved_knowledge=knowledge_text,
        )

        response = chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert security analyst. You must output "
                        "valid JSON only, following the required format exactly."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=0.1,
            max_tokens=1000,
            response_format={"type": "json_object"},
        )

        # Step 4: Parse response
        return self._parse_response(
            func_info.name, response, retrieved_knowledge, func_info
        )

    def extract_batch(
        self,
        func_infos: List[FunctionInfo],
        top_k: int = 3,
        query_builder=None,
    ) -> List[SensitivityResult]:
        """Judge sensitivity for a batch of functions.

        Follows the three-step process from Section 4.3.2:
        1. Parse project (already done → func_infos)
        2. Build retrieval queries with LLM functional summaries
        3. Retrieve Top-K knowledge entries
        4. LLM judgment with knowledge context

        Args:
            func_infos: List of parsed function infos.
            top_k: Number of knowledge entries to retrieve per function.
            query_builder: Optional QueryBuilder for generating retrieval queries.
                           If provided, uses LLM-enhanced query building.
                           If None, falls back to simple code-based query.

        Returns:
            List of SensitivityResult, one per input function.
        """
        results = []

        for func_info in tqdm(func_infos, desc="RAG sensitivity extraction"):
            try:
                # Step 1: Build retrieval query
                if query_builder is not None:
                    query_text = query_builder.build_query(func_info)
                else:
                    query_text = self._build_context_query(func_info)

                # Step 2: Retrieve relevant knowledge (independent retrieval stage)
                retrieved = self.retrieve(query_text, top_k=top_k)

                # Step 3: LLM judgment with knowledge context
                result = self.extract(
                    func_info,
                    retrieved_knowledge=retrieved,
                    top_k=top_k,
                )
                results.append(result)
                time.sleep(0.3)  # Rate limiting
            except Exception as e:
                logger.error(f"Error processing {func_info.name}: {e}")
                results.append(
                    SensitivityResult(
                        function_name=func_info.name,
                        reasoning=f"Error: {str(e)}",
                    )
                )

        sensitive_count = sum(1 for r in results if r.is_sensitive)
        logger.info(
            f"RAG extraction complete: {sensitive_count}/{len(results)} "
            f"functions marked as sensitive"
        )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_context_query(self, func_info: FunctionInfo) -> str:
        """Build a concise query text for vector search.

        Combines function name and definition body for multi-faceted matching.
        """
        code = func_info.definition_body[:2000]
        return f"Function: {func_info.name}\n\nCode: {code}"

    def _format_knowledge(self, retrieved: List[dict]) -> str:
        """Format retrieved knowledge entries into prompt text.

        Args:
            retrieved: List of dicts from ElasticsearchRetriever.search().

        Returns:
            Formatted string listing each knowledge entry.
        """
        if not retrieved:
            return "No relevant sensitive function knowledge found in the database."

        lines = []
        for i, entry in enumerate(retrieved, 1):
            name = entry.get("function_name", "Unknown")
            source_type = entry.get("source_type", "unknown")
            semantic = entry.get("semantic_text", "No description")
            score = entry.get("score", 0.0)

            lines.append(f"### Knowledge Entry {i} (Similarity: {score:.3f})")
            lines.append(f"- **Function**: {name}")
            lines.append(f"- **Source Type**: {source_type}")
            lines.append(f"- **Semantic Description**: {semantic}")
            lines.append("")

        return "\n".join(lines)

    def _parse_response(
        self,
        func_name: str,
        response: str,
        retrieved: List[dict],
        func_info: FunctionInfo,
    ) -> SensitivityResult:
        """Parse the LLM's JSON response into a SensitivityResult.

        Includes robust fallback logic for malformed responses.
        """
        result = SensitivityResult(
            function_name=func_name,
            raw_response=response,
            retrieved_knowledge=retrieved,
            function_info=func_info,
        )

        if not response:
            return result

        try:
            # Clean the response for JSON parsing
            cleaned = response.strip()
            if not cleaned.startswith("{"):
                # Find first { and last }
                start = cleaned.find("{")
                end = cleaned.rfind("}")
                if start >= 0 and end > start:
                    cleaned = cleaned[start : end + 1]

            data = json.loads(cleaned)

            result.is_sensitive = data.get("is_sensitive", False)
            result.taint_role = data.get("taint_role", "None")
            result.confidence_score = float(data.get("confidence_score", 0.0))
            result.reasoning = data.get("reasoning", "No reasoning provided")

            # Validate taint role
            valid_roles = {"Source", "Sink", "Inter_procedural_API", "None"}
            if result.taint_role not in valid_roles:
                result.taint_role = "None"

            # Clamp confidence
            result.confidence_score = max(0.0, min(1.0, result.confidence_score))

        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"Failed to parse LLM response for {func_name}: {e}")
            logger.debug(f"Raw response: {response[:200]}...")

            # Fallback: try to extract basic info from text
            result.is_sensitive = "sensitive" in response.lower()
            result.reasoning = response[:500]

        return result

    def to_dataframe(self, results: List[SensitivityResult]) -> "pd.DataFrame":
        """Convert results to a pandas DataFrame (compatible with existing pipeline).

        Args:
            results: List of SensitivityResult objects.

        Returns:
            DataFrame with columns matching the existing Stage 1 output format.
        """
        import pandas as pd

        rows = []
        for r in results:
            rows.append({
                "function_name": r.function_name,
                "taint_role": r.taint_role,
                "is_sensitive": r.is_sensitive,
                "confidence_score": r.confidence_score,
                "reasoning": r.reasoning,
            })
        return pd.DataFrame(rows)
