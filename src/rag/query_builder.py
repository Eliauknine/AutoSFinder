"""
Retrieval Query Builder (Section 4.3.2.2)

Generates semantic search queries for each target function by:
1. Using LLM to create a lightweight functional summary
2. Combining function name, summary, and key code snippets
3. Producing a query text suitable for vector similarity search
"""
import time
import logging
from typing import List

from tqdm import tqdm

from src.llm.client import chat
from src.llm.prompts import QUERY_SUMMARY_GENERATE
from src.rag.project_parser import FunctionInfo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryBuilder:
    """Build retrieval queries from parsed function information.

    For each function, generates a semantically rich query text that combines
    the function name, an LLM-generated functional summary, and representative
    code snippets. This multi-faceted query improves retrieval accuracy by
    providing both structural and semantic signals.

    Typical usage:
        builder = QueryBuilder()
        queries = builder.build_batch(function_infos)
    """

    MAX_CODE_SNIPPET_LENGTH = 1500

    def __init__(self, model=None, enable_llm_summary=True):
        """
        Args:
            model: LLM model for summary generation (None = config default).
            enable_llm_summary: If False, skip LLM summary and use code only.
        """
        self.model = model
        self.enable_llm_summary = enable_llm_summary

    def build_query(self, func_info: FunctionInfo) -> str:
        """Build a single retrieval query for one function.

        Query structure:
            [Function Name]
            [LLM-Generated Functional Summary]
            [Key Code Snippet]

        Args:
            func_info: Parsed function information.

        Returns:
            Query text string ready for embedding and search.
        """
        parts = [f"Function: {func_info.name}"]

        # LLM-generated functional summary
        if self.enable_llm_summary:
            summary = self._generate_summary(func_info)
            if summary:
                parts.append(f"Summary: {summary}")

        # Key code snippet (first N chars of definition)
        code_snippet = func_info.definition_body[: self.MAX_CODE_SNIPPET_LENGTH]
        if code_snippet:
            parts.append(f"Code: {code_snippet}")

        return "\n\n".join(parts)

    def build_batch(self, func_infos: List[FunctionInfo]) -> List[str]:
        """Build retrieval queries for a batch of functions.

        Args:
            func_infos: List of parsed function infos.

        Returns:
            List of query text strings (same order as input).
        """
        queries = []
        for func_info in tqdm(func_infos, desc="Building queries"):
            query = self.build_query(func_info)
            queries.append(query)
            if self.enable_llm_summary:
                time.sleep(0.3)  # Rate limiting between LLM calls
        return queries

    def _generate_summary(self, func_info: FunctionInfo) -> str:
        """Use LLM to generate a concise functional summary.

        Args:
            func_info: The function to summarize.

        Returns:
            Summary text (2-3 sentences), or empty string on failure.
        """
        code = func_info.definition_body[:4000]
        prompt = QUERY_SUMMARY_GENERATE.format(
            function_name=func_info.name, function_code=code
        )
        response = chat(
            messages=[
                {
                    "role": "system",
                    "content": "You generate concise, high-level summaries of C/C++ functions.",
                },
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=0.3,
            max_tokens=250,
        )
        return response

    def build_simple_query(self, func_info: FunctionInfo) -> str:
        """Build a simple query without LLM (faster, useful for testing).

        Only uses function name + code snippet, no LLM summary.
        """
        code_snippet = func_info.definition_body[: self.MAX_CODE_SNIPPET_LENGTH]
        return f"Function: {func_info.name}\n\nCode: {code_snippet}"
