"""
Dynamic Knowledge Base Maintenance (Section 4.3.4)

Implements a closed-loop mechanism for maintaining knowledge base quality:
1. Weighted scoring: S = Ws*Cstatic + Wm*Cllm (Ws=0.4, Wm=0.6)
2. High confidence (S > 0.85): auto-add to ES knowledge base
3. Medium confidence (0.6 ≤ S ≤ 0.85): buffer for manual review
4. Low confidence (S < 0.6): auto-filter (log only)

This prevents "echo chamber" effects by combining static code analysis
signals with LLM reasoning confidence.
"""
import csv
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

import pandas as pd

from src.config import (
    KB_WEIGHT_STATIC,
    KB_WEIGHT_LLM,
    KB_THRESHOLD_AUTO,
    KB_THRESHOLD_FILTER,
    KB_BUFFER_DIR,
)
from src.rag.sensitive_extractor import SensitivityResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CStaticComputer:
    """Compute static confidence score based on code features.

    Cstatic is computed from two sources:
    1. Name pattern matching: whether the function name matches known
       sensitive function naming patterns
    2. API call analysis: whether the function calls known security-sensitive
       library functions
    """

    # Common security-sensitive name patterns
    SENSITIVE_NAME_PATTERNS = [
        r"encrypt", r"decrypt", r"cipher", r"hash", r"sign", r"verify",
        r"auth", r"login", r"permission", r"access", r"acl",
        r"read", r"write", r"send", r"recv", r"connect", r"bind",
        r"open", r"close", r"create", r"delete", r"remove",
        r"alloc", r"free", r"malloc", r"realloc",
        r"exec", r"system", r"fork", r"spawn",
        r"load", r"parse", r"decode", r"encode", r"transform",
        r"serialize", r"deserialize",
    ]

    # Known security-sensitive C/C++ library functions
    SENSITIVE_API_CALLS = [
        r"system", r"popen", r"exec[lvpe]*$",
        r"malloc", r"calloc", r"realloc", r"free",
        r"memcpy", r"memmove", r"strcpy", r"strncpy", r"sprintf",
        r"fopen", r"fread", r"fwrite", r"fclose",
        r"socket", r"bind", r"listen", r"accept", r"connect",
        r"send", r"recv", r"sendto", r"recvfrom",
        r"crypt", r"EVP_", r"RSA_", r"AES_",
        r"fork", r"exec", r"setuid", r"setgid",
        r"mmap", r"munmap",
    ]

    def compute(
        self,
        func_name: str,
        func_code: str,
    ) -> float:
        """Compute static confidence score.

        Args:
            func_name: Function name.
            func_code: Function definition body.

        Returns:
            Static confidence score between 0.0 and 1.0.
        """
        name_score = self._name_match_score(func_name)
        api_score = self._api_call_score(func_code)

        # Weighted combination: 40% name, 60% API calls
        return 0.4 * name_score + 0.6 * api_score

    def _name_match_score(self, func_name: str) -> float:
        """Score based on whether the function name matches sensitive patterns."""
        import re

        name_lower = func_name.lower()
        matched = 0
        for pattern in self.SENSITIVE_NAME_PATTERNS:
            if re.search(pattern, name_lower):
                matched += 1

        if matched == 0:
            return 0.0
        elif matched <= 2:
            return 0.4
        elif matched <= 4:
            return 0.7
        else:
            return 1.0

    def _api_call_score(self, func_code: str) -> float:
        """Score based on whether the function calls known sensitive APIs."""
        import re

        matched = 0
        for pattern in self.SENSITIVE_API_CALLS:
            if re.search(pattern, func_code):
                matched += 1

        if matched == 0:
            return 0.1
        elif matched <= 2:
            return 0.4
        elif matched <= 5:
            return 0.7
        else:
            return 1.0


class KnowledgeMaintainer:
    """Maintain the sensitive function knowledge base with quality control.

    Implements weighted scoring and tiered handling:
    - Auto-add high-confidence results
    - Buffer medium-confidence results for review
    - Filter low-confidence results
    """

    def __init__(
        self,
        retriever=None,
        embedder=None,
        weight_static=None,
        weight_llm=None,
        threshold_auto=None,
        threshold_filter=None,
    ):
        """
        Args:
            retriever: ElasticsearchRetriever for auto-adding entries.
            embedder: EmbeddingModel for vectorizing new entries.
            weight_static: Weight for static score Cstatic (default: 0.4).
            weight_llm: Weight for LLM confidence Cllm (default: 0.6).
            threshold_auto: Auto-add threshold (default: 0.85).
            threshold_filter: Auto-filter threshold (default: 0.6).
        """
        self.retriever = retriever
        self.embedder = embedder
        self.Ws = weight_static or KB_WEIGHT_STATIC
        self.Wm = weight_llm or KB_WEIGHT_LLM
        self.T_auto = threshold_auto or KB_THRESHOLD_AUTO
        self.T_filter = threshold_filter or KB_THRESHOLD_FILTER
        self.static_computer = CStaticComputer()
        self.buffer_dir = Path(KB_BUFFER_DIR)
        self.buffer_dir.mkdir(parents=True, exist_ok=True)

    def compute_score(self, result: SensitivityResult) -> float:
        """Compute combined score S = Ws*Cstatic + Wm*Cllm.

        Args:
            result: A SensitivityResult from the RAG extractor.

        Returns:
            Combined score between 0.0 and 1.0.
        """
        # Cllm: LLM's own confidence (extracted from the result)
        C_llm = result.confidence_score

        # Cstatic: Static feature-based confidence
        func_code = ""
        if result.function_info:
            func_code = result.function_info.definition_body

        C_static = self.static_computer.compute(
            result.function_name, func_code
        )

        S = self.Ws * C_static + self.Wm * C_llm
        return S

    def maintain(
        self, results: List[SensitivityResult]
    ) -> Dict[str, List[SensitivityResult]]:
        """Process sensitivity results with tiered handling.

        Args:
            results: List of sensitivity results to process.

        Returns:
            Dict with keys 'auto_added', 'buffered', 'filtered'.
        """
        auto_added = []
        buffered = []
        filtered_out = []

        for result in results:
            score = self.compute_score(result)

            if score > self.T_auto:
                auto_added.append(result)
                logger.info(
                    f"AUTO-ADD: {result.function_name} (S={score:.3f})"
                )
            elif self.T_filter <= score <= self.T_auto:
                buffered.append(result)
                logger.info(
                    f"BUFFER: {result.function_name} (S={score:.3f})"
                )
            else:
                filtered_out.append(result)
                logger.info(
                    f"FILTER: {result.function_name} (S={score:.3f})"
                )

        # Process each tier
        if auto_added and self.retriever and self.embedder:
            self._auto_add_to_es(auto_added)

        if buffered:
            self._write_buffer(buffered)

        logger.info(
            f"Maintenance complete: {len(auto_added)} auto-added, "
            f"{len(buffered)} buffered, {len(filtered_out)} filtered"
        )
        return {
            "auto_added": auto_added,
            "buffered": buffered,
            "filtered": filtered_out,
        }

    def _auto_add_to_es(self, results: List[SensitivityResult]) -> None:
        """Add high-confidence results to the Elasticsearch knowledge base."""
        docs = []
        for r in results:
            func_code = ""
            if r.function_info:
                func_code = r.function_info.definition_body

            # Build semantic text for the new entry
            semantic_text = (
                f"[Auto-added Knowledge Entry]\n"
                f"Function: {r.function_name}\n"
                f"Role: {r.taint_role}\n"
                f"Reasoning: {r.reasoning}"
            )

            # Vectorize
            embedding = self.embedder.embed_text(semantic_text)

            docs.append({
                "function_name": r.function_name,
                "source_type": "combined",
                "semantic_text": semantic_text,
                "embedding": embedding,
                "taint_role": r.taint_role,
                "project": "auto_added",
                "raw_code": func_code[:3000],
                "raw_doc": "",
                "created_at": datetime.utcnow().isoformat(),
            })

        if docs:
            self.retriever.index_documents(docs)
            logger.info(f"Auto-added {len(docs)} entries to knowledge base")

    def _write_buffer(self, results: List[SensitivityResult]) -> None:
        """Write medium-confidence results to buffer CSV for manual review."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        buffer_file = self.buffer_dir / f"buffer_review_{timestamp}.csv"

        rows = []
        for r in results:
            score = self.compute_score(r)
            rows.append({
                "function_name": r.function_name,
                "taint_role": r.taint_role,
                "confidence_score": r.confidence_score,
                "combined_score": score,
                "reasoning": r.reasoning,
                "raw_response": r.raw_response[:500],
            })

        df = pd.DataFrame(rows)
        df.to_csv(buffer_file, index=False)
        logger.info(
            f"Buffered {len(results)} entries to {buffer_file} for review"
        )
