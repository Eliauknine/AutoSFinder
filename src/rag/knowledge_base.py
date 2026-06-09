"""
Offline Sensitive Function Knowledge Base Builder (Section 4.3.1)

Constructs a vector knowledge base of known sensitive functions by:
1. Extracting semantic information from developer documentation
2. Extracting behavioral features from function definition code
3. Abstracting concrete details into generic patterns
4. Embedding and storing in Elasticsearch as dense vectors

The knowledge base combines code behavior semantics with document functional
semantics, creating a multi-view representation suitable for RAG retrieval.
"""
import csv
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field

import pandas as pd
from tqdm import tqdm

from src.llm.client import chat
from src.llm.prompts import KB_DOC_SEMANTIC_EXTRACT, KB_CODE_SEMANTIC_EXTRACT, KB_SEMANTIC_ABSTRACTION
from src.config import GROUNDTRUTHS_DIR, DATA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SensitiveFunctionRecord:
    """Represents one entry in the offline knowledge base."""
    function_name: str
    source_type: str                         # "code" | "doc" | "combined"
    semantic_text: str                       # Human-readable abstracted semantic description
    embedding: Optional[List[float]] = None  # Vector embedding (filled after embed step)
    taint_role: str = ""
    project: str = ""
    raw_code: str = ""
    raw_doc: str = ""


class KnowledgeBaseBuilder:
    """Build the offline sensitive function knowledge base.

    Orchestrates the pipeline: load groundtruth data → extract semantics
    from docs + code → abstract details → embed → store in Elasticsearch.

    Typical usage:
        builder = KnowledgeBaseBuilder(embedder, retriever)
        builder.build(input_csv="data/groundtruths/imagemagick_functions_gt.csv")
    """

    def __init__(self, embedder, retriever, model=None):
        """
        Args:
            embedder: An EmbeddingModel instance for vectorization.
            retriever: An ElasticsearchRetriever instance for storage.
            model: LLM model name (default: from config).
        """
        self.embedder = embedder
        self.retriever = retriever
        self.model = model

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def build(
        self,
        input_csv: str,
        source_code_dir: Optional[str] = None,
        doc_csv: Optional[str] = None,
        project: str = "",
    ) -> List[SensitiveFunctionRecord]:
        """Build the knowledge base from groundtruth data.

        Full pipeline as described in Section 4.3.1:
        1. Load groundtruth data (function_name + file_name + taint_role)
        2. Extract doc semantics from developer documentation
        3. Extract code behavior semantics from function definition bodies
        4. Abstract concrete implementation details into generic patterns
        5. Combine code + doc records where matching
        6. Embed semantic texts into dense vectors
        7. Store in Elasticsearch

        Args:
            input_csv: Path to groundtruth CSV with 'function_name' column
                       (and optionally 'file_name', 'cve', 'taint_role').
            source_code_dir: Directory containing source files to read
                             function definition bodies from.
            doc_csv: Optional CSV with 'content' column for dev doc snippets
                     (and optionally 'function_name' to match with code).
            project: Project name (e.g., "imagemagick", "libraw").

        Returns:
            List of created SensitiveFunctionRecord entries.
        """
        logger.info(f"Starting knowledge base build for project: {project or 'unknown'}")
        logger.info(f"Groundtruth CSV: {input_csv}")

        # 1. Load groundtruth data
        functions = self._load_groundtruth(input_csv)
        logger.info(f"Loaded {len(functions)} groundtruth function entries")

        # 2. Extract doc semantics
        doc_records = []
        if doc_csv:
            doc_records = self._extract_doc_semantics_batch(doc_csv, project)
            logger.info(f"Extracted {len(doc_records)} doc semantic records")

        # 3. Extract code semantics
        code_records = self._extract_code_semantics_batch(
            functions, source_code_dir, project
        )
        logger.info(f"Extracted {len(code_records)} code semantic records")

        # 4. Abstract: transform concrete details → generic behavioral patterns
        logger.info("Abstracting concrete implementation details into generic patterns...")
        code_records = self._abstract_semantics_batch(code_records)
        doc_records = self._abstract_semantics_batch(doc_records)
        logger.info(f"Abstraction complete: {len(code_records)} code + {len(doc_records)} doc records")

        # 5. Combine code and doc records
        all_records = self._combine_records(code_records, doc_records, project)
        logger.info(f"After combining: {len(all_records)} total records")

        # 6. Embed
        all_records = self._embed_records(all_records)

        # 7. Store to Elasticsearch
        self.retriever.ensure_index(dims=self.embedder.dimension)
        self._store_to_es(all_records)

        logger.info(
            f"Knowledge base build complete: {len(all_records)} records indexed "
            f"({len([r for r in all_records if r.source_type == 'code'])} code, "
            f"{len([r for r in all_records if r.source_type == 'doc'])} doc, "
            f"{len([r for r in all_records if r.source_type == 'combined'])} combined)"
        )
        return all_records

    # ------------------------------------------------------------------
    # Step 1: Load groundtruth
    # ------------------------------------------------------------------

    def _load_groundtruth(self, csv_path: str) -> List[Dict]:
        """Load groundtruth function entries from CSV."""
        df = pd.read_csv(csv_path)
        functions = []
        for _, row in df.iterrows():
            functions.append({
                "function_name": row.get("function_name", ""),
                "file_name": row.get("file_name", ""),
                "cve": row.get("cve", ""),
                "taint_role": row.get("taint_role", ""),
            })
        return functions

    # ------------------------------------------------------------------
    # Step 2: Doc semantic extraction
    # ------------------------------------------------------------------

    def _extract_doc_semantics_batch(
        self, doc_csv: str, project: str
    ) -> List[SensitiveFunctionRecord]:
        """Extract functional semantics from developer documentation snippets.

        If the doc CSV has a 'function_name' column, each snippet is associated
        with its corresponding sensitive function. Otherwise, the snippet text
        itself is used for keyword-based name extraction.
        """
        df = pd.read_csv(doc_csv)
        records = []
        has_func_col = "function_name" in df.columns

        for idx, row in tqdm(
            df.iterrows(), total=len(df), desc="Extracting doc semantics"
        ):
            content = row.get("content", "")
            if not isinstance(content, str) or len(content) < 20:
                continue

            # Determine which function this doc snippet belongs to
            func_name = ""
            if has_func_col:
                func_name = str(row.get("function_name", ""))
            else:
                # Try to identify function name from the content
                func_name = self._guess_function_name_from_doc(content, idx)

            semantic = self._extract_doc_semantics_single(content)
            if semantic:
                records.append(
                    SensitiveFunctionRecord(
                        function_name=func_name or f"doc_{project}_{idx}",
                        source_type="doc",
                        semantic_text=semantic,
                        project=project,
                        raw_doc=content[:2000],
                    )
                )
            time.sleep(0.3)  # Rate limiting

        return records

    def _guess_function_name_from_doc(
        self, doc_text: str, fallback_idx: int
    ) -> str:
        """Attempt to extract a function name from documentation text.

        Uses heuristics: looks for patterns like ClassName::methodName(),
        function_name(), or CamelCase identifiers near the beginning.
        """
        import re
        # Pattern: Typical C/C++ function call patterns in documentation
        func_patterns = [
            r'([\w:]+)\(',           # foo(), Class::method()
            r'`([\w:]+)`',           # `foo` in markdown
            r'\b([A-Z]\w{3,})\b',    # CamelCase identifiers (>=4 chars)
        ]
        for pattern in func_patterns:
            match = re.search(pattern, doc_text)
            if match:
                name = match.group(1)
                if not name.startswith(("http", "www", "The", "This", "When", "Note")):
                    return name
        return f"doc_entry_{fallback_idx}"

    def _extract_doc_semantics_single(self, doc_text: str) -> str:
        """Use LLM to extract security-relevant functional intent from a doc snippet."""
        prompt = KB_DOC_SEMANTIC_EXTRACT.format(doc_text=doc_text[:4000])
        response = chat(
            messages=[
                {
                    "role": "system",
                    "content": "You extract security-relevant functional intent from API documentation.",
                },
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=0.2,
            max_tokens=600,
        )
        return response

    # ------------------------------------------------------------------
    # Step 3: Code semantic extraction
    # ------------------------------------------------------------------

    def _extract_code_semantics_batch(
        self,
        functions: List[Dict],
        source_code_dir: Optional[str],
        project: str,
    ) -> List[SensitiveFunctionRecord]:
        """Extract behavioral features from function definition bodies."""
        records = []

        for func in tqdm(functions, desc="Extracting code semantics"):
            func_name = func["function_name"]
            code_body = self._find_function_body(
                func_name, func.get("file_name", ""), source_code_dir
            )

            if not code_body:
                # Fall back to function name only
                code_body = f"// Code body not found for {func_name}"

            semantic = self._extract_code_semantics_single(func_name, code_body)
            if semantic:
                records.append(
                    SensitiveFunctionRecord(
                        function_name=func_name,
                        source_type="code",
                        semantic_text=semantic,
                        taint_role=func.get("taint_role", ""),
                        project=project,
                        raw_code=code_body[:3000],
                    )
                )
            time.sleep(0.3)

        return records

    def _extract_code_semantics_single(
        self, function_name: str, code_body: str
    ) -> str:
        """Use LLM to extract security-relevant behavioral features from code."""
        prompt = KB_CODE_SEMANTIC_EXTRACT.format(code_body=code_body[:5000])
        response = chat(
            messages=[
                {
                    "role": "system",
                    "content": "You extract security-relevant behavioral features from C/C++ function code.",
                },
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=0.2,
            max_tokens=800,
        )
        return response

    # ------------------------------------------------------------------
    # Step 3a: Find function body in source
    # ------------------------------------------------------------------

    def _find_function_body(
        self,
        function_name: str,
        file_name: str,
        source_code_dir: Optional[str],
    ) -> Optional[str]:
        """Attempt to locate a function's definition body in source files.

        Uses simple heuristics: search for function_name followed by '{'
        and match braces to extract the full body.
        """
        if not source_code_dir or not function_name:
            return None

        for src_file in self._iter_source_files(Path(source_code_dir)):
            body = self._extract_body_from_file(
                src_file, function_name
            )
            if body:
                return body

        return None

    def _iter_source_files(self, root: Path):
        """Yield all C/C++ source files under root."""
        for ext in [".c", ".cpp", ".cc", ".cxx", ".h", ".hpp"]:
            for f in root.rglob(f"*{ext}"):
                yield f

    def _extract_body_from_file(self, file_path: Path, func_name: str) -> Optional[str]:
        """Extract function body from a single source file using brace matching."""
        try:
            content = file_path.read_text(errors="ignore")
        except Exception:
            return None

        # Simple pattern: find function_name followed eventually by {
        import re
        # Match function definition-like patterns
        pattern = re.compile(
            rf'(?:^|\n)\s*[\w\s\*&:<>,]+\s+{re.escape(func_name)}\s*\([^)]*\)\s*\{{',
            re.MULTILINE,
        )

        match = pattern.search(content)
        if not match:
            return None

        start_pos = match.end() - 1  # position of the opening brace
        if content[start_pos] != "{":
            return None

        # Brace matching
        brace_count = 0
        end_pos = start_pos
        for i in range(start_pos, len(content)):
            if content[i] == "{":
                brace_count += 1
            elif content[i] == "}":
                brace_count -= 1
                if brace_count == 0:
                    end_pos = i + 1
                    break

        return content[match.start() : end_pos]

    # ------------------------------------------------------------------
    # Step 4: Semantic abstraction
    # ------------------------------------------------------------------

    def _abstract_semantics_single(self, raw_semantics: str) -> str:
        """Transform raw semantic analysis into generic, project-independent representation.

        Uses LLM to map concrete implementation details to abstract behavioral
        patterns, as described in Section 4.3.1:
          - Variable names → generic semantic roles
          - Concrete function calls → behavioral patterns
          - Local helpers → abstracted roles
          - Error values → error handling patterns

        Args:
            raw_semantics: The raw LLM-extracted semantic text.

        Returns:
            Abstracted semantic text with all concrete details generalized.
        """
        prompt = KB_SEMANTIC_ABSTRACTION.format(raw_semantics=raw_semantics[:3000])
        response = chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a semantic abstraction engine. You transform "
                        "concrete code descriptions into generic, reusable behavioral patterns."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=0.2,
            max_tokens=600,
        )
        return response or raw_semantics  # Fall back to original on failure

    def _abstract_semantics_batch(
        self, records: List[SensitiveFunctionRecord]
    ) -> List[SensitiveFunctionRecord]:
        """Run semantic abstraction on a batch of records.

        Only records with non-empty semantic_text are processed.

        Args:
            records: Records with raw semantic_text.

        Returns:
            Same records with semantic_text replaced by abstracted version.
        """
        for r in tqdm(records, desc="Abstracting semantics"):
            if r.semantic_text:
                abstracted = self._abstract_semantics_single(r.semantic_text)
                if abstracted:
                    r.semantic_text = abstracted
                time.sleep(0.3)  # Rate limiting
        return records

    # ------------------------------------------------------------------
    # Step 5: Combine code & doc records
    # ------------------------------------------------------------------

    def _combine_records(
        self,
        code_records: List[SensitiveFunctionRecord],
        doc_records: List[SensitiveFunctionRecord],
        project: str,
    ) -> List[SensitiveFunctionRecord]:
        """Combine code and doc records, creating combined entries where possible.

        Matching strategy:
        1. Exact function name match (e.g., "TIFFOpen" == "TIFFOpen")
        2. Partial match via substring (e.g., "doc: TIFFOpen..." contains "TIFFOpen")

        For each matched pair, creates a 'combined' record that fuses both
        the functional intent (from docs) and behavioral features (from code).

        Args:
            code_records: Records from code behavior extraction.
            doc_records: Records from doc functional extraction.
            project: Project name.

        Returns:
            Combined list including code-only, doc-only, and combined records.
        """
        all_records = list(code_records)
        matched_doc_indices = set()

        # Build index: doc records searchable by function name
        doc_by_name = {}
        for i, dr in enumerate(doc_records):
            doc_by_name[dr.function_name.lower()] = (i, dr)

        # Match code records against doc records
        combined_count = 0
        for cr in all_records:
            cr_name_lower = cr.function_name.lower()
            matched_dr = None

            # Strategy 1: exact match
            if cr_name_lower in doc_by_name:
                matched_dr = doc_by_name[cr_name_lower][1]
                matched_doc_indices.add(doc_by_name[cr_name_lower][0])

            # Strategy 2: substring match (doc record name contains code function name)
            if not matched_dr:
                for dr_name_lower, (d_idx, dr) in doc_by_name.items():
                    if d_idx not in matched_doc_indices:
                        if cr_name_lower in dr_name_lower or dr_name_lower in cr_name_lower:
                            if len(cr_name_lower) >= 4:  # Don't match on very short names
                                matched_dr = dr
                                matched_doc_indices.add(d_idx)
                                break

            if matched_dr:
                combined_text = (
                    f"[Functional Intent] {matched_dr.semantic_text}\n"
                    f"[Behavioral Features] {cr.semantic_text}"
                )
                all_records.append(
                    SensitiveFunctionRecord(
                        function_name=cr.function_name,
                        source_type="combined",
                        semantic_text=combined_text,
                        taint_role=cr.taint_role,
                        project=project,
                        raw_code=cr.raw_code,
                        raw_doc=matched_dr.raw_doc,
                    )
                )
                combined_count += 1

        # Add unmatched doc records
        for i, dr in enumerate(doc_records):
            if i not in matched_doc_indices:
                all_records.append(dr)

        logger.info(
            f"Combine result: {combined_count} matched pairs, "
            f"{len(all_records)} total records "
            f"({len(code_records)} code + {len(doc_records) - combined_count} unmatched doc + "
            f"{combined_count} combined)"
        )
        return all_records

    # ------------------------------------------------------------------
    # Step 5: Embed records
    # ------------------------------------------------------------------

    def _embed_records(
        self, records: List[SensitiveFunctionRecord]
    ) -> List[SensitiveFunctionRecord]:
        """Embed all semantic texts into vectors."""
        texts = [r.semantic_text for r in records]

        logger.info(f"Embedding {len(texts)} records...")
        embeddings = self.embedder.embed_batch(texts)

        for record, embedding in zip(records, embeddings):
            record.embedding = embedding

        logger.info("Embedding complete.")
        return records

    # ------------------------------------------------------------------
    # Step 6: Store to Elasticsearch
    # ------------------------------------------------------------------

    def _store_to_es(self, records: List[SensitiveFunctionRecord]) -> None:
        """Batch-index records into the Elasticsearch knowledge base."""
        from datetime import datetime

        docs = []
        for r in records:
            docs.append({
                "function_name": r.function_name,
                "source_type": r.source_type,
                "semantic_text": r.semantic_text,
                "embedding": r.embedding,
                "taint_role": r.taint_role,
                "project": r.project,
                "raw_code": r.raw_code,
                "raw_doc": r.raw_doc,
                "created_at": datetime.utcnow().isoformat(),
            })

        self.retriever.index_documents(docs)
