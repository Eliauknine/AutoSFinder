"""
LangChain RAG Pipeline for Sensitive Function Detection (Section 4.3)

Builds and executes a real LangChain RunnableSequence chain:

  parse_source → build_queries → retrieve_knowledge → llm_judge → [maintain]

Each step is a RunnableLambda, composed with the `|` operator. The chain
supports .invoke(), .batch(), .ainvoke(), .stream() and other LangChain
Runnable interface methods.

Usage:
    pipeline = RAGPipeline(embedder=..., retriever=...)
    chain = pipeline.build_chain()
    results = chain.invoke({"source_dir": "/path/to/project"})
"""
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
    RunnableSequence,
)

from src.rag.embedder import EmbeddingModel
from src.rag.retriever import ElasticsearchRetriever
from src.rag.project_parser import parse_project, FunctionInfo
from src.rag.query_builder import QueryBuilder
from src.rag.sensitive_extractor import RAGSensitiveExtractor, SensitivityResult
from src.rag.knowledge_maintainer import KnowledgeMaintainer
from src.config import RAG_TOP_K

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# Individual Chain Steps (pure functions, wrapped as RunnableLambda)
# ============================================================================


def _create_parse_step():
    """Step 1: Parse target project source code → list of FunctionInfo.

    Input dict keys:
        - source_dir: str (required)
        - file_extensions: Optional[List[str]]

    Output dict adds:
        - func_infos: List[FunctionInfo]
    """
    def _parse(inputs: Dict[str, Any]) -> Dict[str, Any]:
        source_dir = inputs["source_dir"]
        file_extensions = inputs.get("file_extensions", None)

        logger.info("[Chain Step 1/5] Parsing project: %s", source_dir)
        func_infos = parse_project(
            source_dir, file_extensions=file_extensions
        )
        logger.info("Parsed %d function definitions", len(func_infos))

        return {**inputs, "func_infos": func_infos}

    return RunnableLambda(_parse, name="parse_source")


def _create_query_build_step(query_builder: QueryBuilder):
    """Step 2: Build retrieval queries for each function.

    Uses LLM to generate functional summaries, then combines with function
    name + key code snippets into structured query texts.

    Input dict needs:
        - func_infos: List[FunctionInfo]

    Output dict adds:
        - queries: List[str]  (aligned with func_infos)
    """
    def _build_queries(inputs: Dict[str, Any]) -> Dict[str, Any]:
        func_infos = inputs["func_infos"]
        if not func_infos:
            logger.warning("No functions to build queries for")
            return {**inputs, "queries": []}

        logger.info(
            "[Chain Step 2/5] Building retrieval queries for %d functions...",
            len(func_infos)
        )
        queries = query_builder.build_batch(func_infos)
        logger.info("Built %d queries", len(queries))

        return {**inputs, "queries": queries}

    return RunnableLambda(_build_queries, name="build_queries")


def _create_retrieve_step(
    retriever: "ElasticsearchRetriever",
    embedder: "EmbeddingModel",
    top_k: int = None,
):
    """Step 3: Embed queries and retrieve Top-K knowledge from ES.

    For each function's query, embeds the text and performs kNN vector
    search against the offline sensitive function knowledge base.

    Input dict needs:
        - func_infos: List[FunctionInfo]
        - queries: List[str]
        - top_k: int (optional, defaults to config.RAG_TOP_K)

    Output dict adds:
        - knowledge_list: List[List[dict]]  (one Top-K list per function)
    """
    k = top_k or RAG_TOP_K

    def _retrieve(inputs: Dict[str, Any]) -> Dict[str, Any]:
        func_infos = inputs.get("func_infos", [])
        queries = inputs.get("queries", [])
        effective_k = inputs.get("top_k", k)

        if not func_infos:
            return {**inputs, "knowledge_list": []}

        logger.info(
            "[Chain Step 3/5] Retrieving Top-%d knowledge for %d functions...",
            effective_k, len(func_infos)
        )

        knowledge_list = []
        for func_info, query_text in zip(func_infos, queries):
            try:
                vector = embedder.embed_text(query_text)
                entries = retriever.search(vector, top_k=effective_k)
                knowledge_list.append(entries)
            except Exception as e:
                logger.warning(
                    "Retrieval failed for %s: %s. Using empty context.",
                    func_info.name, e
                )
                knowledge_list.append([])

        logger.info(
            "Retrieval complete: %d/%d with results",
            sum(1 for kl in knowledge_list if kl), len(knowledge_list)
        )
        return {**inputs, "knowledge_list": knowledge_list}

    return RunnableLambda(_retrieve, name="retrieve_knowledge")


def _create_llm_judge_step(extractor: "RAGSensitiveExtractor"):
    """Step 4: LLM judgment with knowledge context (Section 4.3.3).

    For each function, builds a knowledge-enhanced prompt and calls the
    LLM to determine sensitivity.

    Input dict needs:
        - func_infos: List[FunctionInfo]
        - knowledge_list: List[List[dict]]

    Output dict adds:
        - results: List[SensitivityResult]
    """
    def _judge(inputs: Dict[str, Any]) -> Dict[str, Any]:
        func_infos = inputs.get("func_infos", [])
        knowledge_list = inputs.get("knowledge_list", [])

        if not func_infos:
            logger.warning("No functions to judge")
            return {**inputs, "results": []}

        logger.info(
            "[Chain Step 4/5] LLM sensitivity judgment for %d functions...",
            len(func_infos)
        )

        results = []
        import time
        for i, func_info in enumerate(func_infos):
            knowledge = knowledge_list[i] if i < len(knowledge_list) else []
            try:
                result = extractor.extract(
                    func_info,
                    retrieved_knowledge=knowledge,
                )
                results.append(result)
                time.sleep(0.3)  # Rate limiting
            except Exception as e:
                logger.error("Judgment failed for %s: %s", func_info.name, e)
                results.append(
                    SensitivityResult(
                        function_name=func_info.name,
                        reasoning=f"Error during judgment: {str(e)}",
                    )
                )

        sensitive_count = sum(1 for r in results if r.is_sensitive)
        logger.info(
            "Judgment complete: %d/%d sensitive",
            sensitive_count, len(results)
        )
        return {**inputs, "results": results}

    return RunnableLambda(_judge, name="llm_judge")


def _create_maintenance_step(maintainer: "KnowledgeMaintainer"):
    """Step 5 (optional): Dynamic knowledge base maintenance (Section 4.3.4).

    Applies weighted scoring (S = Ws*Cstatic + Wm*Cllm) to each result
    and performs tiered handling: auto-add / buffer / filter.

    Input dict needs:
        - results: List[SensitivityResult]
        - enable_maintenance: bool

    Output dict adds:
        - maintenance: dict with 'auto_added', 'buffered', 'filtered' keys
    """
    def _maintain(inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not inputs.get("enable_maintenance", False):
            return inputs

        results = inputs.get("results", [])
        logger.info("[Chain Step 5/5] Knowledge base maintenance...")

        try:
            maint_results = maintainer.maintain(results)
            logger.info(
                "Maintenance: %d auto-added, %d buffered, %d filtered",
                len(maint_results.get("auto_added", [])),
                len(maint_results.get("buffered", [])),
                len(maint_results.get("filtered", [])),
            )
            return {**inputs, "maintenance": maint_results}
        except Exception as e:
            logger.error("Maintenance failed: %s", e)
            return {**inputs, "maintenance": {"error": str(e)}}

    return RunnableLambda(_maintain, name="knowledge_maintenance")


# ============================================================================
# Pipeline Builder
# ============================================================================


class RAGPipeline:
    """LangChain RAG pipeline for sensitive function extraction.

    Builds a real LangChain RunnableSequence chain using the `|` operator.
    The chain flows state through 5 steps:

        1. parse_source      — extract function definitions from C/C++ code
        2. build_queries     — generate LLM-enhanced retrieval queries
        3. retrieve_knowledge — kNN vector search against ES knowledge base
        4. llm_judge         — knowledge-enhanced sensitivity classification
        5. knowledge_maintain — dynamic KB quality control (optional)

    Usage:
        pipeline = RAGPipeline()
        chain = pipeline.build_chain(enable_maintenance=False)
        results = chain.invoke({"source_dir": "/path/to/project"})

        # Or use the convenience method:
        results = pipeline.run("/path/to/project")
    """

    def __init__(
        self,
        embedder: Optional["EmbeddingModel"] = None,
        retriever: Optional["ElasticsearchRetriever"] = None,
        model: Optional[str] = None,
        top_k: int = None,
    ):
        self.embedder = embedder or EmbeddingModel()
        self.retriever = retriever or ElasticsearchRetriever()
        self.model = model
        self.top_k = top_k or RAG_TOP_K

        # Lazy-initialized sub-components
        self._query_builder: Optional[QueryBuilder] = None
        self._extractor: Optional[RAGSensitiveExtractor] = None
        self._maintainer: Optional[KnowledgeMaintainer] = None

    # -- Properties (lazy) --------------------------------------------------

    @property
    def query_builder(self) -> QueryBuilder:
        if self._query_builder is None:
            self._query_builder = QueryBuilder(model=self.model)
        return self._query_builder

    @property
    def extractor(self) -> RAGSensitiveExtractor:
        if self._extractor is None:
            self._extractor = RAGSensitiveExtractor(
                retriever=self.retriever,
                embedder=self.embedder,
                model=self.model,
            )
        return self._extractor

    @property
    def maintainer(self) -> KnowledgeMaintainer:
        if self._maintainer is None:
            self._maintainer = KnowledgeMaintainer(
                retriever=self.retriever,
                embedder=self.embedder,
            )
        return self._maintainer

    # -- Chain Construction -------------------------------------------------

    def build_chain(
        self,
        enable_maintenance: bool = False,
    ) -> RunnableSequence:
        """Build a LangChain RunnableSequence for the full RAG pipeline.

        The returned chain is a proper LangChain Runnable that supports:
        - .invoke(inputs)         — synchronous single execution
        - .batch(inputs_list)     — synchronous batch execution
        - .ainvoke(inputs)        — async execution
        - .stream(inputs)         — streaming execution
        - .get_graph()            — chain visualization

        Args:
            enable_maintenance: Whether to include the KB maintenance step.

        Returns:
            A RunnableSequence that takes {"source_dir": str} and returns
            {"results": List[SensitivityResult], ...}.
        """
        parse_step = _create_parse_step()
        query_step = _create_query_build_step(self.query_builder)
        retrieve_step = _create_retrieve_step(
            self.retriever, self.embedder, self.top_k
        )
        judge_step = _create_llm_judge_step(self.extractor)
        maintain_step = _create_maintenance_step(self.maintainer)

        # Build the chain using LangChain's `|` operator
        if enable_maintenance:
            chain = (
                parse_step
                | query_step
                | retrieve_step
                | judge_step
                | maintain_step
            )
        else:
            chain = (
                parse_step
                | query_step
                | retrieve_step
                | judge_step
            )

        logger.info(
            "LangChain RAG chain built: %d steps%s",
            5 if enable_maintenance else 4,
            " (pipeline ready, invoke with .invoke({'source_dir': ...}))"
        )
        return chain

    def build_retrieval_only_chain(self) -> RunnableSequence:
        """Build a chain that only does: parse → query → retrieve (no LLM judge).

        Useful for testing retrieval quality or pre-fetching knowledge.
        """
        chain = (
            _create_parse_step()
            | _create_query_build_step(self.query_builder)
            | _create_retrieve_step(self.retriever, self.embedder, self.top_k)
        )
        return chain

    def build_per_function_chain(self) -> RunnableSequence:
        """Build a per-function chain: retrieve → judge.

        Takes a single function dict:
            {"func": FunctionInfo, "query": str}
        Returns:
            {"func": FunctionInfo, "knowledge": List[dict], "result": SensitivityResult}
        """
        def _retrieve_single(inputs: Dict[str, Any]) -> Dict[str, Any]:
            func = inputs["func"]
            query_text = inputs.get("query", "")
            if not query_text:
                query_text = self.query_builder.build_query(func)
            try:
                vector = self.embedder.embed_text(query_text)
                knowledge = self.retriever.search(vector, top_k=self.top_k)
            except Exception as e:
                logger.warning(f"Retrieval failed: {e}")
                knowledge = []
            return {**inputs, "knowledge": knowledge}

        def _judge_single(inputs: Dict[str, Any]) -> Dict[str, Any]:
            func = inputs["func"]
            knowledge = inputs.get("knowledge", [])
            result = self.extractor.extract(func, retrieved_knowledge=knowledge)
            return {**inputs, "result": result}

        chain = (
            RunnableLambda(_retrieve_single, name="retrieve_one")
            | RunnableLambda(_judge_single, name="judge_one")
        )
        return chain

    # -- Convenience Methods ------------------------------------------------

    def run(
        self,
        target_source_dir: str,
        enable_maintenance: bool = False,
        file_extensions: Optional[List[str]] = None,
    ) -> List[SensitivityResult]:
        """Convenience: build chain and invoke it.

        Args:
            target_source_dir: Path to project source code.
            enable_maintenance: Run KB maintenance on results.
            file_extensions: Source file extensions override.

        Returns:
            List of SensitivityResult for all functions.
        """
        chain = self.build_chain(enable_maintenance=enable_maintenance)
        outputs = chain.invoke({
            "source_dir": target_source_dir,
            "file_extensions": file_extensions,
        })
        return outputs.get("results", [])

    def run_batch(
        self,
        source_dirs: List[str],
        enable_maintenance: bool = False,
    ) -> List[List[SensitivityResult]]:
        """Convenience: run the chain on multiple projects in parallel.

        Args:
            source_dirs: List of project source directories.
            enable_maintenance: Run KB maintenance on results.

        Returns:
            List of result-lists, one per project.
        """
        chain = self.build_chain(enable_maintenance=enable_maintenance)
        inputs_list = [
            {"source_dir": d, "enable_maintenance": enable_maintenance}
            for d in source_dirs
        ]
        outputs_list = chain.batch(inputs_list)
        return [out.get("results", []) for out in outputs_list]

    def filter_sensitive(
        self, results: List[SensitivityResult]
    ) -> List[SensitivityResult]:
        return [r for r in results if r.is_sensitive]

    def filter_by_role(
        self, results: List[SensitivityResult], role: str
    ) -> List[SensitivityResult]:
        return [r for r in results if r.taint_role == role]

    def save_results(
        self, results: List[SensitivityResult], output_dir: str
    ) -> str:
        """Save results as CSV (Stage 2 compatible)."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        df = self.extractor.to_dataframe(results)
        summary_path = output_dir / "vulnerable_functions_summary.csv"
        df.to_csv(summary_path, index=False)

        logger.info(f"Saved {len(df)} results → {summary_path}")
        return str(summary_path)
