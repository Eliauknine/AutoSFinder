"""
RAG Module — Retrieval-Augmented Generation for Sensitive Function Detection.

This module implements the RAG-enhanced sensitive function extraction pipeline
described in Section 4.3 of the AutoSFinder methodology. It combines:

1. Offline knowledge base construction from known sensitive functions
2. Target project parsing and semantic query generation
3. Elasticsearch-based vector retrieval of relevant sensitive function knowledge
4. Knowledge-enhanced LLM reasoning for sensitivity classification
5. Dynamic knowledge base maintenance with weighted scoring

Key components:
- EmbeddingModel: Text vectorization (sentence-transformers or OpenAI)
- ElasticsearchRetriever: Vector similarity search against the knowledge base
- KnowledgeBaseBuilder: Offline knowledge base construction
- ProjectParser: C/C++ function definition extraction
- QueryBuilder: Retrieval query generation with LLM summaries
- RAGSensitiveExtractor: Knowledge-enhanced sensitivity judgment
- KnowledgeMaintainer: Dynamic KB maintenance with quality control
- RAGPipeline: Full pipeline orchestration
"""

from src.rag.embedder import EmbeddingModel
from src.rag.retriever import ElasticsearchRetriever
from src.rag.knowledge_base import (
    KnowledgeBaseBuilder,
    SensitiveFunctionRecord,
)
from src.rag.project_parser import parse_project, FunctionInfo
from src.rag.query_builder import QueryBuilder
from src.rag.sensitive_extractor import RAGSensitiveExtractor, SensitivityResult
from src.rag.knowledge_maintainer import KnowledgeMaintainer, CStaticComputer
from src.rag.langchain_pipeline import RAGPipeline

__all__ = [
    "EmbeddingModel",
    "ElasticsearchRetriever",
    "KnowledgeBaseBuilder",
    "SensitiveFunctionRecord",
    "parse_project",
    "FunctionInfo",
    "QueryBuilder",
    "RAGSensitiveExtractor",
    "SensitivityResult",
    "KnowledgeMaintainer",
    "CStaticComputer",
    "RAGPipeline",
]
