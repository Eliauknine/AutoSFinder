"""
Elasticsearch-based vector retriever for the sensitive function knowledge base.

Provides kNN vector similarity search against the offline knowledge base.
"""
import logging
from typing import List, Dict, Optional

from src.config import ES_HOST, ES_INDEX, ES_USERNAME, ES_PASSWORD, RAG_TOP_K

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ElasticsearchRetriever:
    """Retrieve semantically similar sensitive function knowledge from ES.

    Uses dense_vector kNN search with cosine similarity.

    Attributes:
        index_name: Name of the Elasticsearch index
        top_k: Number of results to return per query
        _client: Lazy-loaded Elasticsearch client
    """

    INDEX_MAPPING = {
        "mappings": {
            "properties": {
                "function_name": {"type": "keyword"},
                "source_type": {"type": "keyword"},      # "code" | "doc" | "combined"
                "semantic_text": {"type": "text"},        # Human-readable semantic description
                "embedding": {
                    "type": "dense_vector",
                    "dims": 384,                          # all-MiniLM-L6-v2 dimension
                    "index": True,
                    "similarity": "cosine",
                },
                "taint_role": {"type": "keyword"},
                "project": {"type": "keyword"},
                "raw_code": {"type": "text"},
                "raw_doc": {"type": "text"},
                "created_at": {"type": "date"},
            }
        }
    }

    def __init__(self, index_name=None, top_k=None, host=None):
        self.host = host or ES_HOST
        self.index_name = index_name or ES_INDEX
        self.top_k = top_k or RAG_TOP_K
        self._client: Optional[object] = None

    @property
    def client(self):
        """Lazy-load the Elasticsearch client."""
        if self._client is None:
            from elasticsearch import Elasticsearch

            if ES_USERNAME and ES_PASSWORD:
                self._client = Elasticsearch(
                    self.host,
                    basic_auth=(ES_USERNAME, ES_PASSWORD),
                )
            else:
                self._client = Elasticsearch(self.host)

            # Verify connectivity
            if not self._client.ping():
                raise ConnectionError(
                    f"Cannot connect to Elasticsearch at {self.host}. "
                    f"Ensure ES is running and ES_HOST is correctly configured."
                )
            logger.info(f"Connected to Elasticsearch at {self.host}")

        return self._client

    def ensure_index(self, dims: int = 384) -> None:
        """Create the index if it does not exist.

        Args:
            dims: Dimensionality of the dense_vector field (must match embedding model).
        """
        if not self.client.indices.exists(index=self.index_name):
            mapping = dict(self.INDEX_MAPPING)
            mapping["mappings"]["properties"]["embedding"]["dims"] = dims
            self.client.indices.create(index=self.index_name, body=mapping)
            logger.info(f"Created Elasticsearch index: {self.index_name}")
        else:
            logger.info(f"Elasticsearch index already exists: {self.index_name}")

    def index_documents(self, documents: List[Dict]) -> None:
        """Batch-index documents into ES.

        Args:
            documents: List of dicts with keys matching INDEX_MAPPING properties.
                       Each must contain an 'embedding' field (List[float]).

        Raises:
            BulkIndexError: If the bulk indexing operation fails.
        """
        from elasticsearch.helpers import bulk

        actions = []
        for doc in documents:
            actions.append({
                "_index": self.index_name,
                "_source": doc,
            })

        success, errors = bulk(self.client, actions, raise_on_error=False)
        logger.info(f"Indexed {success} documents to {self.index_name}")
        if errors:
            logger.error(f"Bulk indexing errors: {errors[:3]}...")
            raise Exception(f"Elasticsearch bulk index failed: {errors}")

    def search(
        self,
        query_vector: List[float],
        top_k: Optional[int] = None,
        filters: Optional[Dict] = None,
    ) -> List[Dict]:
        """Perform kNN vector similarity search.

        Args:
            query_vector: The embedding vector to search with.
            top_k: Number of results (default: self.top_k).
            filters: Optional filter dict (e.g., {"term": {"project": "imagemagick"}}).

        Returns:
            List of dicts with _source and _score fields.
        """
        k = top_k or self.top_k

        knn_query = {
            "field": "embedding",
            "query_vector": query_vector,
            "k": k,
            "num_candidates": max(k * 10, 50),
        }

        body = {"knn": knn_query}
        if filters:
            body["query"] = {"bool": {"filter": filters}}

        response = self.client.search(index=self.index_name, body=body, size=k)

        results = []
        for hit in response["hits"]["hits"]:
            results.append({
                "score": hit["_score"],
                **hit["_source"],
            })
        return results

    def search_by_text(
        self,
        query_text: str,
        embedder,
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        """Convenience: embed a text query and search.

        Args:
            query_text: Natural language query text.
            embedder: An EmbeddingModel instance.
            top_k: Number of results.

        Returns:
            List of dicts with _source and _score fields.
        """
        query_vector = embedder.embed_text(query_text)
        return self.search(query_vector, top_k=top_k)

    def get_index_stats(self) -> Dict:
        """Return basic statistics about the index."""
        stats = self.client.indices.stats(index=self.index_name)
        count = self.client.count(index=self.index_name)
        return {
            "doc_count": count["count"],
            "size_bytes": stats["indices"][self.index_name]["total"]["store"]["size_in_bytes"],
        }

    def delete_index(self) -> None:
        """Delete the ES index (use with caution)."""
        if self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)
            logger.info(f"Deleted index: {self.index_name}")
