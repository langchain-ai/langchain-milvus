"""Field-specific searches without a running Milvus server."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.documents import Document

from langchain_milvus import Milvus


@pytest.fixture
def store() -> Any:
    db: Any = object.__new__(Milvus)
    db.collection_name = "docs"
    db.alias = "test"
    db._cache_key = "docs:test"
    db._col_cache = MagicMock()
    db._milvus_client = MagicMock()
    db._async_milvus_client = AsyncMock()
    db.timeout = None
    db._vector_field = ["first", "dense", "bm25"]
    db._vector_fields_from_embedding = ["first", "dense"]
    db._vector_fields_from_function = ["bm25"]
    encoder = MagicMock()
    encoder.embed_query.return_value = [0.5]
    encoder.aembed_query = AsyncMock(return_value=[0.5])
    db.embedding_func = [MagicMock(), encoder]
    db.builtin_func = MagicMock()
    db.search_params = [{"metric_type": m} for m in ("L2", "COSINE", "BM25")]
    db.fields = ["text"]
    db.enable_dynamic_field = False
    db._get_index = MagicMock(return_value={"index_param": {"metric_type": "COSINE"}})
    db._parse_documents_from_search_results = MagicMock(
        return_value=[(Document(page_content="result"), 0.4)]
    )
    return db


@pytest.mark.parametrize("use_async", [False, True])
async def test_field_relevance(store: Any, use_async: bool) -> None:
    if use_async:
        hits = await store.asimilarity_search_with_relevance_scores(
            "query", vector_field="dense"
        )
        search = store.aclient.search
    else:
        hits = store.similarity_search_with_relevance_scores(
            "query", vector_field="dense"
        )
        search = store.client.search
    assert hits[0][1] == pytest.approx(0.7)
    store._get_index.assert_called_once_with("dense")
    assert search.call_args.kwargs["anns_field"] == "dense"
    assert search.call_args.kwargs["data"] == [[0.5]]
    assert search.call_args.kwargs["search_params"] == {"metric_type": "COSINE"}
    assert "vector_field" not in search.call_args.kwargs


async def test_selected_vector(store: Any) -> None:
    store.similarity_search_by_vector([0.1], vector_field="dense")
    assert store.client.search.call_args.kwargs["anns_field"] == "dense"
    await store.asimilarity_search_by_vector([0.1], vector_field="first")
    assert store.aclient.search.call_args.kwargs["anns_field"] == "first"
    with pytest.raises(ValueError, match="Unknown vector_field"):
        store.similarity_search_by_vector([0.1], vector_field="missing")
    with pytest.raises(ValueError, match="Specify vector_field"):
        store.similarity_search_by_vector([0.1])


def test_builtin_field(store: Any) -> None:
    store.similarity_search_with_score("query", vector_field="bm25")
    assert store.client.search.call_args.kwargs["data"] == ["query"]
    assert store.client.search.call_args.kwargs["anns_field"] == "bm25"


def test_sparse_relevance_rejected(store: Any) -> None:
    store._get_index.return_value = {
        "index_param": {"metric_type": "BM25", "index_type": "SPARSE_INVERTED_INDEX"}
    }
    with pytest.raises(ValueError, match="sparse indexes"):
        store.similarity_search_with_relevance_scores("query", vector_field="bm25")
    store.client.search.assert_not_called()


def test_default_still_uses_hybrid(store: Any) -> None:
    store._collection_hybrid_search = MagicMock()
    store.similarity_search_with_score("query")
    store._collection_hybrid_search.assert_called_once()
    store.client.search.assert_not_called()


def test_repeated_search_preserves_field_order(store: Any) -> None:
    from pymilvus import FunctionType

    store.builtin_func.type = FunctionType.BM25
    store.builtin_func.output_field_names = ["bm25"]
    for _ in range(2):
        store.similarity_search_by_vector([0.1], vector_field="dense")
    assert store._vector_field == ["first", "dense", "bm25"]
