from __future__ import annotations

import logging
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from pymilvus import (
    AnnSearchRequest,
    AsyncMilvusClient,
    CollectionSchema,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    MilvusException,
)
from pymilvus.orm.types import infer_dtype_bydata  # type: ignore

from langchain_milvus.function import (
    BaseMilvusBuiltInFunction,
    BM25BuiltInFunction,
    TextEmbeddingBuiltInFunction,
)
from langchain_milvus.utils.constant import PRIMARY_FIELD, TEXT_FIELD, VECTOR_FIELD
from langchain_milvus.utils.sparse import BaseSparseEmbedding

logger = logging.getLogger(__name__)

# - If you only need a local vector database for small scale data or prototyping,
# setting the uri as a local file, e.g.`./milvus.db`, is the most convenient method,
# as it automatically utilizes [Milvus Lite](https://milvus.io/docs/milvus_lite.md)
# to store all data in this file.
#
# - If you have large scale of data, say more than a million vectors, you can set up a
# more performant Milvus server on [Docker or Kubernetes](https://milvus.io/docs/quickstart.md).
# In this setup, please use the server address and port as your uri, e.g.`http://localhost:19530`.
# If you enable the authentication feature on Milvus, use
# "<your_username>:<your_password>" as the token, otherwise don't set the token.
#
# - If you use [Zilliz Cloud](https://zilliz.com/cloud), the fully managed cloud service
# for Milvus, adjust the `uri` and `token`, which correspond to the
# [Public Endpoint and API key](https://docs.zilliz.com/docs/on-zilliz-cloud-console#cluster-details)
# in Zilliz Cloud.

DEFAULT_MILVUS_CONNECTION = {
    "uri": "http://localhost:19530",
    # "token": "",
}

Matrix = Union[List[List[float]], List[np.ndarray], np.ndarray]


class _MilvusClientField:
    """Minimal field view backed by MilvusClient metadata."""

    def __init__(self, field_info: dict[str, Any]) -> None:
        self.name = field_info["name"]


class _MilvusClientSchema:
    """Minimal schema view backed by MilvusClient metadata."""

    def __init__(self, collection_info: dict[str, Any]) -> None:
        self.fields = [
            _MilvusClientField(field_info)
            for field_info in collection_info.get("fields", [])
        ]


class _MilvusClientIndex:
    """Minimal index view backed by MilvusClient metadata."""

    def __init__(self, collection_name: str, index_info: dict[str, Any]) -> None:
        self.collection_name = collection_name
        self.field_name = index_info["field_name"]
        self.index_name = index_info.get("index_name", self.field_name)
        self.params = {
            "metric_type": index_info.get("metric_type"),
            "index_type": index_info.get("index_type"),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection": self.collection_name,
            "field": self.field_name,
            "index_name": self.index_name,
            "index_param": self.params,
        }


class _MilvusClientCollection:
    """Collection-like view that avoids the PyMilvus ORM Collection API."""

    def __init__(self, client: MilvusClient, collection_name: str) -> None:
        self._client = client
        self.name = collection_name

    @property
    def schema(self) -> _MilvusClientSchema:
        return _MilvusClientSchema(self._client.describe_collection(self.name))

    @property
    def indexes(self) -> list[_MilvusClientIndex]:
        return [
            _MilvusClientIndex(self.name, self._client.describe_index(self.name, index))
            for index in self._client.list_indexes(self.name)
        ]

    def set_properties(self, properties: dict[str, Any]) -> None:
        self._client.alter_collection_properties(
            collection_name=self.name,
            properties=properties,
        )


def cosine_similarity(X: Matrix, Y: Matrix) -> np.ndarray:
    """Row-wise cosine similarity between two equal-width matrices."""
    if len(X) == 0 or len(Y) == 0:
        return np.array([])

    X = np.array(X)
    Y = np.array(Y)
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"Number of columns in X and Y must be the same. X has shape {X.shape} "
            f"and Y has shape {Y.shape}."
        )
    try:
        import simsimd as simd

        X = np.array(X, dtype=np.float32)
        Y = np.array(Y, dtype=np.float32)
        Z = 1 - np.array(simd.cdist(X, Y, metric="cosine"))
        return Z
    except ImportError:
        logger.debug(
            "Unable to import simsimd, defaulting to NumPy implementation. If you want "
            "to use simsimd please install with `pip install simsimd`."
        )
        X_norm = np.linalg.norm(X, axis=1)
        Y_norm = np.linalg.norm(Y, axis=1)
        # Ignore divide by zero errors run time warnings as those are handled below.
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = np.dot(X, Y.T) / np.outer(X_norm, Y_norm)
        similarity[np.isnan(similarity) | np.isinf(similarity)] = 0.0
        return similarity


def maximal_marginal_relevance(
    query_embedding: np.ndarray,
    embedding_list: list,
    lambda_mult: float = 0.5,
    k: int = 4,
) -> List[int]:
    """Calculate maximal marginal relevance.

    Args:
        query_embedding: The query embedding.
        embedding_list: The list of embeddings.
        lambda_mult: The lambda multiplier. Defaults to 0.5.
        k: The number of results to return. Defaults to 4.

    Returns:
        List[int]: The list of indices.
    """
    if min(k, len(embedding_list)) <= 0:
        return []
    if query_embedding.ndim == 1:
        query_embedding = np.expand_dims(query_embedding, axis=0)
    similarity_to_query = cosine_similarity(query_embedding, embedding_list)[0]
    most_similar = int(np.argmax(similarity_to_query))
    idxs = [most_similar]
    selected = np.array([embedding_list[most_similar]])
    while len(idxs) < min(k, len(embedding_list)):
        best_score = -np.inf
        idx_to_add = -1
        similarity_to_selected = cosine_similarity(embedding_list, selected)
        for i, query_score in enumerate(similarity_to_query):
            if i in idxs:
                continue
            redundant_score = max(similarity_to_selected[i])
            equation_score = (
                lambda_mult * query_score - (1 - lambda_mult) * redundant_score
            )
            if equation_score > best_score:
                best_score = equation_score
                idx_to_add = i
        idxs.append(idx_to_add)
        selected = np.append(selected, [embedding_list[idx_to_add]], axis=0)
    return idxs


EmbeddingType = Union[Embeddings, BaseSparseEmbedding]
T = TypeVar("T")


class Milvus(VectorStore):
    """Milvus vector store integration.

    Setup:
        Install `langchain_milvus` package:

        ```bash
        pip install -qU  langchain_milvus
        ```

    Key init args — indexing params:
        collection_name: str
            Name of the collection.
        collection_description: str
            Description of the collection.
        embedding_function: Union[Embeddings, BaseSparseEmbedding]
            Embedding function to use.

    Key init args — client params:
        connection_args: Optional[dict]
            Connection arguments.

    Instantiate:
        ```python
        from langchain_milvus import Milvus
        from langchain_openai import OpenAIEmbeddings

        URI = "./milvus_example.db"

        vector_store = Milvus(
            embedding_function=OpenAIEmbeddings(),
            connection_args={"uri": URI},
        )
        ```

    Add Documents:
        ```python
        from langchain_core.documents import Document

        document_1 = Document(page_content="foo", metadata={"baz": "bar"})
        document_2 = Document(page_content="thud", metadata={"baz": "baz"})
        document_3 = Document(page_content="i will be deleted :(", metadata={"baz": "qux"})

        documents = [document_1, document_2, document_3]
        ids = ["1", "2", "3"]
        vector_store.add_documents(documents=documents, ids=ids)
        ```

    Delete Documents:
        ```python
        vector_store.delete(ids=["3"])
        ```

    Search:
        ```python
        results = vector_store.similarity_search(query="thud",k=1)
        for doc in results:
            print(f"* {doc.page_content} [{doc.metadata}]")
        ```

        ```python
        * thud [{'baz': 'baz', 'pk': '2'}]
        ```

    Search with score:
        ```python
        results = vector_store.similarity_search_with_score(query="qux",k=1)
        for doc, score in results:
            print(f"* [SIM={score:3f}] {doc.page_content} [{doc.metadata}]")
        ```

        ```python
        * [SIM=0.335463] foo [{'baz': 'bar', 'pk': '1'}]
        ```

    Async:
        ```python
        # add documents
        # await vector_store.aadd_documents(documents=documents, ids=ids)

        # delete documents
        # await vector_store.adelete(ids=["3"])

        # search
        # results = vector_store.asimilarity_search(query="thud",k=1)

        # search with score
        results = await vector_store.asimilarity_search_with_score(query="qux",k=1)
        for doc,score in results:
            print(f"* [SIM={score:3f}] {doc.page_content} [{doc.metadata}]")
        ```

        ```python
        * [SIM=0.335463] foo [{'baz': 'bar', 'pk': '1'}]
        ```

    Use as Retriever:
        ```python
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 1, "fetch_k": 2, "lambda_mult": 0.5},
        )
        retriever.invoke("thud")
        ```

        ```python
        [Document(metadata={'baz': 'baz', 'pk': '2'}, page_content='thud')]
        ```

    """  # noqa: E501

    def __init__(
        self,
        embedding_function: Optional[Union[EmbeddingType, List[EmbeddingType]]],
        collection_name: str = "LangChainCollection",
        collection_description: str = "",
        collection_properties: Optional[dict[str, Any]] = None,
        connection_args: Optional[dict[str, Any]] = None,
        consistency_level: str = "Session",
        index_params: Optional[Union[dict, List[dict]]] = None,
        search_params: Optional[Union[dict, List[dict]]] = None,
        drop_old: Optional[bool] = False,
        auto_id: bool = False,
        *,
        primary_field: str = PRIMARY_FIELD,
        text_field: str = TEXT_FIELD,
        vector_field: Union[str, List[str]] = VECTOR_FIELD,
        enable_dynamic_field: bool = False,
        metadata_field: Optional[str] = None,
        partition_key_field: Optional[str] = None,
        num_partitions: Optional[int] = None,
        partition_names: Optional[list] = None,
        replica_number: int = 1,
        timeout: Optional[float] = None,
        num_shards: Optional[int] = None,
        vector_schema: Optional[Union[dict[str, Any], List[dict[str, Any]]]] = None,
        metadata_schema: Optional[dict[str, Any]] = None,
        builtin_function: Optional[
            Union[BaseMilvusBuiltInFunction, List[BaseMilvusBuiltInFunction]]
        ] = None,
    ):
        """Initialize the Milvus vector store."""
        # Default search params when one is not provided.
        self.default_search_params = {
            "FLAT": {"metric_type": "L2", "params": {}},
            "IVF_FLAT": {"metric_type": "L2", "params": {"nprobe": 10}},
            "IVF_SQ8": {"metric_type": "L2", "params": {"nprobe": 10}},
            "IVF_PQ": {"metric_type": "L2", "params": {"nprobe": 10}},
            "HNSW": {"metric_type": "L2", "params": {"ef": 10}},
            "RHNSW_FLAT": {"metric_type": "L2", "params": {"ef": 10}},
            "RHNSW_SQ": {"metric_type": "L2", "params": {"ef": 10}},
            "RHNSW_PQ": {"metric_type": "L2", "params": {"ef": 10}},
            "IVF_HNSW": {"metric_type": "L2", "params": {"nprobe": 10, "ef": 10}},
            "ANNOY": {"metric_type": "L2", "params": {"search_k": 10}},
            "SCANN": {"metric_type": "L2", "params": {"search_k": 10}},
            "AUTOINDEX": {"metric_type": "L2", "params": {}},
            "GPU_CAGRA": {
                "metric_type": "L2",
                "params": {
                    "itopk_size": 128,
                    "search_width": 4,
                    "min_iterations": 0,
                    "max_iterations": 0,
                    "team_size": 0,
                },
            },
            "GPU_IVF_FLAT": {"metric_type": "L2", "params": {"nprobe": 10}},
            "GPU_IVF_PQ": {"metric_type": "L2", "params": {"nprobe": 10}},
            "GPU_BRUTE_FORCE": {"metric_type": "L2", "params": {"nprobe": 10}},
            "SPARSE_INVERTED_INDEX": {
                "metric_type": "IP",
                "params": {"drop_ratio_build": 0.2},
            },
            "SPARSE_WAND": {"metric_type": "IP", "params": {"drop_ratio_build": 0.2}},
        }

        if not embedding_function and not builtin_function:
            raise ValueError(
                "Either `embedding_function` or `builtin_function` should be provided."
            )

        self.embedding_func: Optional[
            Union[EmbeddingType, List[EmbeddingType]]
        ] = self._from_list(embedding_function)
        self.builtin_func: Optional[
            Union[BaseMilvusBuiltInFunction, List[BaseMilvusBuiltInFunction]]
        ] = self._from_list(builtin_function)
        self.collection_name = collection_name
        self.collection_description = collection_description
        self.collection_properties = collection_properties
        self.index_params = index_params
        self.search_params = search_params
        self.consistency_level = consistency_level
        self.auto_id = auto_id
        self.num_partitions = num_partitions

        # In order for a collection to be compatible, pk needs to be varchar
        self._primary_field = primary_field
        # In order for compatibility, the text field will need to be called "text"
        self._text_field = text_field

        self._check_vector_field(vector_field, vector_schema)
        if metadata_field:
            logger.warning(
                "DeprecationWarning: `metadata_field` is about to be deprecated, "
                "please set `enable_dynamic_field`=True instead."
            )
        if enable_dynamic_field and metadata_field:
            metadata_field = None
            logger.warning(
                "When `enable_dynamic_field` is True, `metadata_field` is ignored."
            )
        self.enable_dynamic_field = enable_dynamic_field
        self._metadata_field = metadata_field
        self._partition_key_field = partition_key_field
        self.fields: list[str] = []
        self._dynamic_fields: set[str] = set()
        self.partition_names = partition_names
        self.replica_number = replica_number
        self.timeout = timeout
        self.num_shards = num_shards
        self.metadata_schema = metadata_schema

        # Create the connection to the server
        if connection_args is None:
            connection_args = DEFAULT_MILVUS_CONNECTION

        # Store connection args for potential async client creation
        self._connection_args = connection_args

        self._milvus_client = MilvusClient(
            **connection_args,
        )

        # Safely create AsyncMilvusClient to avoid failures in multithreading
        # environments
        try:
            self._async_milvus_client = AsyncMilvusClient(
                **connection_args,
            )
        except Exception as e:
            # If creation fails (e.g., no event loop in multithreading
            # environment), set to None. This won't affect Milvus instance
            # creation, async operations will only fail when actually needed
            logger.warning(
                f"Failed to initialize AsyncMilvusClient during Milvus "
                f"initialization: {e}. Async operations will be unavailable "
                f"until AsyncMilvusClient is successfully created."
            )
            self._async_milvus_client = None

        self.alias = self.client._using

        self._col_cache: Optional[_MilvusClientCollection] = None
        self._cache_key: Optional[str] = None

        # If need to drop old, drop it
        if drop_old and self.client.has_collection(self.collection_name):
            self.drop()

        # Initialize the vector store
        self._init(
            partition_names=partition_names,
            replica_number=replica_number,
            timeout=timeout,
        )

    def _check_vector_field(
        self,
        vector_field: Union[str, List[str]],
        vector_schema: Optional[Union[dict[str, Any], List[dict[str, Any]]]] = None,
    ) -> None:
        """
        Check the validity of vector_field and vector_schema,
        as well as the relationships with embedding_func and builtin_func.
        """
        assert len(self._as_list(vector_field)) == len(
            set(self._as_list(vector_field))
        ), "Vector field names should be unique."

        vector_fields_from_function = []
        for builtin_function in self._as_list(self.builtin_func):
            vector_fields_from_function.extend(
                self._as_list(builtin_function.output_field_names)
            )
        # Check there are not overlapping fields
        assert len(vector_fields_from_function) == len(
            set(vector_fields_from_function)
        ), "When using builtin functions, there should be no overlapping fields."

        embedding_fields_expected = []
        for field in self._as_list(vector_field):
            if field not in vector_fields_from_function:
                embedding_fields_expected.append(field)

        # Number of customized fields <= number of embedding functions
        if len(embedding_fields_expected) <= len(self._as_list(self.embedding_func)):  # type: ignore[arg-type]
            vector_fields_from_embedding = embedding_fields_expected
            appending_fields = []
            for i in range(
                len(embedding_fields_expected),
                len(self._as_list(self.embedding_func)),  # type: ignore[arg-type]
            ):
                appending_fields.append(f"vector_{i + 1}")
            vector_fields_from_embedding.extend(appending_fields)
            if len(appending_fields) > 0:
                logger.warning(
                    "When multiple embeddings function are used, one should provide "
                    "matching `vector_field` names. "
                    "Using generated vector names %s",
                    appending_fields,
                )
        # Number of customized fields > number of embedding functions
        else:
            raise ValueError(
                f"Too many custom fields: {embedding_fields_expected}."
                f" They cannot be mapped to a limited number of embedding functions,"
                f" nor do they belong to any build-in function."
            )

        assert (
            len(set(vector_fields_from_function) & set(vector_fields_from_embedding))
            == 0
        ), (
            "Vector fields from embeddings and vector fields from builtin functions "
            "should not overlap."
        )
        all_vector_fields = vector_fields_from_embedding + vector_fields_from_function
        # For backward compatibility, the vector field needs to be called "vector",
        # and it can be either a list or a string.
        self._vector_field: Union[str, List[str]] = cast(
            Union[str, List[str]], self._from_list(all_vector_fields)
        )
        self._vector_fields_from_embedding: List[str] = vector_fields_from_embedding
        self._vector_fields_from_function: List[str] = vector_fields_from_function

        # Check vector schema and prepare vector schema map
        self.vector_schema = vector_schema
        self._vector_schema_map: Dict[str, dict] = {}
        if self.vector_schema:
            if len(self._as_list(self.vector_schema)) == 1:
                assert len(self._as_list(self._vector_field)) == 1, (
                    "When only one custom vector_schema is provided, "
                    "it should keep the vector store has only one vector field."
                )
                vector_field_ = cast(str, self._from_list(self._vector_field))
                vector_schema_ = cast(dict, self._from_list(self.vector_schema))
                self._vector_schema_map[vector_field_] = vector_schema_
            else:
                if self._is_embedding_only or self._is_function_only:
                    assert len(self._as_list(self._vector_field)) == len(
                        self._as_list(self.vector_schema)
                    ), (
                        "You should provide the same number of custom `vector_schema`s "
                        "as the number of corresponding `vector_field`s."
                    )
                else:
                    # If both embedding and builtin functions are provided,
                    # it must specify vector_schema for each vector field.
                    assert len(self._as_list(vector_field)) == len(
                        self._as_list(self.vector_schema)
                    ), (
                        "When multiple custom `vector_schema`s are provided, "
                        "you should provide the same number of corresponding "
                        "`vector_field`s."
                    )
                for field, vector_schema in zip(
                    self._as_list(vector_field), self._as_list(self.vector_schema)
                ):
                    self._vector_schema_map[field] = vector_schema
        else:
            self._vector_schema_map = {
                field: {} for field in self._as_list(self._vector_field)
            }

        # Check index param and prepare index param map
        self._index_param_map: Dict[str, dict] = {}
        if self.index_params:
            if len(self._as_list(self.index_params)) == 1:
                assert len(self._as_list(self._vector_field)) == 1, (
                    "When only one custom index_params is provided, "
                    "it should keep the vector store has only one vector field."
                )
                vector_field_ = cast(str, self._from_list(self._vector_field))
                index_params_ = cast(dict, self._from_list(self.index_params))
                self._index_param_map[vector_field_] = index_params_
            else:
                if self._is_embedding_only or self._is_function_only:
                    assert len(self._as_list(self._vector_field)) == len(
                        self._as_list(self.index_params)
                    ), (
                        "You should provide the same number of custom `index_params`s "
                        "as the number of corresponding `vector_field`s."
                    )
                else:
                    # If both embedding and builtin functions are provided,
                    # it must specify index_params for each vector field.
                    assert len(self._as_list(vector_field)) == len(
                        self._as_list(self.index_params)
                    ), (
                        "When multiple custom `index_params`s are provided, "
                        "you should provide the same number of corresponding "
                        "`vector_field`s."
                    )
                for field, index_params in zip(
                    self._as_list(vector_field), self._as_list(self.index_params)
                ):
                    self._index_param_map[field] = index_params
        else:
            self._index_param_map = {
                field: {} for field in self._as_list(self._vector_field)
            }

    @property
    def col(self) -> Optional[_MilvusClientCollection]:
        """
        Lazy-loaded collection metadata view with caching.

        Returns a collection-like object if the collection exists. This avoids
        constructing the deprecated ORM Collection API while preserving the
        schema/index attributes used by this integration.
        """
        # Generate current cache key
        current_key = f"{self.collection_name}:{self.alias}"

        # Cache hit - return immediately with zero overhead
        if self._cache_key == current_key and self._col_cache is not None:
            return self._col_cache

        # Cache miss - check and create the client-backed collection view
        if self.client.has_collection(self.collection_name):
            self._col_cache = _MilvusClientCollection(self.client, self.collection_name)
            if self.collection_properties is not None:
                self._col_cache.set_properties(self.collection_properties)
            self._cache_key = current_key
            return self._col_cache

        # Collection doesn't exist - clear cache
        self._col_cache = None
        self._cache_key = None
        return None

    @col.setter
    def col(self, value: Optional[_MilvusClientCollection]) -> None:
        """Collection setter for backward compatibility. Also updates cache."""
        self._col_cache = value
        if value is not None:
            self._cache_key = f"{self.collection_name}:{self.alias}"
        else:
            self._cache_key = None

    @property
    def embeddings(self) -> Optional[Union[EmbeddingType, List[EmbeddingType]]]:  # type: ignore
        """Get embedding function(s)."""
        return self.embedding_func

    @property
    def client(self) -> MilvusClient:
        """Get client."""
        return self._milvus_client

    @property
    def aclient(self) -> AsyncMilvusClient:
        """Get async client."""
        if self._async_milvus_client is None:
            # Try to create AsyncMilvusClient in current environment
            try:
                import asyncio
                import threading

                # Check current thread environment
                current_thread = threading.current_thread()
                is_main_thread = current_thread is threading.main_thread()

                try:
                    # Try to get current event loop
                    loop = asyncio.get_event_loop()
                    if loop.is_running() and not is_main_thread:
                        # In non-main thread with running loop, create directly
                        self._async_milvus_client = AsyncMilvusClient(
                            **self._connection_args
                        )
                    elif not loop.is_running():
                        # Loop exists but not running, set it as current thread's loop
                        asyncio.set_event_loop(loop)
                        self._async_milvus_client = AsyncMilvusClient(
                            **self._connection_args
                        )
                    else:
                        # Other cases, create directly
                        self._async_milvus_client = AsyncMilvusClient(
                            **self._connection_args
                        )
                except RuntimeError:
                    # No event loop, create a new one
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    self._async_milvus_client = AsyncMilvusClient(
                        **self._connection_args
                    )

            except Exception as e:
                # If still fails, raise clear error message
                raise RuntimeError(
                    f"Failed to create AsyncMilvusClient: {e}. "
                    f"This usually happens in multithreading environments "
                    f"(like Streamlit) where event loops are not properly "
                    f"configured. To fix this issue, you can: "
                    f"1. Use only synchronous methods (avoid methods "
                    f"starting with 'a') "
                    f"2. Create the Milvus instance in the main thread "
                    f"3. Or ensure proper asyncio event loop setup in your "
                    f"environment."
                ) from e

        return self._async_milvus_client

    @property
    def vector_fields(self) -> List[str]:
        """Get vector field(s)."""
        return self._as_list(self._vector_field)

    @property
    def _is_multi_vector(self) -> bool:
        """Whether the sum of embedding functions and builtin functions is multi."""
        return isinstance(self._vector_field, list) and len(self._vector_field) > 1

    @property
    def _is_multi_embedding(self) -> bool:
        """Whether there are multi embedding functions in this instance."""
        return isinstance(self.embedding_func, list) and len(self.embedding_func) > 1

    @property
    def _is_multi_function(self) -> bool:
        """Whether there are multi builtin functions in this instance."""
        return isinstance(self.builtin_func, list) and len(self.builtin_func) > 1

    @property
    def _is_embedding_only(self) -> bool:
        """Whether there are only embedding function(s) but no builtin function(s)."""
        return (
            len(self._as_list(self.embedding_func)) > 0  # type: ignore[arg-type]
            and len(self._as_list(self.builtin_func)) == 0
        )

    @property
    def _is_function_only(self) -> bool:
        """Whether there are only builtin function(s) but no embedding function(s)."""
        return (
            len(self._as_list(self.embedding_func)) == 0  # type: ignore[arg-type]
            and len(self._as_list(self.builtin_func)) > 0
        )

    @property
    def _is_sparse(self) -> bool:
        """Detect whether there is only one sparse embedding/builtin function"""
        if self._is_embedding_only:
            embedding_func = self._as_list(self.embedding_func)  # type: ignore[arg-type]
            if len(embedding_func) == 1 and self._is_sparse_embedding(
                embedding_func[0]  # type: ignore[arg-type]
            ):
                return True
        if self._is_function_only:
            builtin_func = self._as_list(self.builtin_func)
            if len(builtin_func) == 1 and isinstance(
                builtin_func[0], BM25BuiltInFunction
            ):
                return True
        return False

    @staticmethod
    def _is_sparse_embedding(embeddings_function: EmbeddingType) -> bool:
        return isinstance(embeddings_function, BaseSparseEmbedding)

    def _init(
        self,
        embeddings: Optional[List[list]] = None,
        metadatas: Optional[list[dict]] = None,
        partition_names: Optional[list] = None,
        replica_number: int = 1,
        timeout: Optional[float] = None,
    ) -> None:
        if embeddings is not None:
            self._create_collection(embeddings, metadatas)
        self._extract_fields()
        self._create_index()
        self._create_search_params()
        self._load(
            partition_names=partition_names,
            replica_number=replica_number,
            timeout=timeout,
        )

    def _create_collection(
        self, embeddings: List[list], metadatas: Optional[list[dict]] = None
    ) -> None:
        # Create schema
        schema = self.client.create_schema(
            auto_id=self.auto_id,
            enable_dynamic_field=self.enable_dynamic_field,
            description=self.collection_description,
        )

        # Add fields to schema
        self._add_text_fields(schema)
        self._add_primary_key_fields(schema)
        self._add_vector_fields(schema, embeddings)
        self._add_metadata_fields(schema, metadatas)

        # Add functions to schema if any
        for func in self._as_list(self.builtin_func):
            schema.add_function(func.function)

        # Create the collection
        try:
            kwargs = {
                "collection_name": self.collection_name,
                "schema": schema,
                "consistency_level": self.consistency_level,
            }

            # Add optional parameters if they are set
            if self.num_shards is not None:
                kwargs["num_shards"] = self.num_shards
            if self.num_partitions is not None:
                kwargs["num_partitions"] = self.num_partitions

            self.client.create_collection(**kwargs)

            # Set the collection properties if they exist
            if self.collection_properties is not None:
                self.client.alter_collection_properties(
                    collection_name=self.collection_name,
                    properties=self.collection_properties,
                )

        except MilvusException as e:
            logger.error(
                "Failed to create collection: %s error: %s", self.collection_name, e
            )
            raise e

    def _add_metadata_fields(
        self, schema: CollectionSchema, metadatas: Optional[list[dict]] = None
    ) -> None:
        """Add metadata fields to schema."""
        # If enable_dynamic_field, we don't need to create fields, and just pass it.
        if self.enable_dynamic_field:
            # If both dynamic fields and partition key field are enabled
            if self._partition_key_field is not None:
                # create the partition field
                schema.add_field(
                    field_name=self._partition_key_field,
                    datatype=DataType.VARCHAR,
                    max_length=65_535,
                    is_partition_key=True,
                )
        elif self._metadata_field is not None:
            schema.add_field(
                field_name=self._metadata_field,
                datatype=DataType.JSON,
            )
        else:
            # Determine metadata schema
            if metadatas:
                # Create FieldSchema for each entry in metadata.
                vector_fields: List[str] = self._as_list(self._vector_field)
                for key, value in metadatas[0].items():
                    # Check if the key is reserved
                    if (
                        key
                        in [
                            self._primary_field,
                            self._text_field,
                        ]
                        + vector_fields
                    ):
                        logger.error(
                            (
                                "Failure to create collection, "
                                "metadata key: %s is reserved."
                            ),
                            key,
                        )
                        raise ValueError(f"Metadata key {key} is reserved.")
                    # Infer the corresponding datatype of the metadata
                    if (
                        self.metadata_schema
                        and key in self.metadata_schema  # type: ignore
                        and "dtype" in self.metadata_schema[key]  # type: ignore
                    ):
                        field_params = self._get_field_schema_from_dict(
                            key, self.metadata_schema[key].copy()
                        )
                        schema.add_field(**field_params)
                    else:
                        dtype = infer_dtype_bydata(value)
                        # Datatype isn't compatible
                        if dtype == DataType.UNKNOWN or dtype == DataType.NONE:
                            logger.error(
                                (
                                    "Failure to create collection, "
                                    "unrecognized dtype for key: %s"
                                ),
                                key,
                            )
                            raise ValueError(f"Unrecognized datatype for {key}.")
                        # Datatype is a string/varchar equivalent
                        elif dtype == DataType.VARCHAR:
                            kwargs = {}
                            for function in self._as_list(self.builtin_func):
                                if isinstance(function, BM25BuiltInFunction):
                                    if function.input_field_names == self._text_field:
                                        kwargs = (
                                            function.get_input_field_schema_kwargs()
                                        )
                                        break

                            schema.add_field(
                                field_name=key,
                                datatype=DataType.VARCHAR,
                                max_length=65_535,
                                **kwargs,
                            )
                        # infer_dtype_bydata currently can't recognize array type,
                        # so this line can not be accessed.
                        # This line may need to be modified in the future when
                        # infer_dtype_bydata can recognize array type.
                        # https://github.com/milvus-io/pymilvus/issues/2165
                        elif dtype == DataType.ARRAY:
                            kwargs = self.metadata_schema[key]["kwargs"]  # type: ignore
                            schema.add_field(
                                field_name=key, datatype=DataType.ARRAY, **kwargs
                            )
                        else:
                            schema.add_field(field_name=key, datatype=dtype)

    def _add_text_fields(self, schema: CollectionSchema) -> None:
        """Add text fields to schema."""
        kwargs = {}
        for function in self._as_list(self.builtin_func):
            if isinstance(function, BM25BuiltInFunction):
                if self._from_list(function.input_field_names) == self._text_field:
                    kwargs = function.get_input_field_schema_kwargs()
                    break

        schema.add_field(
            field_name=self._text_field,
            datatype=DataType.VARCHAR,
            max_length=65_535,
            **kwargs,
        )

    def _add_primary_key_fields(self, schema: CollectionSchema) -> None:
        """Add primary key fields to schema"""
        if self.auto_id:
            schema.add_field(
                field_name=self._primary_field,
                datatype=DataType.INT64,
                is_primary=True,
                auto_id=True,
            )
        else:
            schema.add_field(
                field_name=self._primary_field,
                datatype=DataType.VARCHAR,
                is_primary=True,
                auto_id=False,
                max_length=65_535,
            )

    def _add_vector_fields(
        self, schema: CollectionSchema, embeddings: List[list]
    ) -> None:
        """Add vector fields to schema."""
        embeddings_functions: List[EmbeddingType] = self._as_list(self.embedding_func)

        assert (
            len(self._vector_fields_from_embedding)
            == len(embeddings_functions)
            == len(embeddings)
        ), (
            "The number of `self._vector_fields_from_embedding`, "
            "`embeddings_functions`, and `embeddings` should be the same."
            f"Got {len(self._vector_fields_from_embedding)}, "
            f"{len(embeddings_functions)}, and {len(embeddings)}."
        )
        # Loop through the embedding functions
        for vector_field, embedding_func, embedding in zip(
            self._vector_fields_from_embedding, embeddings_functions, embeddings
        ):
            vector_schema = self._vector_schema_map.get(vector_field, None)
            if vector_schema and "dtype" in vector_schema:
                field_params = self._get_field_schema_from_dict(
                    vector_field, vector_schema.copy()
                )
                schema.add_field(**field_params)
            else:
                if self._is_sparse_embedding(embedding_func):
                    schema.add_field(
                        field_name=vector_field,
                        datatype=DataType.SPARSE_FLOAT_VECTOR,
                    )
                else:
                    # Supports binary or float vectors
                    schema.add_field(
                        field_name=vector_field,
                        datatype=infer_dtype_bydata(embedding[0]),
                        dim=len(embedding[0]),
                    )
        # Loop through the built-in functions
        for vector_field, builtin_function in zip(
            self._vector_fields_from_function, self._as_list(self.builtin_func)
        ):
            vector_schema = self._vector_schema_map.get(vector_field, None)
            if vector_schema and "dtype" in vector_schema:
                schema_dict = vector_schema.copy()
                # Need to add is_function_output to the schema_dict
                schema_dict["is_function_output"] = True
                field_params = self._get_field_schema_from_dict(
                    vector_field, schema_dict
                )
                schema.add_field(**field_params)
            elif isinstance(builtin_function, BM25BuiltInFunction):
                schema.add_field(
                    field_name=vector_field,
                    datatype=DataType.SPARSE_FLOAT_VECTOR,
                    is_function_output=True,
                )
            elif isinstance(builtin_function, TextEmbeddingBuiltInFunction):
                schema.add_field(
                    field_name=vector_field,
                    datatype=DataType.FLOAT_VECTOR,
                    dim=builtin_function.dim,
                    is_function_output=True,
                )
            else:
                raise ValueError(
                    "Unsupported embedding function type: "
                    f"{type(builtin_function)} for field: {vector_field}."
                )

    def _get_field_schema_from_dict(self, field_name: str, schema_dict: dict) -> dict:
        """
        Convert schema_dict to parameters dict for schema.add_field().
        """
        assert "dtype" in schema_dict, (
            f"Please provide `dtype` in the schema dict. "
            f"Existing keys are: {schema_dict.keys()}"
        )
        dtype = schema_dict.pop("dtype")
        kwargs_nested = schema_dict.pop("kwargs", {})

        # Build the parameters dict for schema.add_field()
        field_params = {
            "field_name": field_name,
            "datatype": dtype,
        }

        # Merge nested kwargs and remaining schema_dict items
        field_params.update(kwargs_nested)
        field_params.update(schema_dict)

        return field_params

    def _extract_fields(self) -> None:
        """
        Grab the existing fields from the Collection.
        """
        self.fields = []
        col = self.col
        if col is not None:
            schema = col.schema
            for x in schema.fields:
                self.fields.append(x.name)

        # Here is an other way to get the fields through the milvus client,
        # but it is not as efficient as the above method.
        # So we use the cached Collection object to get the fields.
        #
        # collection_info = self.client.describe_collection(self.collection_name)
        # if "fields" in collection_info:
        #     for field in collection_info["fields"]:
        #         if "name" in field:
        #             self.fields.append(field["name"])

    def _get_index(self, field_name: Optional[str] = None) -> Optional[dict[str, Any]]:
        """
        Return the vector index information if it exists.
        """
        if not self._is_multi_vector:
            field_name: str = field_name or self._vector_field  # type: ignore

        col = self.col
        if col is not None:
            for x in col.indexes:
                if x.field_name == field_name:
                    return x.to_dict()

        # Here is an other way to get the index through the milvus client,
        # but it is not as efficient as the above method.
        # So we use the cached Collection object to get the index.
        #
        # indexes = self.client.list_indexes(self.collection_name)
        # for index_name in indexes:
        #     idx_info = self.client.describe_index(self.collection_name, index_name)
        #     if idx_info.get("field_name") == field_name:
        #         index_param = {
        #             "metric_type": idx_info.get("metric_type"),
        #             "index_type": idx_info.get("index_type"),
        #         }
        #         return {
        #             "collection": self.collection_name,
        #             "field": field_name,
        #             "index_name": index_name,
        #             "index_param": index_param,
        #         }
        return None

    def _get_indexes(
        self, field_names: Optional[List[str]] = None
    ) -> List[dict[str, Any]]:
        """Return the list of vector index information"""
        index_list = []
        if not field_names:
            field_names = self._as_list(self._vector_field)
        for field_name in field_names:
            index = self._get_index(field_name)
            if index is not None:
                index_list.append(index)
        return index_list

    def _create_index(self) -> None:
        """
        Create an index on the collection.
        """
        # Check if collection exists (simpler than isinstance check)
        if not self.client.has_collection(self.collection_name):
            return

        embeddings_functions: List[EmbeddingType] = self._as_list(self.embedding_func)

        default_index_params = {
            "metric_type": "L2",
            "index_type": "AUTOINDEX",
            "params": {},
        }

        # Create indexes for embedding fields
        for vector_field, embeddings_func in zip(
            self._vector_fields_from_embedding, embeddings_functions
        ):
            if not self._get_index(vector_field):
                try:
                    if not self._index_param_map.get(vector_field, None):
                        if self._is_sparse_embedding(embeddings_func):
                            index_params_dict = {
                                "metric_type": "IP",
                                "index_type": "SPARSE_INVERTED_INDEX",
                                "params": {"drop_ratio_build": 0.2},
                            }
                        else:
                            index_params_dict = default_index_params
                        self._index_param_map[vector_field] = index_params_dict
                    else:
                        index_params_dict = self._index_param_map[vector_field]

                    # Prepare IndexParams object
                    index_params = self.client.prepare_index_params()
                    index_params.add_index(field_name=vector_field, **index_params_dict)

                    self.client.create_index(
                        collection_name=self.collection_name,
                        index_params=index_params,
                    )
                    logger.debug(
                        f"Successfully created an index on {vector_field} "
                        f"field on collection: {self.collection_name}"
                    )
                except MilvusException as e:
                    logger.error(
                        f"Failed to create an index on collection: "
                        f"{self.collection_name}"
                    )
                    raise e

        # Create indexes for built-in function fields (like BM25, TextEmbedding)
        for vector_field, builtin_function in zip(
            self._vector_fields_from_function, self._as_list(self.builtin_func)
        ):
            if not self._get_index(vector_field):
                try:
                    if not self._index_param_map.get(vector_field, None):
                        if builtin_function.type == FunctionType.BM25:
                            index_params_dict = {
                                "metric_type": "BM25",
                                "index_type": "AUTOINDEX",
                                "params": {},
                            }
                        elif builtin_function.type == FunctionType.TEXTEMBEDDING:
                            # For TextEmbedding, use COSINE metric as default
                            index_params_dict = {
                                "metric_type": "COSINE",
                                "index_type": "AUTOINDEX",
                                "params": {},
                            }
                        else:
                            raise ValueError(
                                f"Unsupported built-in function type: "
                                f"{builtin_function.type} for field: {vector_field}."
                            )
                        self._index_param_map[vector_field] = index_params_dict
                    else:
                        index_params_dict = self._index_param_map[vector_field]

                    # Prepare IndexParams object
                    index_params = self.client.prepare_index_params()
                    index_params.add_index(field_name=vector_field, **index_params_dict)

                    self.client.create_index(
                        collection_name=self.collection_name,
                        index_params=index_params,
                    )
                    logger.debug(
                        f"Successfully created an index on {vector_field} "
                        f"field on collection: {self.collection_name}"
                    )
                except MilvusException as e:
                    logger.error(
                        f"Failed to create an index on collection: "
                        f"{self.collection_name}"
                    )
                    raise e

        index_params_list: List[dict] = []
        for field in self._as_list(self._vector_field):
            index_params_list.append(self._index_param_map.get(field, {}))
        self.index_params = self._from_list(index_params_list)

    def _create_search_params(self) -> None:
        """
        Generate search params based on the current index type.
        """
        import copy

        if (
            self.client.has_collection(self.collection_name)
            and self.search_params is None
        ):
            vector_fields: List[str] = self._as_list(self._vector_field)
            search_params_list: List[dict] = []

            for vector_field in vector_fields:
                index = self._get_index(vector_field)
                if index is not None:
                    index_type: str = index["index_param"]["index_type"]
                    metric_type: str = index["index_param"]["metric_type"]
                    search_params = copy.deepcopy(
                        self.default_search_params[index_type]
                    )
                    search_params["metric_type"] = metric_type
                    search_params_list.append(search_params)
            self.search_params = self._from_list(search_params_list)

    def _load(
        self,
        partition_names: Optional[list] = None,
        replica_number: int = 1,
        timeout: Optional[float] = None,
    ) -> None:
        """
        Load the collection if available.
        """
        timeout = self.timeout or timeout

        # Check if collection exists
        if self.client.has_collection(self.collection_name) and self._get_indexes():
            if partition_names is not None:
                self.client.load_partitions(
                    collection_name=self.collection_name,
                    partition_names=partition_names,
                    replica_number=replica_number,
                    timeout=timeout,
                )
            else:
                self.client.load_collection(
                    collection_name=self.collection_name,
                    replica_number=replica_number,
                    timeout=timeout,
                )

    def _prepare_insert_list(
        self,
        texts: List[str],
        embeddings: List[List[float]] | List[List[List[float]]],
        metadatas: Optional[List[dict]] = None,
        ids: Optional[List[str]] = None,
        force_ids: bool = False,
    ) -> list[dict]:
        """Prepare insert list for batch insertion.

        Args:
            texts: List of texts to insert
            embeddings: List of embeddings corresponding to the texts
            metadatas: Optional metadata for each text
            ids: Optional IDs for each text
            force_ids: If force_ids, when auto_id is True and ids is not None,
                it will return a list containing the customized ids, otherwise,
                it will not contain the customized ids.

        Returns:
            List of dictionaries ready for insertion
        """
        insert_list: list[dict] = []

        for vector_field_embeddings in embeddings:
            assert len(texts) == len(
                vector_field_embeddings
            ), "Mismatched lengths of texts and embeddings."

        if metadatas is not None:
            assert len(texts) == len(
                metadatas
            ), "Mismatched lengths of texts and metadatas."

        for i, text in zip(range(len(texts)), texts):
            entity_dict = {}
            metadata = metadatas[i] if metadatas else {}
            if not self.auto_id or force_ids:
                entity_dict[self._primary_field] = ids[i]  # type: ignore[index]

            entity_dict[self._text_field] = text

            for vector_field, vector_field_embeddings in zip(  # type: ignore
                self._vector_fields_from_embedding, embeddings
            ):
                entity_dict[vector_field] = vector_field_embeddings[i]

            if self._metadata_field and not self.enable_dynamic_field:
                entity_dict[self._metadata_field] = metadata
            else:
                for key, value in metadata.items():
                    # if not enable_dynamic_field, skip fields not in the collection.
                    if not self.enable_dynamic_field and key not in self.fields:
                        continue
                    # If enable_dynamic_field, all fields are allowed.
                    if self.enable_dynamic_field:
                        self._dynamic_fields.add(key)
                    entity_dict[key] = value

            insert_list.append(entity_dict)

        return insert_list

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        timeout: Optional[float] = None,
        batch_size: int = 1000,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Insert text data into Milvus.

        Inserting data when the collection has not be made yet will result
        in creating a new Collection. The data of the first entity decides
        the schema of the new collection, the dim is extracted from the first
        embedding and the columns are decided by the first metadata dict.
        Metadata keys will need to be present for all inserted values. At
        the moment there is no None equivalent in Milvus.

        Args:
            texts (Iterable[str]): The texts to embed, it is assumed
                that they all fit in memory.
            metadatas (Optional[List[dict]]): Metadata dicts attached to each of
                the texts. Defaults to None.
            timeout (Optional[float]): Timeout for each batch insert. Defaults
                to None.
            batch_size (int, optional): Batch size to use for insertion.
                Defaults to 1000.
            ids (Optional[List[str]]): List of text ids. The length of each item
                should be less than 65535 bytes.

                Required and work when `auto_id` is `False`.

        Raises:
            MilvusException: Failure to add texts

        Returns:
            List[str]: The resulting keys for each inserted element.
        """
        texts = list(texts)
        if not self.auto_id and ids is None:
            warnings.warn(
                "No ids provided and auto_id is False. "
                "Setting auto_id to True automatically.",
                UserWarning,
            )
            self.auto_id = True
        elif not self.auto_id and ids:  # Check ids
            assert len(set(ids)) == len(
                texts
            ), "Different lengths of texts and unique ids are provided."
            assert all(isinstance(x, str) for x in ids), "All ids should be strings."
            assert all(
                len(x.encode()) <= 65_535 for x in ids
            ), "Each id should be a string less than 65535 bytes."

        elif self.auto_id and ids:
            logger.warning(
                "The ids parameter is ignored when auto_id is True. "
                "The ids will be generated automatically."
            )

        embeddings_functions: List[EmbeddingType] = self._as_list(self.embedding_func)
        embeddings: List = []

        for embedding_func in embeddings_functions:
            try:
                embeddings.append(embedding_func.embed_documents(texts))
            except NotImplementedError:
                embeddings.append([embedding_func.embed_query(x) for x in texts])
        # Currently, it is field-wise
        # assuming [f1, f2] embeddings functions and [a, b, c] as texts:
        # embeddings = [
        #     [f1(a), f1(b), f1(c)],
        #     [f2(a), f2(b), f2(c)]
        # ]
        # or
        # embeddings = [
        #     [f1(a), f1(b), f1(c)]
        # ]

        if len(texts) == 0:
            logger.debug("Nothing to insert, skipping.")
            return []

        # Transpose it into row-wise
        if self._is_multi_embedding:
            # transposed_embeddings = [
            #     [f1(a), f2(a)],
            #     [f1(b), f2(b)],
            #     [f1(c), f2(c)]
            # ]
            transposed_embeddings = [
                [embeddings[j][i] for j in range(len(embeddings))]
                for i in range(len(embeddings[0]))
            ]
        else:
            # transposed_embeddings = [
            #     f1(a),
            #     f1(b),
            #     f1(c)
            # ]
            transposed_embeddings = embeddings[0] if len(embeddings) > 0 else []

        return self.add_embeddings(
            texts=texts,
            embeddings=transposed_embeddings,
            metadatas=metadatas,
            timeout=timeout,
            batch_size=batch_size,
            ids=ids,
            **kwargs,
        )

    def add_embeddings(
        self,
        texts: List[str],
        embeddings: List[List[float]] | List[List[List[float]]],
        metadatas: Optional[List[dict]] = None,
        timeout: Optional[float] = None,
        batch_size: int = 1000,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Insert text data with embeddings vectors into Milvus.

        This method inserts a batch of text embeddings into a Milvus collection.
        If the collection is not initialized, it will automatically initialize
        the collection based on the embeddings,metadatas, and other parameters.
        The embeddings are expected to be pre-generated using compatible embedding
        functions, and the metadata associated with each text is optional but
        must match the number of texts.

        Args:
            texts (List[str]): the texts to insert
            embeddings (List[List[float]] | List[List[List[float]]]):
                A vector embeddings for each text (in case of a single vector)
                or list of vectors for each text (in case of multi-vector)
            metadatas (Optional[List[dict]]): Metadata dicts attached to each of
                the texts. Defaults to None.
            timeout (Optional[float]): Timeout for each batch insert. Defaults
                to None.
            batch_size (int, optional): Batch size to use for insertion.
                Defaults to 1000.
            ids (Optional[List[str]]): List of text ids. The length of each item
                should be less than 65535 bytes. Required and work when auto_id is
                False.

        Raises:
            MilvusException: Failure to add texts and embeddings

        Returns:
            List[str]: The resulting keys for each inserted element.
        """

        if embeddings:
            # row-wise -> field-wise
            if not self._is_multi_embedding:
                embeddings = [[embedding] for embedding in embeddings]  # type: ignore
            # transposed_embeddings = [
            #     [f1(a), f2(a)],
            #     [f1(b), f2(b)],
            #     [f1(c), f2(c)]
            # ]
            # Transpose embeddings to make it a list of embeddings of each type.
            embeddings = [  # type: ignore
                [embeddings[j][i] for j in range(len(embeddings))]
                for i in range(len(embeddings[0]))
            ]
            # embeddings = [
            #     [f1(a), f1(b), f1(c)],
            #     [f2(a), f2(b), f2(c)]
            # ]

        # If the collection hasn't been initialized yet, perform all steps to do so
        if not self.client.has_collection(self.collection_name):
            kwargs = {"embeddings": embeddings, "metadatas": metadatas}
            if self.partition_names:
                kwargs["partition_names"] = self.partition_names
            if self.replica_number:
                kwargs["replica_number"] = self.replica_number
            if self.timeout:
                kwargs["timeout"] = self.timeout
            self._init(**kwargs)

        insert_list = self._prepare_insert_list(
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        # Total insert count
        total_count = len(insert_list)

        pks: list[str] = []

        for i in range(0, total_count, batch_size):
            # Grab end index
            end = min(i + batch_size, total_count)
            batch_insert_list = insert_list[i:end]
            # Insert into the collection.
            try:
                timeout = self.timeout or timeout
                res = self.client.insert(
                    self.collection_name,
                    batch_insert_list,
                    timeout=timeout,
                    **kwargs,
                )
                pks.extend(res["ids"])
            except MilvusException as e:
                self._handle_batch_operation_exception(
                    e, batch_insert_list, i, total_count, "insert"
                )
        return pks

    def _handle_batch_operation_exception(
        self,
        e: MilvusException,
        batch_list: list[dict],
        batch_index: int,
        total_count: int,
        operation_name: str,
    ) -> None:
        """Handle batch operation exceptions with detailed logging.

        Args:
            e: The MilvusException that occurred
            batch_list: The batch list that caused the exception
            batch_index: Current batch index (0-based)
            total_count: Total number of entities
            operation_name: Name of the operation (e.g., "insert", "upsert")

        Raises:
            MilvusException: Re-raises the original exception after logging
        """
        first_entity = {}
        if batch_list:
            first_entity = batch_list[0]
        log_entity = {}
        for k, v in first_entity.items():
            if isinstance(v, list) and len(v) > 10:
                log_entity[k] = f"{v[:10]}... (truncated, total len: {len(v)})"
            else:
                log_entity[k] = v
        logger.error(
            "Failed to %s batch starting at entity: %s/%s. First entity data: %s",
            operation_name,
            batch_index + 1,
            total_count,
            log_entity,
        )
        raise e

    def _field_embedding(self, field: str) -> Optional[EmbeddingType]:
        if field in self._vector_fields_from_function:
            return None
        if field not in self._vector_fields_from_embedding:
            raise ValueError(f"Unknown vector_field: {field!r}")
        position = self._vector_fields_from_embedding.index(field)
        encoders: List[EmbeddingType] = self._as_list(self.embedding_func)
        return encoders[position]

    def _search_target(
        self, field: Optional[str], param: Optional[dict]
    ) -> tuple[str, dict]:
        fields = self._as_list(self._vector_field)
        if field is None:
            if self._is_multi_vector:
                raise ValueError(
                    "Specify vector_field when searching by vector "
                    "in a multi-vector collection."
                )
            field = fields[0]
        if field not in fields:
            raise ValueError(f"Unknown vector_field: {field!r}")
        if param is None:
            params = self._as_list(self.search_params)
            if len(params) != len(fields):
                raise ValueError("Expected search parameters for each vector field.")
            param = params[fields.index(field)]
        return field, param

    def _collection_search(
        self,
        embedding_or_text: List[float] | Dict[int, float] | str,
        k: int = 4,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[List[List[dict]]]:
        """Perform a search on an embedding or a query text and return milvus search
        results.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search.md

        Args:
            embedding_or_text (List[float] | Dict[int, float] | str): The embedding
                vector or query text being searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[List[dict]]: Milvus search result.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return None

        field, param = self._search_target(kwargs.pop("vector_field", None), param)
        output_fields = self._get_output_fields()
        col_search_res = self.client.search(
            self.collection_name,
            data=[embedding_or_text],
            anns_field=field,
            search_params=param,
            limit=k,
            filter=expr,
            output_fields=output_fields,
            timeout=self.timeout or timeout,
            **kwargs,
        )
        return col_search_res

    def _collection_hybrid_search(
        self,
        query: str,
        k: int = 4,
        param: Optional[dict | list[dict]] = None,
        expr: Optional[str] = None,
        fetch_k: Optional[int] = 4,
        reranker: Optional[Function] = None,
        ranker_type: Optional[Literal["rrf", "weighted"]] = None,
        ranker_params: Optional[dict] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[List[List[dict]]]:
        """
        Perform a hybrid search on a query string and return milvus search results.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/hybrid_search.md

        Args:
            query (str): The text being searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict | list[dict], optional): The search params for the specified
                index. Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            fetch_k (int, optional): The amount of pre-fetching results for each query.
                Defaults to 4.
            reranker (Function, optional): Function object with FunctionType.RERANK.
                New way to specify reranker. Supports all reranker types:
                weighted, rrf, boost, decay, model.
            ranker_type (str, optional): (Deprecated) Use 'reranker' instead.
                The type of ranker to use. Defaults to None.
            ranker_params (dict, optional): (Deprecated) Use 'reranker' instead.
                The parameters for the ranker. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.hybrid_search() keyword arguments.

        Returns:
            List[List[dict]]: Milvus search result.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return None

        search_requests = []
        # Handle reranker parameter
        reranker_obj = None

        if reranker is not None:
            # New way: use Function object directly
            assert (
                reranker.type == FunctionType.RERANK
            ), f"Expected FunctionType.RERANK, got {reranker.type}"
            # Function rerankers require Milvus 2.6+ for consistent results.
            reranker_obj = reranker
            if ranker_type is not None or ranker_params is not None:
                warnings.warn(
                    "Both 'ranker_type' and 'ranker_params' are provided. "
                    "Will use 'reranker' parameter instead of"
                    " 'ranker_type' and 'ranker_params'.",
                    DeprecationWarning,
                    stacklevel=2,
                )
        else:
            # Old way: use ranker_type and ranker_params (deprecated)
            warnings.warn(
                "The 'ranker_type' and 'ranker_params' parameters are deprecated. "
                "Please use the 'reranker' parameter with a Function object instead. "
                "See https://milvus.io/docs/weighted-ranker.md and "
                "https://milvus.io/docs/rrf-ranker.md for more information.",
                DeprecationWarning,
                stacklevel=2,
            )
            reranker_obj = self._create_ranker(
                ranker_type=ranker_type,
                ranker_params=ranker_params or {},
            )
        if not param:
            param_list = self._as_list(self.search_params)
        else:
            assert len(self._as_list(param)) == len(
                self._as_list(self.search_params)
            ), (
                f"The number of search params ({len(self._as_list(param))})"
                f" does not match the number of vector fields "
                f"({len(self._as_list(self._vector_field))})."
                f" All vector fields are: {(self._as_list(self._vector_field))},"
                " please provide a list of search params for each vector field."
            )
            param_list = self._as_list(param)
        for field, param_dict in zip(self._vector_field, param_list):
            search_data: List[float] | Dict[int, float] | str
            if field in self._vector_fields_from_embedding:
                embedding_func: EmbeddingType = self._as_list(self.embedding_func)[  # type: ignore
                    self._vector_fields_from_embedding.index(field)
                ]
                search_data = embedding_func.embed_query(query)
            else:
                search_data = query
            request = AnnSearchRequest(
                data=[search_data],
                anns_field=field,
                param=param_dict,
                limit=fetch_k,
                expr=expr,
            )
            search_requests.append(request)
        output_fields = self._get_output_fields()
        col_search_res = self.client.hybrid_search(
            self.collection_name,
            reqs=search_requests,
            ranker=reranker_obj,
            limit=k,
            output_fields=output_fields,
            timeout=self.timeout or timeout,
            **kwargs,
        )
        return col_search_res

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        param: Optional[dict | list[dict]] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform a similarity search against the query string.

        Args:
            query (str): The text to search.
            k (int, optional): How many results to return. Defaults to 4.
            param (dict | list[dict], optional): The search params for the index type.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (int, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Omit to keep hybrid search.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Document]: Document results for search.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []
        timeout = self.timeout or timeout
        res = self.similarity_search_with_score(
            query=query, k=k, param=param, expr=expr, timeout=timeout, **kwargs
        )
        return [doc for doc, _ in res]

    def similarity_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform a similarity search against the query string.

        Args:
            embedding (List[float]): The embedding vector to search.
            k (int, optional): How many results to return. Defaults to 4.
            param (dict, optional): The search params for the index type.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (int, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Required for multi-vector collections.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Document]: Document results for search.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []
        timeout = self.timeout or timeout
        res = self.similarity_search_with_score_by_vector(
            embedding=embedding, k=k, param=param, expr=expr, timeout=timeout, **kwargs
        )
        return [doc for doc, _ in res]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        param: Optional[dict | list[dict]] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Perform a search on a query string and return results with score.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search.md

        Args:
            query (str): The text being searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict | list[dict], optional): The search params for the specified
                index. Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Omit to keep hybrid search.
            kwargs: MilvusClient.search() or hybrid_search() keyword arguments.

        Returns:
            List[Tuple[Document, float]]: List of result doc and score.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []

        field = kwargs.get("vector_field")
        if field is not None:
            if isinstance(param, list):
                raise ValueError(
                    "Pass a single search parameter dict for vector_field."
                )
            encoder = self._field_embedding(field)
            data = query if encoder is None else encoder.embed_query(query)
            col_search_res = self._collection_search(
                embedding_or_text=data,
                k=k,
                param=param,
                expr=expr,
                timeout=timeout,
                **kwargs,
            )
        elif self._is_multi_vector:
            col_search_res = self._collection_hybrid_search(
                query=query, k=k, param=param, expr=expr, timeout=timeout, **kwargs
            )

        else:
            assert len(self._as_list(param)) <= 1, (
                "When there is only one vector field, you can not provide multiple "
                "search param dicts."
            )
            param = cast(Optional[dict], self._from_list(param))
            if (
                len(self._as_list(self.embedding_func)) == 1  # type: ignore[arg-type]
                and len(self._as_list(self.builtin_func)) == 0
            ):
                embedding = self._as_list(self.embedding_func)[0].embed_query(query)  # type: ignore
                col_search_res = self._collection_search(
                    embedding_or_text=embedding,
                    k=k,
                    param=param,
                    expr=expr,
                    timeout=timeout,
                    **kwargs,
                )
            elif (
                len(self._as_list(self.embedding_func)) == 0  # type: ignore[arg-type]
                and len(self._as_list(self.builtin_func)) == 1
            ):
                col_search_res = self._collection_search(
                    embedding_or_text=query,
                    k=k,
                    param=param,
                    expr=expr,
                    timeout=timeout,
                    **kwargs,
                )
            else:
                raise RuntimeError(
                    "Check either it's multi vectors or single vector with "
                    "only one embedding/builtin function."
                )

        return self._parse_documents_from_search_results(col_search_res)

    def similarity_search_with_score_by_vector(
        self,
        embedding: List[float] | Dict[int, float],
        k: int = 4,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Perform a search on an embedding and return results with score.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search.md

        Args:
            embedding (List[float] | Dict[int, float]): The embedding vector being
                searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Required for multi-vector collections.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Tuple[Document, float]]: Result doc and score.
        """
        col_search_res = self._collection_search(
            embedding_or_text=embedding,
            k=k,
            param=param,
            expr=expr,
            timeout=timeout,
            **kwargs,
        )
        return self._parse_documents_from_search_results(col_search_res)

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform a search and return results that are reordered by MMR.

        Args:
            query (str): The text being searched.
            k (int, optional): How many results to give. Defaults to 4.
            fetch_k (int, optional): Total results to select k from.
                Defaults to 20.
            lambda_mult: Number between 0 and 1 that determines the degree
                        of diversity among the results with 0 corresponding
                        to maximum diversity and 1 to minimum diversity.
                        Defaults to 0.5
            param (dict, optional): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.search() keyword arguments.


        Returns:
            List[Document]: Document results for search.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []

        assert (
            len(self._as_list(self.embedding_func)) == 1  # type: ignore[arg-type]
        ), "You must set only one embedding function for MMR search."
        if len(self._vector_fields_from_function) > 0:
            logger.warning(
                "MMR search will only use the embedding function, "
                "without the built-in functions."
            )

        embedding = self._as_list(self.embedding_func)[0].embed_query(query)  # type: ignore
        timeout = self.timeout or timeout
        return self.max_marginal_relevance_search_by_vector(
            embedding=embedding,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            param=param,
            expr=expr,
            timeout=timeout,
            **kwargs,
        )

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: list[float] | dict[int, float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform a search and return results that are reordered by MMR.

        Args:
            embedding (list[float] | dict[int, float]): The embedding vector being
                searched.
            k (int, optional): How many results to give. Defaults to 4.
            fetch_k (int, optional): Total results to select k from.
                Defaults to 20.
            lambda_mult: Number between 0 and 1 that determines the degree
                        of diversity among the results with 0 corresponding
                        to maximum diversity and 1 to minimum diversity.
                        Defaults to 0.5
            param (dict, optional): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Document]: Document results for search.
        """
        col_search_res = self._collection_search(
            embedding_or_text=embedding,
            k=fetch_k,
            param=param,
            expr=expr,
            timeout=timeout,
            **kwargs,
        )
        if col_search_res is None:
            return []
        ids = []
        documents = []
        scores = []
        for result in col_search_res[0]:
            doc = self._parse_document(result["entity"])
            documents.append(doc)
            scores.append(result["distance"])
            ids.append(result.get(self._primary_field, "id"))

        vectors = self.client.query(
            self.collection_name,
            filter=f"{self._primary_field} in {ids}",
            output_fields=[self._primary_field, self._vector_field],
            timeout=timeout,
        )
        # Reorganize the results from query to match search order.
        vectors = {x[self._primary_field]: x[self._vector_field] for x in vectors}

        ordered_result_embeddings = [vectors[x] for x in ids]

        # Get the new order of results.
        new_ordering = maximal_marginal_relevance(
            np.array(embedding), ordered_result_embeddings, k=k, lambda_mult=lambda_mult
        )

        # Reorder the values and return.
        ret = []
        for x in new_ordering:
            # Function can return -1 index
            if x == -1:
                break
            else:
                ret.append(documents[x])
        return ret

    def _similarity_search_with_relevance_scores(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        if kwargs.get("vector_field") is None:
            return super()._similarity_search_with_relevance_scores(query, k, **kwargs)
        normalize = self._field_relevance_score_fn(kwargs["vector_field"])
        hits = self.similarity_search_with_score(query, k, **kwargs)
        return [(doc, normalize(score)) for doc, score in hits]

    async def _asimilarity_search_with_relevance_scores(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        if kwargs.get("vector_field") is None:
            return await super()._asimilarity_search_with_relevance_scores(
                query, k, **kwargs
            )
        normalize = self._field_relevance_score_fn(kwargs["vector_field"])
        hits = await self.asimilarity_search_with_score(query, k, **kwargs)
        return [(doc, normalize(score)) for doc, score in hits]

    def _field_relevance_score_fn(self, field: str) -> Callable[[float], float]:
        encoder = self._field_embedding(field)
        index = self._get_index(field)
        if not index:
            raise ValueError(f"No index for vector field {field!r}.")
        params = index["index_param"]
        if (encoder is not None and self._is_sparse_embedding(encoder)) or str(
            params.get("index_type")
        ).startswith("SPARSE"):
            raise ValueError("No supported normalization function for sparse indexes.")
        return self._metric_relevance_score_fn(params["metric_type"])

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        """
        The 'correct' relevance function
        may differ depending on a few things, including:
        - the distance / similarity metric used by the VectorStore
        - the scale of your embeddings (OpenAI's are unit normed. Many others are not!)
        - embedding dimensionality
        - etc.
        """
        indexes = self._get_indexes()
        if not indexes:
            raise ValueError(
                "No index params provided. Could not determine relevance function."
            )
        if self._is_multi_embedding or self._is_multi_function:
            raise ValueError(
                "No supported normalization function for multi vectors. "
                "Could not determine relevance function."
            )
        if self._is_sparse:
            raise ValueError(
                "No supported normalization function for sparse indexes. "
                "Could not determine relevance function."
            )

        if not self.index_params:
            logger.warning(
                "No index params provided. Could not determine relevance function. "
                "Use L2 distance as default."
            )
            return self._metric_relevance_score_fn("L2")
        indexes_params = self._as_list(self.index_params)
        if len(indexes_params) > 1:
            raise ValueError(
                "No supported normalization function for multi vectors. "
                "Could not determine relevance function."
            )
        # In the left case, the len of indexes_params is 1.
        metric_type = indexes_params[0]["metric_type"]
        return self._metric_relevance_score_fn(metric_type)

    @staticmethod
    def _metric_relevance_score_fn(metric_type: str) -> Callable[[float], float]:
        def _map_l2_to_similarity(l2_distance: float) -> float:
            """Return a similarity score on a scale [0, 1].
            It is recommended that the original vector is normalized,
            Milvus only calculates the value before applying square root.
            l2_distance range: (0 is most similar, 4 most dissimilar)
            See
            https://milvus.io/docs/metric.md?tab=floating#Euclidean-distance-L2
            """
            return 1 - l2_distance / 4.0

        def _map_ip_to_similarity(ip_score: float) -> float:
            """Return a similarity score on a scale [0, 1].
            It is recommended that the original vector is normalized,
            ip_score range: (1 is most similar, -1 most dissimilar)
            See
            https://milvus.io/docs/metric.md?tab=floating#Inner-product-IP
            https://milvus.io/docs/metric.md?tab=floating#Cosine-Similarity
            """
            return (ip_score + 1) / 2.0

        if metric_type == "L2":
            return _map_l2_to_similarity
        elif metric_type in ["IP", "COSINE"]:
            return _map_ip_to_similarity
        else:
            raise ValueError(
                f"No supported normalization function for metric type: {metric_type}."
            )

    def delete(
        self, ids: Optional[List[str]] = None, expr: Optional[str] = None, **kwargs: str
    ) -> Optional[bool]:
        """Delete by vector ID or boolean expression.
        Refer to [Milvus documentation](https://milvus.io/docs/delete_data.md)
        for notes and examples of expressions.

        Args:
            ids: List of ids to delete.
            expr: Boolean expression that specifies the entities to delete.
            kwargs: Other parameters in Milvus delete api.

        Returns:
            Optional[bool]: True if deletion is successful,
            False otherwise.
        """
        if isinstance(ids, list) and len(ids) > 0:
            if expr is not None:
                logger.warning(
                    "Both ids and expr are provided. Ignore expr and delete by ids."
                )
            expr = f"{self._primary_field} in {ids}"
        else:
            assert isinstance(
                expr, str
            ), "Either ids list or expr string must be provided."
        try:
            self.client.delete(self.collection_name, filter=expr, **kwargs)
            return True
        except MilvusException as e:
            logger.error(
                "Failed to delete entities: %s error: %s", self.collection_name, e
            )
            return False

    def drop(self) -> None:
        """
        Delete all the content in the index, by dropping the collection.
        """
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)
            # Clear the collection cache
            self._col_cache = None
            self._cache_key = None

            # https://github.com/milvus-io/pymilvus/issues/3058
            # Clear schema cache from sync client
            try:
                conn = self.client._get_connection()
                if (
                    hasattr(conn, "schema_cache")
                    and self.collection_name in conn.schema_cache
                ):
                    conn.schema_cache.pop(self.collection_name, None)
            except Exception as e:
                logger.warning(
                    f"Failed to clear sync schema cache for {self.collection_name}: {e}"
                )

    @classmethod
    def from_texts(
        cls,
        texts: List[str],
        embedding: Optional[Union[EmbeddingType, List[EmbeddingType]]],
        metadatas: Optional[List[dict]] = None,
        collection_name: str = "LangChainCollection",
        connection_args: Optional[Dict[str, Any]] = None,
        consistency_level: str = "Session",
        index_params: Optional[Union[dict, List[dict]]] = None,
        search_params: Optional[Union[dict, List[dict]]] = None,
        drop_old: bool = False,
        *,
        ids: Optional[List[str]] = None,
        auto_id: bool = False,
        builtin_function: Optional[
            Union[BaseMilvusBuiltInFunction, List[BaseMilvusBuiltInFunction]]
        ] = None,
        **kwargs: Any,
    ) -> Milvus:
        """Create a Milvus collection, indexes it with HNSW, and insert data.

        Args:
            texts: Text data.
            embedding: Embedding function.
            metadatas: Metadata for each text if it exists.
            collection_name: Collection name to use.
            connection_args: Connection args to use. Defaults to
                `DEFAULT_MILVUS_CONNECTION`.
            consistency_level: Which consistency level to use.
            index_params: Which `index_params` to use.
            search_params: Which search params to use.
            drop_old: Whether to drop the collection with that name if it exists.
            ids: List of text ids.
            auto_id: Whether to enable auto id for primary key.

                If `False`, you need to provide text ids (string less than `65535`
                bytes).

                If `True`, Milvus will generate unique integers as primary keys.
            builtin_function: Built-in function to use.
            **kwargs: Other parameters in Milvus Collection.
        Returns:
            Milvus: Milvus Vector Store
        """
        if isinstance(ids, list) and len(ids) > 0:
            if auto_id:
                logger.warning(
                    "Both ids and auto_id are provided. Ignore auto_id and use ids."
                )
            auto_id = False
        else:
            auto_id = True

        vector_db = cls(
            embedding_function=embedding,
            collection_name=collection_name,
            connection_args=connection_args,
            consistency_level=consistency_level,
            index_params=index_params,
            search_params=search_params,
            drop_old=drop_old,
            auto_id=auto_id,
            builtin_function=builtin_function,
            **kwargs,
        )
        vector_db.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return vector_db

    def _parse_document(self, data: dict) -> Document:
        vector_fields: List[str] = self._as_list(self._vector_field)
        for vector_field in vector_fields:
            if vector_field in data:
                data.pop(vector_field)
        return Document(
            page_content=data.pop(self._text_field),
            metadata=data.pop(self._metadata_field) if self._metadata_field else data,
        )

    def _parse_documents_from_search_results(
        self,
        col_search_res: Optional[List[List[dict]]],
    ) -> List[Tuple[Document, float]]:
        if not col_search_res:
            return []
        ret = []
        for result in col_search_res[0]:
            doc = self._parse_document(result["entity"])
            pair = (doc, result["distance"])
            ret.append(pair)
        return ret

    def add_documents(self, documents: List[Document], **kwargs: Any) -> List[str]:
        """Run more documents through the embeddings and add to the vectorstore.

        Args:
            documents: Documents to add to the vectorstore.

        Returns:
            List of IDs of the added texts.
        """
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        return self.add_texts(texts, metadatas, **kwargs)

    def get_pks(self, expr: str, **kwargs: Any) -> List[int] | None:
        """Get primary keys with expression

        Args:
            expr: Expression - E.g: "id in [1, 2]", or "title LIKE 'Abc%'"

        Returns:
            List[int]: List of IDs (Primary Keys)
        """

        if self.col is None:
            logger.debug("No existing collection to get pk.")
            return None

        try:
            query_result = self.client.query(
                self.collection_name,
                filter=expr,
                output_fields=[self._primary_field],
            )
        except MilvusException as exc:
            logger.error("Failed to get ids: %s error: %s", self.collection_name, exc)
            raise exc
        pks = [item.get(self._primary_field) for item in query_result]
        return pks

    def upsert(  # type: ignore
        self,
        ids: Optional[List[str]] = None,
        documents: List[Document] | None = None,
        batch_size: int = 1000,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Update/Insert documents to the vectorstore.

        Args:
            ids: IDs to update - Let's call get_pks to get ids with expression \n
            documents (List[Document]): Documents to add to the vectorstore.

        """

        if documents is None or len(documents) == 0:
            logger.debug("No documents to upsert.")
            return

        if not ids:
            self.add_documents(documents=documents, **kwargs)
        else:
            assert len(set(ids)) == len(
                documents
            ), "Different lengths of documents and unique ids are provided."

        embeddings_functions: List[EmbeddingType] = self._as_list(self.embedding_func)
        embeddings: List = []
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        for embedding_func in embeddings_functions:
            try:
                embeddings.append(embedding_func.embed_documents(texts))
            except NotImplementedError:
                embeddings.append([embedding_func.embed_query(x) for x in texts])

        upsert_list = self._prepare_insert_list(
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
            force_ids=True,
        )

        # Total upsert count
        total_count = len(upsert_list)

        for i in range(0, total_count, batch_size):
            # Grab end index
            end = min(i + batch_size, total_count)
            batch_upsert_list = upsert_list[i:end]
            # Upsert into the collection.
            try:
                timeout = self.timeout or timeout
                self.client.upsert(
                    self.collection_name,
                    batch_upsert_list,
                    timeout=timeout,
                    **kwargs,
                )
            except MilvusException as e:
                self._handle_batch_operation_exception(
                    e, batch_upsert_list, i, total_count, "upsert"
                )
        return

    @staticmethod
    def _as_list(value: Optional[Union[T, List[T]]]) -> List[T]:
        """Try to cast a value to a list"""
        if not value:
            return []
        return [value] if not isinstance(value, list) else value

    @staticmethod
    def _from_list(value: Optional[Union[T, List[T]]]) -> Optional[Union[T, List[T]]]:
        """Try to cast a list to a single value"""
        if isinstance(value, list) and len(value) == 1:
            return value[0]
        return value

    def _create_ranker(
        self,
        ranker_type: Optional[Literal["rrf", "weighted"]],
        ranker_params: dict,
    ) -> Any:
        """A Ranker factory method (legacy support)

        Note: WeightedRanker and RRFRanker are imported inside this method
        for future compatibility. If import fails, users should use Function
        instead.
        """
        # Try to import legacy rankers (for future compatibility)
        try:
            from pymilvus import RRFRanker, WeightedRanker
        except ImportError:
            raise ImportError(
                "WeightedRanker and RRFRanker are no longer available. "
                "Please update pymilvus and langchain-milvus to the latest versions, "
                "and use the 'reranker' parameter with a Function object instead. "
                "See https://milvus.io/docs/weighted-ranker.md and "
                "https://milvus.io/docs/rrf-ranker.md for more information."
            )

        default_weights = [1.0] * len(self._as_list(self._vector_field))
        if not ranker_type:
            return WeightedRanker(*default_weights)

        if ranker_type == "weighted":
            weights = ranker_params.get("weights", default_weights)
            return WeightedRanker(*weights)
        elif ranker_type == "rrf":
            k = ranker_params.get("k", None)
            if k:
                return RRFRanker(k)
            return RRFRanker()
        else:
            logger.error(
                "Ranker %s does not exist. "
                "Please use one of the following rankers: %s, %s",
                ranker_type,
                "weighted",
                "rrf",
            )
            raise ValueError("Unrecognized ranker of type %s", ranker_type)

    def _remove_forbidden_fields(self, fields: List[str]) -> List[str]:
        """Vector fields are not allowed as default output fields in Milvus."""
        forbidden_fields = list(self._as_list(self._vector_field))
        for builtin_function in self._as_list(self.builtin_func):
            if builtin_function.type == FunctionType.BM25:
                forbidden_fields.extend(
                    self._as_list(builtin_function.output_field_names)
                )
        return [field for field in fields if field not in forbidden_fields]

    def _get_output_fields(self) -> List[str]:
        fields = self.fields[:]
        if self.enable_dynamic_field:
            fields.append("$meta")
            fields.extend(sorted(self._dynamic_fields))
        return self._remove_forbidden_fields(list(dict.fromkeys(fields)))

    def search_by_metadata(
        self, expr: str, fields: Optional[List[str]] = None, limit: int = 10
    ) -> List[Document]:
        """
        Searches the Milvus vector store based on metadata conditions.

        This function performs a metadata-based query using an expression
        that filters stored documents without vector similarity.

        Args:
            expr (str): A filtering expression (e.g., `"city == 'Seoul'"`).
            fields (Optional[List[str]]): List of fields to retrieve.
                                          If None, retrieves all available fields.
            limit (int): Maximum number of results to return.

        Returns:
            List[Document]: List of documents matching the metadata filter.
        """
        from pymilvus import MilvusException

        if self.col is None:
            logger.debug("No existing collection to search.")
            return []

        # Default to retrieving all fields if none are provided
        if fields is None:
            fields = self.fields

        # Ensure the text field is included in the output fields
        if self._text_field not in fields:
            fields.append(self._text_field)

        try:
            results = self.client.query(
                self.collection_name,
                filter=expr,
                output_fields=fields,
                limit=limit,
            )
            return [
                Document(page_content=result[self._text_field], metadata=result)
                for result in results
            ]
        except MilvusException as e:
            logger.error(f"Metadata search failed: {e}")
            return []

    async def aadd_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        timeout: Optional[float] = None,
        batch_size: int = 1000,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Insert text data into Milvus asynchronously.

        Inserting data when the collection has not be made yet will result
        in creating a new Collection. The data of the first entity decides
        the schema of the new collection, the dim is extracted from the first
        embedding and the columns are decided by the first metadata dict.
        Metadata keys will need to be present for all inserted values. At
        the moment there is no None equivalent in Milvus.

        Args:
            texts (Iterable[str]): The texts to embed, it is assumed
                that they all fit in memory.
            metadatas (Optional[List[dict]]): Metadata dicts attached to each of
                the texts. Defaults to None.
            timeout (Optional[float]): Timeout for each batch insert. Defaults
                to None.
            batch_size (int, optional): Batch size to use for insertion.
                Defaults to 1000.
            ids (Optional[List[str]]): List of text ids. The length of each item
                should be less than 65535 bytes. Required and work when auto_id
                is False.

        Raises:
            MilvusException: Failure to add texts

        Returns:
            List[str]: The resulting keys for each inserted element.
        """
        texts = list(texts)
        if not self.auto_id and ids is None:
            warnings.warn(
                "No ids provided and auto_id is False. "
                "Setting auto_id to True automatically.",
                UserWarning,
            )
            self.auto_id = True
        elif not self.auto_id and ids:  # Check ids
            assert len(set(ids)) == len(
                texts
            ), "Different lengths of texts and unique ids are provided."

        elif self.auto_id and ids:
            logger.warning(
                "The ids parameter is ignored when auto_id is True. "
                "The ids will be generated automatically."
            )

        embeddings_functions: List[EmbeddingType] = self._as_list(self.embedding_func)
        embeddings: List = []

        for embedding_func in embeddings_functions:
            try:
                embeddings.append(await embedding_func.aembed_documents(texts))
            except NotImplementedError:
                embeddings.append([await embedding_func.aembed_query(x) for x in texts])

        if len(texts) == 0:
            logger.debug("Nothing to insert, skipping.")
            return []

        # Transpose it into row-wise
        if self._is_multi_embedding:
            transposed_embeddings = [
                [embeddings[j][i] for j in range(len(embeddings))]
                for i in range(len(embeddings[0]))
            ]
        else:
            transposed_embeddings = embeddings[0] if len(embeddings) > 0 else []

        return await self.aadd_embeddings(
            texts=texts,
            embeddings=transposed_embeddings,
            metadatas=metadatas,
            timeout=timeout,
            batch_size=batch_size,
            ids=ids,
            **kwargs,
        )

    async def aadd_embeddings(
        self,
        texts: List[str],
        embeddings: List[List[float]] | List[List[List[float]]],
        metadatas: Optional[List[dict]] = None,
        timeout: Optional[float] = None,
        batch_size: int = 1000,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Insert text data with embeddings vectors into Milvus asynchronously.

        This method inserts a batch of text embeddings into a Milvus collection.
        If the collection is not initialized, it will automatically initialize
        the collection based on the embeddings,metadatas, and other parameters.
        The embeddings are expected to be pre-generated using compatible embedding
        functions, and the metadata associated with each text is optional but
        must match the number of texts.

        Args:
            texts (List[str]): the texts to insert
            embeddings (List[List[float]] | List[List[List[float]]]):
                A vector embeddings for each text (in case of a single vector)
                or list of vectors for each text (in case of multi-vector)
            metadatas (Optional[List[dict]]): Metadata dicts attached to each of
                the texts. Defaults to None.
            timeout (Optional[float]): Timeout for each batch insert. Defaults
                to None.
            batch_size (int, optional): Batch size to use for insertion.
                Defaults to 1000.
            ids (Optional[List[str]]): List of text ids. The length of each item
                should be less than 65535 bytes. Required and work when auto_id is
                False.

        Raises:
            MilvusException: Failure to add texts and embeddings

        Returns:
            List[str]: The resulting keys for each inserted element.
        """

        if embeddings:
            # row-wise -> field-wise
            if not self._is_multi_embedding:
                embeddings = [[embedding] for embedding in embeddings]  # type: ignore
            # Transpose embeddings to make it a list of embeddings of each type.
            embeddings = [  # type: ignore
                [embeddings[j][i] for j in range(len(embeddings))]
                for i in range(len(embeddings[0]))
            ]

        # If the collection hasn't been initialized yet, perform all steps to do so
        if not await self.aclient.has_collection(self.collection_name):
            kwargs = {"embeddings": embeddings, "metadatas": metadatas}
            if self.partition_names:
                kwargs["partition_names"] = self.partition_names
            if self.replica_number:
                kwargs["replica_number"] = self.replica_number
            if self.timeout:
                kwargs["timeout"] = self.timeout
            self._init(**kwargs)

        insert_list = self._prepare_insert_list(
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        # Total insert count
        total_count = len(insert_list)

        pks: list[str] = []

        for i in range(0, total_count, batch_size):
            # Grab end index
            end = min(i + batch_size, total_count)
            batch_insert_list = insert_list[i:end]
            # Insert into the collection.
            try:
                timeout = self.timeout or timeout
                res = await self.aclient.insert(
                    self.collection_name,
                    batch_insert_list,
                    timeout=timeout,
                    **kwargs,
                )
                pks.extend(res["ids"])
            except MilvusException as e:
                self._handle_batch_operation_exception(
                    e, batch_insert_list, i, total_count, "insert"
                )
        return pks

    async def _acollection_search(
        self,
        embedding_or_text: List[float] | Dict[int, float] | str,
        k: int = 4,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[List[List[dict]]]:
        """Perform an async search on an embedding or a query text and return milvus
        search results.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search.md

        Args:
            embedding_or_text (List[float] | Dict[int, float] | str): The embedding
                vector or query text being searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[List[dict]]: Milvus search result.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return None

        field, param = self._search_target(kwargs.pop("vector_field", None), param)
        output_fields = self._get_output_fields()
        col_search_res = await self.aclient.search(
            self.collection_name,
            data=[embedding_or_text],
            anns_field=field,
            search_params=param,
            limit=k,
            filter=expr,
            output_fields=output_fields,
            timeout=self.timeout or timeout,
            **kwargs,
        )
        return col_search_res

    async def _acollection_hybrid_search(
        self,
        query: str,
        k: int = 4,
        param: Optional[dict | list[dict]] = None,
        expr: Optional[str] = None,
        fetch_k: Optional[int] = 4,
        reranker: Optional[Function] = None,
        ranker_type: Optional[Literal["rrf", "weighted"]] = None,
        ranker_params: Optional[dict] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[List[List[dict]]]:
        """
        Perform an async hybrid search on a query string and return milvus search
        results.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/hybrid_search.md

        Args:
            query (str): The text being searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict | list[dict], optional): The search params for the specified
                index. Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            fetch_k (int, optional): The amount of pre-fetching results for each query.
                Defaults to 4.
            reranker (Function, optional): Function object with FunctionType.RERANK.
                New way to specify reranker. Supports all reranker types:
                weighted, rrf, boost, decay, model.
            ranker_type (str, optional): (Deprecated) Use 'reranker' instead.
                The type of ranker to use. Defaults to None.
            ranker_params (dict, optional): (Deprecated) Use 'reranker' instead.
                The parameters for the ranker. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.hybrid_search() keyword arguments.

        Returns:
            List[List[dict]]: Milvus search result.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return None

        search_requests = []
        # Handle reranker parameter
        reranker_obj = None

        if reranker is not None:
            # New way: use Function object directly
            assert (
                reranker.type == FunctionType.RERANK
            ), f"Expected FunctionType.RERANK, got {reranker.type}"
            # Function rerankers require Milvus 2.6+ for consistent results.
            reranker_obj = reranker
        elif ranker_type is not None:
            # Old way: use ranker_type and ranker_params (deprecated)
            warnings.warn(
                "The 'ranker_type' and 'ranker_params' parameters are deprecated. "
                "Please use the 'reranker' parameter with a Function object instead. "
                "See https://milvus.io/docs/weighted-ranker.md and "
                "https://milvus.io/docs/rrf-ranker.md for more information.",
                DeprecationWarning,
                stacklevel=2,
            )
            reranker_obj = self._create_ranker(
                ranker_type=ranker_type,
                ranker_params=ranker_params or {},
            )
        if not param:
            param_list = self._as_list(self.search_params)
        else:
            assert len(self._as_list(param)) == len(
                self._as_list(self.search_params)
            ), (
                f"The number of search params ({len(self._as_list(param))})"
                f" does not match the number of vector fields "
                f"({len(self._as_list(self._vector_field))})."
                f" All vector fields are: {(self._as_list(self._vector_field))},"
                " please provide a list of search params for each vector field."
            )
            param_list = self._as_list(param)
        for field, param_dict in zip(self._vector_field, param_list):
            search_data: List[float] | Dict[int, float] | str
            if field in self._vector_fields_from_embedding:
                embedding_func: EmbeddingType = self._as_list(self.embedding_func)[  # type: ignore
                    self._vector_fields_from_embedding.index(field)
                ]
                search_data = await embedding_func.aembed_query(query)
            else:
                search_data = query
            request = AnnSearchRequest(
                data=[search_data],
                anns_field=field,
                param=param_dict,
                limit=fetch_k,
                expr=expr,
            )
            search_requests.append(request)
        output_fields = self._get_output_fields()
        col_search_res = await self.aclient.hybrid_search(
            self.collection_name,
            reqs=search_requests,
            ranker=reranker_obj,
            limit=k,
            output_fields=output_fields,
            timeout=self.timeout or timeout,
            **kwargs,
        )
        return col_search_res

    async def asimilarity_search(
        self,
        query: str,
        k: int = 4,
        param: Optional[dict | list[dict]] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform an async similarity search against the query string.

        Args:
            query (str): The text to search.
            k (int, optional): How many results to return. Defaults to 4.
            param (dict | list[dict], optional): The search params for the index type.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (int, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Omit to keep hybrid search.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Document]: Document results for search.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []
        timeout = self.timeout or timeout
        res = await self.asimilarity_search_with_score(
            query=query, k=k, param=param, expr=expr, timeout=timeout, **kwargs
        )
        return [doc for doc, _ in res]

    async def asimilarity_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform an async similarity search against the query vector.

        Args:
            embedding (List[float]): The embedding vector to search.
            k (int, optional): How many results to return. Defaults to 4.
            param (dict, optional): The search params for the index type.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (int, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Required for multi-vector collections.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Document]: Document results for search.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []
        timeout = self.timeout or timeout
        res = await self.asimilarity_search_with_score_by_vector(
            embedding=embedding, k=k, param=param, expr=expr, timeout=timeout, **kwargs
        )
        return [doc for doc, _ in res]

    async def asimilarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        param: Optional[dict | list[dict]] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Perform an async search on a query string and return results with score.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search.md

        Args:
            query (str): The text being searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict | list[dict], optional): The search params for the specified
                index. Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Omit to keep hybrid search.
            kwargs: MilvusClient.search() or hybrid_search() keyword arguments.

        Returns:
            List[Tuple[Document, float]]: List of result doc and score.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []

        field = kwargs.get("vector_field")
        if field is not None:
            if isinstance(param, list):
                raise ValueError(
                    "Pass a single search parameter dict for vector_field."
                )
            encoder = self._field_embedding(field)
            data = query if encoder is None else await encoder.aembed_query(query)
            col_search_res = await self._acollection_search(
                embedding_or_text=data,
                k=k,
                param=param,
                expr=expr,
                timeout=timeout,
                **kwargs,
            )
        elif self._is_multi_vector:
            col_search_res = await self._acollection_hybrid_search(
                query=query, k=k, param=param, expr=expr, timeout=timeout, **kwargs
            )

        else:
            assert len(self._as_list(param)) <= 1, (
                "When there is only one vector field, you can not provide multiple "
                "search param dicts."
            )
            param = cast(Optional[dict], self._from_list(param))
            if (
                len(self._as_list(self.embedding_func)) == 1  # type: ignore[arg-type]
                and len(self._as_list(self.builtin_func)) == 0
            ):
                embedding = await self._as_list(self.embedding_func)[0].aembed_query(  # type: ignore
                    query
                )
                col_search_res = await self._acollection_search(
                    embedding_or_text=embedding,
                    k=k,
                    param=param,
                    expr=expr,
                    timeout=timeout,
                    **kwargs,
                )
            elif (
                len(self._as_list(self.embedding_func)) == 0  # type: ignore[arg-type]
                and len(self._as_list(self.builtin_func)) == 1
            ):
                col_search_res = await self._acollection_search(
                    embedding_or_text=query,
                    k=k,
                    param=param,
                    expr=expr,
                    timeout=timeout,
                    **kwargs,
                )
            else:
                raise RuntimeError(
                    "Check either it's multi vectors or single vector with "
                    "only one embedding/builtin function."
                )

        return self._parse_documents_from_search_results(col_search_res)

    async def asimilarity_search_with_score_by_vector(
        self,
        embedding: List[float] | Dict[int, float],
        k: int = 4,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Perform an async search on an embedding and return results with score.

        For more information about the search parameters, take a look at the pymilvus
        documentation found here:
        https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search.md

        Args:
            embedding (List[float] | Dict[int, float]): The embedding vector being
                searched.
            k (int, optional): The amount of results to return. Defaults to 4.
            param (dict): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            vector_field (str, optional): Search only this field.
                Required for multi-vector collections.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Tuple[Document, float]]: Result doc and score.
        """
        col_search_res = await self._acollection_search(
            embedding_or_text=embedding,
            k=k,
            param=param,
            expr=expr,
            timeout=timeout,
            **kwargs,
        )
        return self._parse_documents_from_search_results(col_search_res)

    async def amax_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform an async search and return results that are reordered by MMR.

        Args:
            query (str): The text being searched.
            k (int, optional): How many results to give. Defaults to 4.
            fetch_k (int, optional): Total results to select k from.
                Defaults to 20.
            lambda_mult: Number between 0 and 1 that determines the degree
                        of diversity among the results with 0 corresponding
                        to maximum diversity and 1 to minimum diversity.
                        Defaults to 0.5
            param (dict, optional): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.search() keyword arguments.


        Returns:
            List[Document]: Document results for search.
        """
        if self.col is None:
            logger.debug("No existing collection to search.")
            return []

        assert (
            len(self._as_list(self.embedding_func)) == 1  # type: ignore[arg-type]
        ), "You must set only one embedding function for MMR search."
        if len(self._vector_fields_from_function) > 0:
            logger.warning(
                "MMR search will only use the embedding function, "
                "without the built-in functions."
            )

        embedding = await self._as_list(self.embedding_func)[0].aembed_query(query)  # type: ignore
        timeout = self.timeout or timeout
        return await self.amax_marginal_relevance_search_by_vector(
            embedding=embedding,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            param=param,
            expr=expr,
            timeout=timeout,
            **kwargs,
        )

    async def amax_marginal_relevance_search_by_vector(
        self,
        embedding: list[float] | dict[int, float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        param: Optional[dict] = None,
        expr: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform an async search and return results that are reordered by MMR.

        Args:
            embedding (list[float] | dict[int, float]): The embedding vector being
                searched.
            k (int, optional): How many results to give. Defaults to 4.
            fetch_k (int, optional): Total results to select k from.
                Defaults to 20.
            lambda_mult: Number between 0 and 1 that determines the degree
                        of diversity among the results with 0 corresponding
                        to maximum diversity and 1 to minimum diversity.
                        Defaults to 0.5
            param (dict, optional): The search params for the specified index.
                Defaults to None.
            expr (str, optional): Filtering expression. Defaults to None.
            timeout (float, optional): How long to wait before timeout error.
                Defaults to None.
            kwargs: MilvusClient.search() keyword arguments.

        Returns:
            List[Document]: Document results for search.
        """
        col_search_res = await self._acollection_search(
            embedding_or_text=embedding,
            k=fetch_k,
            param=param,
            expr=expr,
            timeout=timeout,
            **kwargs,
        )
        if col_search_res is None:
            return []
        ids = []
        documents = []
        scores = []
        for result in col_search_res[0]:
            doc = self._parse_document(result["entity"])
            documents.append(doc)
            scores.append(result["distance"])
            ids.append(result.get(self._primary_field, "id"))

        vectors = await self.aclient.query(
            self.collection_name,
            filter=f"{self._primary_field} in {ids}",
            output_fields=[self._primary_field, self._vector_field],
            timeout=timeout,
        )
        # Reorganize the results from query to match search order.
        vectors = {x[self._primary_field]: x[self._vector_field] for x in vectors}

        ordered_result_embeddings = [vectors[x] for x in ids]

        # Get the new order of results.
        new_ordering = maximal_marginal_relevance(
            np.array(embedding), ordered_result_embeddings, k=k, lambda_mult=lambda_mult
        )

        # Reorder the values and return.
        ret = []
        for x in new_ordering:
            # Function can return -1 index
            if x == -1:
                break
            else:
                ret.append(documents[x])
        return ret

    async def adelete(
        self, ids: Optional[List[str]] = None, expr: Optional[str] = None, **kwargs: Any
    ) -> Optional[bool]:
        """Async delete by vector ID or boolean expression.
        Refer to [Milvus documentation](https://milvus.io/docs/delete_data.md)
        for notes and examples of expressions.

        Args:
            ids: List of ids to delete.
            expr: Boolean expression that specifies the entities to delete.
            kwargs: Other parameters in Milvus delete api.

        Returns:
            Optional[bool]: True if deletion is successful,
            False otherwise.
        """
        if isinstance(ids, list) and len(ids) > 0:
            if expr is not None:
                logger.warning(
                    "Both ids and expr are provided. Ignore expr and delete by ids."
                )
            expr = f"{self._primary_field} in {ids}"
        else:
            assert isinstance(
                expr, str
            ), "Either ids list or expr string must be provided."
        try:
            await self.aclient.delete(self.collection_name, filter=expr, **kwargs)
            return True
        except MilvusException as e:
            logger.error(
                "Failed to delete entities: %s error: %s", self.collection_name, e
            )
            return False

    @classmethod
    async def afrom_texts(
        cls,
        texts: List[str],
        embedding: Optional[Union[EmbeddingType, List[EmbeddingType]]],
        metadatas: Optional[List[dict]] = None,
        collection_name: str = "LangChainCollection",
        connection_args: Optional[Dict[str, Any]] = None,
        consistency_level: str = "Session",
        index_params: Optional[Union[dict, List[dict]]] = None,
        search_params: Optional[Union[dict, List[dict]]] = None,
        drop_old: bool = False,
        *,
        ids: Optional[List[str]] = None,
        auto_id: bool = False,
        builtin_function: Optional[
            Union[BaseMilvusBuiltInFunction, List[BaseMilvusBuiltInFunction]]
        ] = None,
        **kwargs: Any,
    ) -> Milvus:
        """Create a Milvus collection, indexes it with HNSW, and insert data
        asynchronously.

        Args:
            texts: Text data.
            embedding: Embedding function.
            metadatas: Metadata for each text if it exists.
            collection_name: Collection name to use.
            connection_args: Connection args to use. Defaults to
                `DEFAULT_MILVUS_CONNECTION`.
            consistency_level: Which consistency level to use.
            index_params: Which `index_params` to use.
            search_params: Which search params to use.
            drop_old: Whether to drop the collection with that name if it exists.
            ids: List of text ids.
            auto_id: Whether to enable auto id for primary key.

                If `False`, you need to provide text ids (string less than `65535`
                bytes).

                If `True`, Milvus will generate unique integers as primary keys.
            builtin_function: Built-in function to use.
            **kwargs: Other parameters in Milvus Collection.
        Returns:
            Milvus: Milvus Vector Store
        """
        if isinstance(ids, list) and len(ids) > 0:
            if auto_id:
                logger.warning(
                    "Both ids and auto_id are provided. Ignore auto_id and use ids."
                )
            auto_id = False
        else:
            auto_id = True

        vector_db = cls(
            embedding_function=embedding,
            collection_name=collection_name,
            connection_args=connection_args,
            consistency_level=consistency_level,
            index_params=index_params,
            search_params=search_params,
            drop_old=drop_old,
            auto_id=auto_id,
            builtin_function=builtin_function,
            **kwargs,
        )
        await vector_db.aadd_texts(texts=texts, metadatas=metadatas, ids=ids)
        return vector_db

    async def aadd_documents(
        self, documents: List[Document], **kwargs: Any
    ) -> List[str]:
        """Run more documents through the embeddings and add to the vectorstore
        asynchronously.

        Args:
            documents: Documents to add to the vectorstore.

        Returns:
            List of IDs of the added texts.
        """
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        return await self.aadd_texts(texts, metadatas, **kwargs)

    async def aget_pks(self, expr: str, **kwargs: Any) -> List[int] | None:
        """Async get primary keys with expression

        Args:
            expr: Expression - E.g: "id in [1, 2]", or "title LIKE 'Abc%'"

        Returns:
            List[int]: List of IDs (Primary Keys)
        """

        if self.col is None:
            logger.debug("No existing collection to get pk.")
            return None

        try:
            query_result = await self.aclient.query(
                self.collection_name,
                filter=expr,
                output_fields=[self._primary_field],
            )
        except MilvusException as exc:
            logger.error("Failed to get ids: %s error: %s", self.collection_name, exc)
            raise exc
        pks = [item.get(self._primary_field) for item in query_result]
        return pks

    async def aupsert(
        self,
        ids: Optional[List[str]] = None,
        documents: List[Document] | None = None,
        batch_size: int = 1000,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Update/Insert documents to the vectorstore asynchronously.

        Args:
            ids: IDs to update - Let's call aget_pks to get ids with expression
            documents (List[Document]): Documents to add to the vectorstore.
            batch_size (int, optional): Batch size to use for upsert.
                Defaults to 1000.
            timeout (Optional[float]): Timeout for each batch upsert. Defaults
                to None.
            **kwargs: Other parameters in Milvus upsert api.
        """

        if documents is None or len(documents) == 0:
            logger.debug("No documents to upsert.")
            return

        if not ids:
            await self.aadd_documents(documents=documents, **kwargs)
            return

        assert len(set(ids)) == len(
            documents
        ), "Different lengths of documents and unique ids are provided."

        embeddings_functions: List[EmbeddingType] = self._as_list(self.embedding_func)
        embeddings: List = []
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        for embedding_func in embeddings_functions:
            try:
                embeddings.append(await embedding_func.aembed_documents(texts))
            except NotImplementedError:
                embeddings.append([await embedding_func.aembed_query(x) for x in texts])

        upsert_list = self._prepare_insert_list(
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
            force_ids=True,
        )

        # Total upsert count
        total_count = len(upsert_list)

        for i in range(0, total_count, batch_size):
            # Grab end index
            end = min(i + batch_size, total_count)
            batch_upsert_list = upsert_list[i:end]
            # Upsert into the collection.
            try:
                timeout = self.timeout or timeout
                await self.aclient.upsert(
                    self.collection_name,
                    batch_upsert_list,
                    timeout=timeout,
                    **kwargs,
                )
            except MilvusException as e:
                self._handle_batch_operation_exception(
                    e, batch_upsert_list, i, total_count, "upsert"
                )
        return

    async def asearch_by_metadata(
        self, expr: str, fields: Optional[List[str]] = None, limit: int = 10
    ) -> List[Document]:
        """
        Async searches the Milvus vector store based on metadata conditions.

        This function performs a metadata-based query using an expression
        that filters stored documents without vector similarity.

        Args:
            expr (str): A filtering expression (e.g., `"city == 'Seoul'"`).
            fields (Optional[List[str]]): List of fields to retrieve.
                If `None`, retrieves all available fields.
            limit (int): Maximum number of results to return.

        Returns:
            List[Document]: List of documents matching the metadata filter.
        """
        from pymilvus import MilvusException

        if self.col is None:
            logger.debug("No existing collection to search.")
            return []

        # Default to retrieving all fields if none are provided
        if fields is None:
            fields = self.fields

        # Ensure the text field is included in the output fields
        if self._text_field not in fields:
            fields.append(self._text_field)

        try:
            results = await self.aclient.query(
                self.collection_name,
                filter=expr,
                output_fields=fields,
                limit=limit,
            )
            return [
                Document(page_content=result[self._text_field], metadata=result)
                for result in results
            ]
        except MilvusException as e:
            logger.error(f"Metadata search failed: {e}")
            return []
