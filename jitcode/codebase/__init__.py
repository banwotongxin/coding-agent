"""B 模块子包 2：代码语法理解、Token 感知切块、多代次增量索引与三路混合检索。"""
from .chunker import CodeChunk, SemanticChunker
from .index_store import CodebaseIndexStore, IndexSpec, pack_vector_f32, unpack_vector_f32
from .parser import (
    FallbackLineParser,
    LanguageParser,
    PythonASTParser,
    SymbolEdge,
    SyntaxBlock,
    select_parser_for_path,
)
from .query_builder import QueryBuilder, StructuredQuery, extract_lexical_terms, split_identifier_subwords
from .ranker import HybridRanker, MergedCandidate, RetrievedSnippet
from .retriever import CodebaseRetriever, RepositoryRetriever
from .vector_index import VectorSearchIndex, dot_product, normalize_l2

__all__ = [
    "CodeChunk",
    "CodebaseIndexStore",
    "CodebaseRetriever",
    "FallbackLineParser",
    "HybridRanker",
    "IndexSpec",
    "LanguageParser",
    "MergedCandidate",
    "PythonASTParser",
    "QueryBuilder",
    "RepositoryRetriever",
    "RetrievedSnippet",
    "SemanticChunker",
    "StructuredQuery",
    "SymbolEdge",
    "SyntaxBlock",
    "VectorSearchIndex",
    "dot_product",
    "extract_lexical_terms",
    "normalize_l2",
    "pack_vector_f32",
    "select_parser_for_path",
    "split_identifier_subwords",
    "unpack_vector_f32",
]
