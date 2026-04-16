"""Retriever toolset for in-memory BM25 document search.

The toolset exposes two agent tools that share mutable state:

1. **build_index** — reads a JSONL corpus file at runtime and builds the index.
2. **retrieve**    — queries the index with natural-language queries.

Public surface
--------------
- :class:`BaseRetrieverToolSet` — abstract base; extend to add new backends
- :class:`BM25ToolSet`          — concrete BM25 implementation (no extra deps)
- :class:`BM25Index`            — raw index, usable standalone
- :class:`BM25State`            — shared mutable state between the two tools
- :class:`BuildIndexAction`     — action schema for the build_index tool
- :class:`BuildIndexObservation`— observation schema for build_index
- :class:`RetrieverAction`      — action schema for the retrieve tool
- :class:`RetrieverObservation` — observation schema for retrieve
- :class:`RetrieverResult`      — a single retrieval result
"""

from openhands.tools.retriever.base import (
    BaseRetrieverToolSet,
    BuildIndexAction,
    BuildIndexObservation,
    RetrieverAction,
    RetrieverObservation,
    RetrieverResult,
)
from openhands.tools.retriever.bm25 import (
    BM25Index,
    BM25State,
    BM25ToolSet,
)


__all__ = [
    "BaseRetrieverToolSet",
    "BuildIndexAction",
    "BuildIndexObservation",
    "RetrieverAction",
    "RetrieverObservation",
    "RetrieverResult",
    "BM25ToolSet",
    "BM25Index",
    "BM25State",
]
