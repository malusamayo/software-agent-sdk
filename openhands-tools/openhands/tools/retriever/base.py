"""Abstract base for retriever toolsets.

A retriever toolset exposes two tools to the agent:

1. **build_index** — reads a corpus file and builds an in-memory index.
2. **retrieve**    — queries the built index and returns ranked results.

The two tools share a mutable state object so that documents indexed by the
first tool are immediately available to the second.

Corpus file format
------------------
The ``build_index`` tool reads a **JSONL** file (one JSON object per line).
Each line must have at least these two fields:

    {"id": "<unique string>", "text": "<full document text>"}

Extra fields (e.g. ``"url"``, ``"title"``, ``"source"``) are allowed and will
be returned alongside each result, but they are NOT indexed.

Example corpus file (``corpus.jsonl``)::

    {"id": "doc-1", "text": "The quick brown fox jumps over the lazy dog."}
    {"id": "doc-2", "text": "A fox is a wild animal related to dogs.", "url": "https://..."}

Subclassing
-----------
To add a new retrieval backend, subclass :class:`BaseRetrieverToolSet` and
implement ``create()``.  The method must return exactly two tools in order:
``[build_index_tool, retrieve_tool]`` where the first accepts
:class:`BuildIndexAction` and the second accepts :class:`RetrieverAction`.
"""

from abc import abstractmethod
from collections.abc import Sequence
from typing import Any, Self

from pydantic import BaseModel, Field

from openhands.sdk.tool import Action, Observation, ToolDefinition


class BuildIndexAction(Action):
    """Load a corpus file and build the retrieval index.

    The corpus must be a JSONL file — one JSON object per line — where each
    object has:
      - ``"id"``   (str, required): unique document identifier
      - ``"text"`` (str, required): the text content to tokenise and index
      - any extra fields are stored verbatim in results but NOT indexed

    Call this tool ONCE before issuing any ``retrieve`` queries.
    """

    corpus_path: str = Field(
        description=(
            "Absolute or workspace-relative path to the JSONL corpus file. "
            "Each line: {\"id\": \"<str>\", \"text\": \"<str>\", ...}"
        )
    )


class BuildIndexObservation(Observation):
    """Confirms that the index was built successfully."""

    n_docs: int = Field(description="Number of documents indexed.")


class RetrieverResult(BaseModel):
    """A single retrieved document with its relevance score."""

    id: str = Field(description="Document identifier (from the 'id' field in the corpus).")
    text: str = Field(description="Full document text.")
    score: float = Field(description="Relevance score — higher means more relevant.")
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Any extra fields present in the original corpus document.",
    )


class RetrieverAction(Action):
    """Query the index and retrieve the most relevant documents.

    Must be called AFTER ``build_index`` has successfully indexed the corpus.
    """

    query: str = Field(
        description=(
            "Natural-language query string. "
            "Use specific, unusual terms for better recall."
        )
    )
    top_k: int = Field(
        default=5,
        ge=1,
        description="Maximum number of ranked results to return. Defaults to 5.",
    )


class RetrieverObservation(Observation):
    """Ranked results returned by the retriever."""

    query: str = Field(description="The query that was executed.")
    results: list[RetrieverResult] = Field(
        description="Documents ranked by relevance (descending score)."
    )


class BaseRetrieverToolSet(ToolDefinition[RetrieverAction, RetrieverObservation]):
    """Abstract base for retriever toolsets.

    ``create()`` must return exactly two :class:`~openhands.sdk.tool.ToolDefinition`
    instances: a build-index tool followed by a retrieve tool, both sharing
    an internal mutable state object.
    """

    @classmethod
    @abstractmethod
    def create(
        cls,
        conv_state: Any = None,
        **params: Any,
    ) -> Sequence[Self]:
        raise NotImplementedError
