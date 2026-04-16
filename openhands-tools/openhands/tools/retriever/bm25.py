"""BM25 retriever toolset — two-tool implementation.

This module provides an in-memory BM25 (Best Match 25) retrieval toolset with
no external dependencies.

Architecture
------------
``BM25ToolSet.create()`` returns two tools that share a single ``BM25State``
object:

- **build_index** (``BM25BuildIndexTool``) — reads a JSONL corpus file and
  builds the BM25 index into the shared state.
- **retrieve** (``BM25RetrieveTool``) — queries the shared index.

The agent must call ``build_index`` once before issuing any ``retrieve``
queries.  Both tools are registered automatically when this module is imported.

BM25 parameters
---------------
- k1 = 1.5 (term-frequency saturation)
- b  = 0.75 (document-length normalisation)
- IDF: log((N − df + 0.5) / (df + 0.5) + 1)

Usage
-----
::

    from openhands.sdk import Agent, Tool
    from openhands.tools.retriever.bm25 import BM25ToolSet

    agent = Agent(
        llm=...,
        tools=[Tool(name=BM25ToolSet.name)],
    )
    # The agent will call build_index(corpus_path="...") then retrieve(query="...")
"""

import json
import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Self

from openhands.sdk.llm import TextContent
from openhands.sdk.tool import ToolAnnotations, ToolDefinition, ToolExecutor, register_tool
from openhands.tools.retriever.base import (
    BaseRetrieverToolSet,
    BuildIndexAction,
    BuildIndexObservation,
    RetrieverAction,
    RetrieverObservation,
    RetrieverResult,
)


if TYPE_CHECKING:
    from openhands.sdk.conversation import LocalConversation
    from openhands.sdk.conversation.state import ConversationState


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------

class BM25Index:
    """In-memory BM25 index built from a list of documents.

    Corpus format
    -------------
    Each document must be a dict with ``"id"`` (str) and ``"text"`` (str).
    Extra fields are stored but not indexed::

        corpus = [
            {"id": "a", "text": "The quick brown fox"},
            {"id": "b", "text": "A fox is a wild animal", "url": "https://..."},
        ]
        index = BM25Index(corpus)
        results = index.query("fox animal", top_k=1)
    """

    K1: float = 1.5
    B: float = 0.75

    def __init__(self, corpus: list[dict[str, Any]]) -> None:
        self._docs = corpus
        self._tf: list[Counter[str]] = []
        self._df: dict[str, int] = {}
        self._doc_lens: list[int] = []

        for doc in corpus:
            tokens = _tokenize(doc["text"])
            tf: Counter[str] = Counter(tokens)
            self._tf.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                self._df[term] = self._df.get(term, 0) + 1

        n = len(corpus)
        self._avgdl: float = sum(self._doc_lens) / n if n else 1.0
        self._idf: dict[str, float] = {
            term: math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self._df.items()
        }

    def query(self, query_text: str, top_k: int) -> list[RetrieverResult]:
        """Return the top-k documents most relevant to *query_text*."""
        query_tokens = _tokenize(query_text)
        scored: list[tuple[int, float]] = []

        for i, (tf, dl) in enumerate(zip(self._tf, self._doc_lens)):
            score = 0.0
            for term in query_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self._idf.get(term, 0.0)
                score += idf * (f * (self.K1 + 1)) / (
                    f + self.K1 * (1.0 - self.B + self.B * dl / self._avgdl)
                )
            scored.append((i, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            RetrieverResult(
                id=self._docs[idx]["id"],
                text=self._docs[idx]["text"],
                score=score,
                extra={k: v for k, v in self._docs[idx].items() if k not in ("id", "text")},
            )
            for idx, score in scored[:top_k]
        ]


# ---------------------------------------------------------------------------
# Shared mutable state
# ---------------------------------------------------------------------------

class BM25State:
    """Mutable container shared between the build-index and retrieve tools."""

    def __init__(self) -> None:
        self.index: BM25Index | None = None


# ---------------------------------------------------------------------------
# Executors
# ---------------------------------------------------------------------------

class BM25BuildIndexExecutor(ToolExecutor[BuildIndexAction, BuildIndexObservation]):
    """Reads a JSONL corpus file and builds the BM25 index into shared state."""

    def __init__(self, state: BM25State, working_dir: str) -> None:
        self._state = state
        self._working_dir = working_dir

    def __call__(
        self,
        action: BuildIndexAction,
        conversation: "LocalConversation | None" = None,  # noqa: ARG002
    ) -> BuildIndexObservation:
        path = (
            action.corpus_path
            if os.path.isabs(action.corpus_path)
            else os.path.join(self._working_dir, action.corpus_path)
        )

        corpus: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    corpus.append(json.loads(line))

        self._state.index = BM25Index(corpus)
        text = f"Indexed {len(corpus):,} document(s) from '{action.corpus_path}'."
        return BuildIndexObservation(
            content=[TextContent(text=text)],
            n_docs=len(corpus),
        )


class BM25RetrieveExecutor(ToolExecutor[RetrieverAction, RetrieverObservation]):
    """Queries the BM25 index held in shared state."""

    def __init__(self, state: BM25State) -> None:
        self._state = state

    def __call__(
        self,
        action: RetrieverAction,
        conversation: "LocalConversation | None" = None,  # noqa: ARG002
    ) -> RetrieverObservation:
        if self._state.index is None:
            text = "Index not built. Call build_index with a corpus file first."
            return RetrieverObservation(
                content=[TextContent(text=text)],
                query=action.query,
                results=[],
                is_error=True,
            )

        results = self._state.index.query(action.query, action.top_k)

        if not results:
            text = f"No results found for query: {action.query!r}"
        else:
            lines: list[str] = [f"Top {len(results)} result(s) for: {action.query!r}\n"]
            for rank, r in enumerate(results, 1):
                preview = r.text[:500] + ("…" if len(r.text) > 500 else "")
                lines.append(
                    f"--- Result {rank} | id={r.id!r} | score={r.score:.3f} ---\n{preview}\n"
                )
            text = "\n".join(lines)

        return RetrieverObservation(
            content=[TextContent(text=text)],
            query=action.query,
            results=results,
        )


# ---------------------------------------------------------------------------
# Individual tool definitions (internal — not registered separately)
# ---------------------------------------------------------------------------

_BUILD_INDEX_DESCRIPTION = """\
Load a JSONL corpus file and build the BM25 retrieval index.

## Corpus file format
One JSON object per line, each with:
  - "id"   (str, required) — unique document identifier
  - "text" (str, required) — the full text to tokenise and index
  - extra fields (e.g. "url", "title") are stored but NOT indexed

Example line:
  {"id": "doc-1", "text": "The Eiffel Tower is in Paris.", "url": "https://..."}

## When to call
Call this tool ONCE at the start of your task, before any retrieve queries.
Pass the path to the corpus file (absolute or relative to your working directory).
"""

_RETRIEVE_DESCRIPTION = """\
Query the BM25 index and return the most relevant documents.

## Prerequisites
build_index must have been called successfully before issuing queries.

## How to query
Provide a natural-language query string.  BM25 ranks every indexed document
by weighted term frequency and returns the top-k highest-scoring ones.

## Tips
- Use specific, unusual terms for better recall (e.g. "1886 shaman expedition"
  rather than "person born in 1886")
- Increase top_k if the answer is not in the first result set
- For multi-hop questions, chain queries: first find a candidate entity, then
  query for details using its name or identifier
"""


class BM25BuildIndexTool(ToolDefinition[BuildIndexAction, BuildIndexObservation]):
    @classmethod
    def create(cls, state: BM25State, working_dir: str) -> Sequence[Self]:
        return [
            cls(
                description=_BUILD_INDEX_DESCRIPTION,
                action_type=BuildIndexAction,
                observation_type=BuildIndexObservation,
                annotations=ToolAnnotations(
                    title="build_index",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=False,
                    openWorldHint=False,
                ),
                executor=BM25BuildIndexExecutor(state=state, working_dir=working_dir),
            )
        ]


class BM25RetrieveTool(ToolDefinition[RetrieverAction, RetrieverObservation]):
    @classmethod
    def create(cls, state: BM25State) -> Sequence[Self]:
        return [
            cls(
                description=_RETRIEVE_DESCRIPTION,
                action_type=RetrieverAction,
                observation_type=RetrieverObservation,
                annotations=ToolAnnotations(
                    title="retrieve",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
                executor=BM25RetrieveExecutor(state=state),
            )
        ]


# ---------------------------------------------------------------------------
# Public toolset — registered under the name "bm25_retriever"
# ---------------------------------------------------------------------------

class BM25ToolSet(BaseRetrieverToolSet):
    """BM25 retriever toolset.

    Registers as ``"bm25_retriever"`` and expands into two agent tools:

    - ``build_index`` — call once with the corpus JSONL file path
    - ``retrieve``    — call as many times as needed with natural-language queries

    Example::

        from openhands.sdk import Agent, Tool
        from openhands.tools.retriever.bm25 import BM25ToolSet

        agent = Agent(
            llm=...,
            tools=[Tool(name=BM25ToolSet.name)],
        )
    """

    name: ClassVar[str] = "bm25_retriever"

    @classmethod
    def create(
        cls,
        conv_state: "ConversationState | None" = None,
        **params: Any,
    ) -> list[ToolDefinition]:
        """Create the build_index and retrieve tools sharing a BM25State.

        Args:
            conv_state: Conversation state; used to resolve relative corpus
                        paths against the workspace working directory.
            **params: No additional parameters accepted.

        Returns:
            ``[BM25BuildIndexTool, BM25RetrieveTool]`` sharing a single state.
        """
        if params:
            raise ValueError(
                f"BM25ToolSet does not accept extra params: {sorted(params)}"
            )

        working_dir = (
            conv_state.workspace.working_dir
            if conv_state is not None
            else os.getcwd()
        )

        state = BM25State()
        return [
            *BM25BuildIndexTool.create(state=state, working_dir=working_dir),
            *BM25RetrieveTool.create(state=state),
        ]


register_tool(BM25ToolSet.name, BM25ToolSet)
