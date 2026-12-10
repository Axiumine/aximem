# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

from typing import Protocol, runtime_checkable

import httpx

from app.config.settings import settings
from app.protocols.embedding_protocol import TokenCounting


class RerankAdapter(Protocol):
    """Contract for a Reranker Adapter"""
    async def rerank(self,
                     query: str,
                     documents: list[str],
    ) -> list[tuple[int, float]]:
        """The index and score of every document, best first.

        Only the order is a contract. A score is on the scale of the model that gave it (a logit
        for the local cross-encoders, whatever a remote service reports), so callers never compare
        it with a number of their own.
        """
        ...

@runtime_checkable
class PairReading(Protocol):
    """What a rerank adapter adds when it runs the model in this process and can say how a pair is
    cut.

    The local TensorRT reranker has it. A remote rerank service cuts the pair on its own side, so
    nothing can be said.
    """

    def query_read(self, query: str, documents: list[str]) -> list[str]:
        """The start of ``query`` that each (query, document) pair keeps when it is cut to the
        model's window: all of the query when it fits.

        It is text and not a token count, because the model's tokenizer is not the embedder's: the
        caller counts the text with the tokenizer the query is counted with.
        """
        ...


@runtime_checkable
class PairWindow(TokenCounting, Protocol):
    """What a rerank adapter adds when the server holds the tokenizer of its model: the size of a
    text in the model's own tokens and the special tokens a pair costs.

    The local TensorRT reranker has it. Its tokenizer is not always the embedder's (BERT WordPiece
    for one, XLM-RoBERTa SentencePiece for another), so the size of a memory is counted again with
    it. A remote rerank service has no tokenizer here, so nothing can be said.
    """

    # The tokens the model adds around a query and a memory read together: 3 for a BERT model, 4 for an XLM-RoBERTa one
    pair_special_tokens: int


class HttpRerankAdapter:
    """Cross-encoder reranker using http"""

    def __init__(
            self,
            model: str | None = None,
            url: str | None = None,
            api_key: str | None = None,
            timeout: float | None = None,
    ):
        self.model = model if model is not None else settings.RERANKING_MODEL
        self.url = url if url is not None else settings.RERANKING_URL
        self.api_key = api_key if api_key is not None else settings.RERANKING_API_KEY
        self.timeout = timeout if timeout is not None else settings.RERANKING_TIMEOUT

        if not self.url.strip():
            raise ValueError(
                "RERANKING_URL must be set when RERANKING_PROVIDER=HTTP "
                "(e.g. http://localhost:8080/v1/rerank).",
            )

    async def rerank(
            self,
            query: str,
            documents: list[str],
    ) -> list[tuple[int, float]]:

        if not documents:
            return []

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "query": query,
            "documents": documents,
            "model": self.model,
        }

        async with httpx.AsyncClient() as client:
            response = await client.post(
                url=self.url, headers=headers, json=payload, timeout=self.timeout,
            )
            response.raise_for_status()

        response_json = response.json()

        # The /v1/rerank schema does not promise sorted results (some servers answer in
        # document order), but callers keep the first k entries as the best ones.
        return sorted(
            ((r["index"], float(r["relevance_score"])) for r in response_json["results"]),
            key=lambda pair: pair[1],
            reverse=True,
        )
