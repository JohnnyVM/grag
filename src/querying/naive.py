from __future__ import annotations

from src.querying import NodePostprocessor, QueryRequest, QueryResult, RetrievedNode, Retriever
from src.store import Store


class NaiveRetriever(Retriever):
    def __init__(
        self,
        store: Store,
        postprocessors: list[NodePostprocessor] | None = None,
    ) -> None:
        self.store = store
        self.postprocessors = postprocessors or []

    def retrieve(self, request: QueryRequest | str) -> QueryResult:
        if isinstance(request, str):
            request = QueryRequest(query=request)

        matches = self.store.search(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters,
        )
        nodes = [
            RetrievedNode(
                id=match.id,
                text=match.text,
                metadata=match.metadata,
                rank=match.rank,
                distance=match.distance,
            )
            for match in matches
        ]

        for postprocessor in self.postprocessors:
            nodes = postprocessor.process(request, nodes)

        return QueryResult(query=request.query, nodes=nodes)
