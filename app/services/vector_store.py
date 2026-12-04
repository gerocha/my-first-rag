from email.policy import strict
import uuid

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import setting
from app.schemas import DocumentChunk, SearchResultItem


class VectorStoreService:
    def __init__(self) -> None:
        self.client: AsyncOpenAI = AsyncOpenAI(api_key=setting.openai_api_key)
        self.qdrant: AsyncQdrantClient = AsyncQdrantClient(path=setting.qdrant_path)
        self.collection: str = setting.collection_name
        self.vector_size: int = 768

    async def _ensure_collection(self) -> None:
        """Cria colecao caso nao exista."""
        exists = await self.qdrant.collection_exists(self.collection)
        if not exists:
            _ = await self.qdrant.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE))

    async def _embed_text(self, text: str) -> list[float]:
        """Converte texto em vetor."""
        response = await self.client.embeddings.create(
                model=setting.embedding_model,
                input=text,
                dimensions=self.vector_size)

        return response.data[0].embedding

    async def ingest_documents(self, documents: list[DocumentChunk]):
        """ gera embedding e salva no db vetorial"""
        await self._ensure_collection()
        points: list[PointStruct] = []

        for doc in documents:
            text_to_embed = f"{doc.title}\n{doc.content}"
            vector = await self._embed_text(text_to_embed)

            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.doc_id))

            points.append(
                    PointStruct(
                        id=point_uuid,
                        vector=vector,
                        payload=doc.model_dump()
                        ))

        _ = await self.qdrant.upsert(
                collection_name=self.collection,
                points=points)
        return len(points)

    async def semantic_search(self,
                              query: str,
                              limit: int = 3,
                              min_score: float = 0.5
                              ) -> list[SearchResultItem] :
        """busca semantica da pergunta do usuario"""
        await self._ensure_collection()
        query_vector = await self._embed_text(query)

        hits = await self.qdrant.query_points(
                collection_name=self.collection,
                query=query_vector,
                limit=limit,
                score_threshold=min_score)

        results: list[SearchResultItem] = []

        for hit in hits.points:
            payload = hit.payload or {}
            results.append(
                    SearchResultItem(
                        doc_id=payload.get("doc_id", ""),
                        title=payload.get("title", ""),
                        content=payload.get("content", ""),
                        source_url=payload.get("source_url"),
                        score=round(hit.score, 4),
                        )
                    )
        return results

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """ gera vetores em lote """
        response = await self.client.embeddings.create(
                model=setting.embedding_model,
                input=texts,
                dimensions=self.vector_size)
        return [emb.embedding for emb in response.data]

    async def ingest_documents(self, documents: list[DocumentChunk],
                               batch_size: int = 50) -> int:
        """ gera embeding em lote e guarda no db vetorial """
        if not documents:
            return 0

        await self._ensure_collection()
        total_indexed = 0

        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i: i + batch_size]
            texts = [f"{doc.title}\n{doc.content}" for doc in batch_docs]
            vectors = await self._embed_batch(texts)

            points = [
                    PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.doc_id)),
                        vector=vector,
                        payload=doc.model_dump()
                        )
                    for doc, vector in zip(batch_docs, vectors, strict=True)]

            await self.qdrant.upsert(collection_name=self.collection, points=points)
            total_indexed += len(points)

        return total_indexed
