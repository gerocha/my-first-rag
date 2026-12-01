import time

from openai import AsyncOpenAI

from app.config import setting
from app.schemas import CitedSources, RAGModelOutput, RAGResponse, UsageMetrics, SearchResultItem
from app.services.vector_store import VectorStoreService


class RAGService:
    def __init__(self, vector_store: VectorStoreService) -> None:
        self.vector_store: VectorStoreService = vector_store
        self.client: AsyncOpenAI = AsyncOpenAI(api_key=setting.openai_api_key)
        self.model: str = setting.model

    async def answer_question(self,
                              question: str,
                              top_k: int = 4,
                              min_score: float = 0.45
                              ) -> RAGResponse:
        start_time = time.perf_counter()

        # 1 - retrieval
        retrieved_docs: list[SearchResultItem] = await self.vector_store.semantic_search(
                query=question,
                limit=top_k,
                min_score=min_score)

        # caso não encontre doc, não chama a llm
        if not retrieved_docs:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return RAGResponse(
                    question=question,
                    is_answered=False,
                    answer="Não encontrei informações relevantes nos documentos indexados para responder a essa pergunta.",
                    sources=[],
                    usage=UsageMetrics(
                        model="none (short-circuit)",
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        latency=latency_ms,
                        ),
                    )

        # 2 - augumentation

        context_blocks: list[str] = []
        docs_by_id: dict[str, SearchResultItem] = {}

        for doc in retrieved_docs:
            docs_by_id[doc.doc_id] = doc
            context_blocks.append(
                    f"--- DOCUMENTO ---\n"
                    f"doc_id: {doc.doc_id}\n"
                    f"titulo: {doc.title}\n"
                    f"conteudo: {doc.content}\n"
                    )

        formated_context = "\n".join(context_blocks)

        system_instruction = (
                "Você é um assistente técnico rigoroso. Responda à pergunta do usuário utilizando"
                "EXCLUSIVAMENTE as informações contidas nos documentos fornecidos abaixo.\n"
                "Regras obrigatórias:\n"
                "1. Nunca utilize conhecimento externo ou faça suposições além do texto fornecido.\n"
                "2. Se os documentos não responderem diretamente à pergunta, defina 'is_answered' como false.\n"
                "3. Liste em 'cited_doc_ids' apenas os IDs dos documentos que você efetivamente usou."
                )

        prompt = (
                f"CONTEXTO RECUPERADO:\n{formated_context}\n\n"
                f"PERGUNTA DO USUÁRIO:\n{question}"
                )

        # 3. generation
        response = await self.client.responses.parse(
                model=self.model,
                instructions=system_instruction,
                input=prompt,
                temperature=0.0,
                text_format=RAGModelOutput
                )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        parsed = response.output_parsed

        verified_sources: list[CitedSources] = []

        if parsed and parsed.is_answered:
            for doc_id in parsed.cited_doc_ids:
                if doc_id in docs_by_id:
                    src = docs_by_id[doc_id]
                    verified_sources.append(
                            CitedSources(
                                doc_id=src.doc_id,
                                title=src.title,
                                score=src.score,
                                source_url=src.source_url
                                )
                            )
        meta = response.usage

        usage = UsageMetrics(
                model=self.model,
                prompt_tokens=meta.input_tokens if meta else 0,
                completion_tokens=meta.output_tokens if meta else 0,
                total_tokens=meta.total_tokens if meta else 0,
                latency=latency_ms,
                )
        return RAGResponse(
                question=question,
                is_answered=parsed.is_answered if parsed else False,
                answer=parsed.answer if parsed else "Sem resposta",
                sources=verified_sources,
                usage=usage
                )
