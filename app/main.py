from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from app.services.extractor import AIExtractorService
from app.schemas import ExtractionRequest, ExtractionResponse, IngestRequest, RAGRequest, RAGResponse, SearchRequest, SearchResultItem
from app.services.rag import RAGService
from app.services.vector_store import VectorStoreService

extractor_service = AIExtractorService()
vector_service = VectorStoreService()
rag_service = RAGService(vector_store=vector_service)

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await vector_service.qdrant.close()

app = FastAPI(
        title="AI Structured data extractor",
        description="Api de extração de dados",
        lifespan=lifespan,
        version="0.1.0"
        )

@app.post("/extract", response_model=ExtractionResponse)
async def extract_data(payload: ExtractionRequest):
    try:
        return await extractor_service.extract_lead_info(payload.raw_text)
    except Exception as exc:
        raise HTTPException(
                status_code=502,
                detail=f"{exc}",
                ) from exc

@app.post("/ingest")
async def ingest_docs(payload: IngestRequest) -> dict[str, str | int]:
    try:
        count = await vector_service.ingest_documents(payload.documents)
        return {"status": "indexed", "documents_processed": count}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro na indexação: {str(exc)}") from exc

@app.post("/search", response_model=list[SearchResultItem])
async def search_docs(payload: SearchRequest) -> list[SearchResultItem]:
    try:
        return await vector_service.semantic_search(
                query=payload.query,
                limit=payload.limit,
                min_score=payload.min_score)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro na busca: {str(exc)}") from exc


@app.post("/ask", response_model=RAGResponse)
async def ask_knowledge_base(payload: RAGRequest):
    try:
        return await rag_service.answer_question(
                question=payload.question,
                top_k=payload.top_k,
                min_score=payload.min_score)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro no pipeline RAG: {str(exc)}") from exc
