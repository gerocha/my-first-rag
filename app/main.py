from fastapi import FastAPI, HTTPException

from app.services.extractor import AIExtractorService
from app.schemas import ExtractionRequest, ExtractionResponse

app = FastAPI(
        title="AI Structured data extractor",
        description="Api de extração de dados",
        version="0.1.0"
        )

extractor_service = AIExtractorService()

@app.post("/extract", response_model=ExtractionResponse)
async def extract_data(payload: ExtractionRequest):
    try:
        return await extractor_service.extract_lead_info(payload.raw_text)
    except Exception as exc:
        raise HTTPException(
                status_code=502,
                detail=f"{exc}",
                ) from exc

