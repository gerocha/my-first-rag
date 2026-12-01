import time

from openai import AsyncOpenAI

from app.config import setting
from app.schemas import ExtractedLeadData, ExtractionResponse, UsageMetrics


class AIExtractorService:
    def __init__(self) -> None:
        self.client: AsyncOpenAI = AsyncOpenAI(api_key=setting.openai_api_key)
        self.model: str = setting.model

    async def extract_lead_info(self, raw_text: str) -> ExtractionResponse | None:
        instruction = (
                "Voce é um especialista em extração de dados para CRM."
                "Analise o texto fornecido e extraia informações factuais presentes nele."
                "Nunca invente dados ausentes; utilize null quando não encontrar a informação"
                )

        start_time = time.perf_counter()

        response = await self.client.responses.parse(
                model=self.model,
                reasoning={"effort": "low"},
                instructions=instruction,
                input=raw_text,
                text_format=ExtractedLeadData
                )
        
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        meta = response.usage
        data = response.output_parsed
        
        usage = UsageMetrics(
                model=self.model,
                prompt_tokens=meta.input_tokens if meta else 0,
                completion_tokens=meta.output_tokens if meta else 0,
                total_tokens=meta.total_tokens if meta else 0,
                latency=latency_ms,
                )

        return ExtractionResponse(data=data, usage=usage)
