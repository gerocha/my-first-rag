from openai import OpenAI
from pydantic import BaseModel, Field
from enum import Enum

from app.config import setting

class UrgencyLevel(str, Enum):
    LOW = "baixa"
    MEDIUM = "media"
    HIGH = "alta"
    CRITICAL = "critica"

class ExtractedLeadData(BaseModel):
    customer_name: str | None = Field(
            default=None,
            description="Nome completo da pessoa ou empresa que entrou em contato, se mencionado."
            )

    contact_email: str | None = Field(
        default=None,
        description="E-mail de contato extraído do texto, se houver.",
    )
    intent: str = Field(
        description="Resumo objetivo da intenção principal do contato em até 10 palavras."
    )
    urgency: UrgencyLevel = Field(
        description="Nível de urgência inferido pelo tom e contexto da mensagem."
    )
    mentioned_products: list[str] = Field(
        default_factory=list,
        description="Lista de produtos, serviços ou planos citados no texto.",
    )
    requires_human_escalation: bool = Field(
        description="Verdadeiro se houver reclamação grave, ameaça de cancelamento ou pedido jurídico."
    )

class ExtractionRequest(BaseModel):
    raw_text: str = Field(
        min_length=10,
        description="Texto bruto (e-mail, mensagem de WhatsApp ou transcrição) para análise.",
    )

class AIExtractorService:
    def __init__(self) -> None:
            self.setting = setting
            self.client: OpenAI = OpenAI(api_key=setting.openai_api_key)
    
    def extract_lead_info(self, raw_text: str) -> ExtractedLeadData | None:
        instruction = (
                "Voce é um especialista em extração de dados para CRM."
                "Analise o texto fornecido e extraia informações factuais presentes nele."
                "Nunca invente dados ausentes; utilize null quando não encontrar a informação"
                )

        response = self.client.responses.parse(
            model="gpt-5.4-mini",
            reasoning={"effort": "low"},
            instructions=instruction,
            input=raw_text,
            text_format=ExtractedLeadData
            )

        return response.output_parsed
