from pydantic import BaseModel, Field
from enum import Enum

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

class UsageMetrics(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency: float

class ExtractionResponse(BaseModel):
    data: ExtractedLeadData
    usage: UsageMetrics

class DocumentChunk(BaseModel):
    doc_id: str = Field(description="Identificador único do trecho (ex: 'fastapi-auth-01').")
    title: str = Field(description="Título da seção ou arquivo de origem.")
    content: str = Field(min_length=10, description="Conteúdo textual a ser vetorizado.")
    source_url: str | None = Field(default=None, description="Link de referência opcional.")

class SearchResultItem(BaseModel):
    doc_id: str
    title: str
    content: str
    source_url: str | None
    score: float = Field(description="Similaridade de cosseno (0 a 1).")

class IngestRequest(BaseModel):
    documents: list[DocumentChunk]

class SearchRequest(BaseModel):
    query: str = Field(min_length=3, description="Pergunta ou termo em linguagem natural.")
    limit: int = Field(default=3, ge=1, le=10, description="Quantidade máxima de resultados.")
    min_score: float = Field(default=0.5, ge=0.0, le=1.0, description="Corte mínimo de similaridade.")
