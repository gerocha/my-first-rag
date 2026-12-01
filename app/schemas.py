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

class CitedSources(BaseModel):
    doc_id: str
    title: str
    score: float
    source_url: str | None = None

class RAGResponse(BaseModel):
    question: str
    is_answered: bool
    answer: str
    sources: list[CitedSources]
    usage: UsageMetrics


class RAGModelOutput(BaseModel):
    is_answered: bool = Field(
        description="Verdadeiro APENAS se o contexto fornecido contiver informações suficientes para responder à pergunta."
    )
    answer: str = Field(
        description=(
            "Resposta clara e objetiva baseada EXCLUSIVAMENTE no contexto. "
            "Se is_answered for falso, informe que não há informações suficientes nos documentos indexados."
        )
    )
    cited_doc_ids: list[str] = Field(
        default_factory=list,
        description="Lista exata dos 'doc_id' utilizados para formular a resposta. Vazia se is_answered for falso.",
    )

class RAGRequest(BaseModel):
    question: str = Field(min_length=5, description="Pergunta do usuário sobre a base de conhecimento.")
    top_k: int = Field(default=4, ge=1, le=10, description="Quantidade máxima de trechos recuperados.")
    min_score: float = Field(default=0.45, ge=0.0, le=1.0, description="Nota de corte de similaridade.")
