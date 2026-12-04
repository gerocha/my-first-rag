# My First RAG

## Pré-requisitos

- Python **3.14**
- [uv](https://docs.astral.sh/uv/) para gerenciamento de pacotes

## Setup

```bash
uv sync
cp .env.example .env
```

Edite `.env` e preencha sua `OPENAI_API_KEY`.

## Executando

```bash
uv run fastapi dev app/main.py
```

A API fica disponível em `http://localhost:8000`. A documentação interativa (Swagger) em `/docs`.

O Qdrant roda de forma embarcada — os dados vetoriais são persistidos no diretório `qdrant_data/` (não requer Docker).

## Endpoints

### `POST /extract`
Extrai dados estruturados de leads a partir de texto bruto (e-mail, WhatsApp, transcrição).

### `POST /ingest`
Indexa uma lista de `DocumentChunk` (JSON) na base vetorial.

### `POST /ingest/file`
Upload de arquivo (`.pdf`, `.md` ou `.txt`). O texto é extraído, dividido em chunks e indexado automaticamente.

Query params opcionais: `chunk_size` (padrão 800) e `chunk_overlap` (padrão 120).

### `POST /search`
Busca semântica sobre os chunks indexados. Permite configurar `limit` e `min_score`.

### `POST /ask`
Pipeline RAG completo: busca os chunks relevantes e gera uma resposta com base neles via LLM. Retorna as fontes citadas.
