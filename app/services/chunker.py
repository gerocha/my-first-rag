import io
from pypdf import PdfReader

from app.schemas import DocumentChunk

class DocumentChunkerService:
    def __init__(self,
                 chunk_size: int = 800,
                 chunk_overlap: int = 120) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap deve ser menor que chunk_size")
        self.chunk_size: int = chunk_size
        self.chunk_overlap: int = chunk_overlap

    def extract_text_from_bytes(self, filename: str, file_bytes: bytes) -> list[tuple[ int | None, str]]:
        """ retorna lista de tuplas (num_pagina, texto) """
        lower_name = filename.lower()

        if lower_name.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(file_bytes))
            pages: list[tuple[ int | None, str ]] = []
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append((idx, text))
            return pages

        if lower_name.endswith((".md", ".txt")):
            text = file_bytes.decode("utf-8", errors="replace").strip()
            return [(None, text)] if text else []

        raise ValueError("Formato de arquivo não tratado")

    def split_text_with_overlap(self, text: str) -> list[str]:
        """ quebra texto longo respeitando quebras naturais usando overlap"""
        cleaned_text = " ".join(text.split())
        if len(cleaned_text) <= self.chunk_size:
            return [cleaned_text]

        chunks: list[str] = []
        start = 0
        text_len = len(cleaned_text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            # se nao chegou no fim do texto recua ao ultimo separador natural
            if end <  text_len:
                slice_window = cleaned_text[start:end]
                for sep in [". ", "; ", ", ", " "]:
                    last_sep = slice_window.rfind(sep)

                    if last_sep > self.chunk_size * 0.5:
                        end = start + last_sep + len(sep)
                        break
            
            chunk = cleaned_text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_len:
                break

            start = max(end - self.chunk_overlap, start + 1)

        return chunks

    def process_file(self, filename: str, file_bytes: bytes) -> list[DocumentChunk]:
        """Converte um arquivo inteiro em uma lista pronta de DocumentChunk."""
        pages = self.extract_text_from_bytes(filename, file_bytes)
        all_chunks: list[DocumentChunk] = []

        for page_num, page_text in pages:
            text_chunks = self.split_text_with_overlap(page_text)
            for idx, content in enumerate(text_chunks, start=1):
                page_label = f"p{page_num}-" if page_num is not None else ""
                doc_id = f"{filename}:{page_label}c{idx}"
                title = (
                        f"{filename} (Pág. {page_num})"
                        if page_num is not None else
                        f"{filename} (Parte {idx})"
                        )

                all_chunks.append(
                        DocumentChunk(
                            doc_id=doc_id,
                            title=title,
                            content=content,
                            source_url=f"filename://{filename}"
                            )
                        )

        return all_chunks
