"""Download, extract, embed, and index uploaded workspace documents."""

import io
import logging
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from app.aws import client, embed
from app.config import settings
from app.db import connection
from app.vector import upsert


log = logging.getLogger(__name__)

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180


def _split_text(text: str):
    """Yield readable, overlapping chunks without splitting every word at a limit."""
    text = text.strip()
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)


def _extract_pages(filename: str, content: bytes):
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        return [(number, page.extract_text() or "")
                for number, page in enumerate(reader.pages, start=1)]
    if suffix == ".docx":
        document = Document(io.BytesIO(content))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        return [(None, text)]
    if suffix in {".txt", ".md"}:
        return [(None, content.decode("utf-8-sig"))]
    raise ValueError(f"Unsupported document type: {suffix or '(no extension)'}")


def process_s3_key(s3_key: str):
    """Ingest one uploaded document, recording ready or failed status in Postgres."""
    with connection() as conn:
        document = conn.execute(
            """UPDATE documents SET status='processing'
               WHERE s3_key=%s AND status IN ('pending','failed')
               RETURNING id,tenant_id,title,owner_sub,allowed_groups""",
            (s3_key,),
        ).fetchone()
        if document is None:
            existing = conn.execute(
                "SELECT status FROM documents WHERE s3_key=%s", (s3_key,)
            ).fetchone()
            if existing is None:
                raise LookupError("Document was not found for the uploaded S3 key")
            if existing["status"] == "ready":
                return {"status": "ready"}
            raise RuntimeError(f"Document cannot be ingested from status {existing['status']!r}")

    document_id = str(document["id"])
    try:
        config = settings()
        if not config.s3_bucket:
            raise RuntimeError("S3_BUCKET is missing from .env")

        response = client("s3").get_object(Bucket=config.s3_bucket, Key=s3_key)
        max_bytes = config.max_upload_bytes
        declared_size = response.get("ContentLength")
        if declared_size is not None and declared_size > max_bytes:
            raise ValueError(f"Document exceeds the {max_bytes}-byte upload limit")
        content = response["Body"].read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValueError(f"Document exceeds the {max_bytes}-byte upload limit")

        pages = _extract_pages(s3_key, content)
        chunks = [
            (page_number, chunk)
            for page_number, page_text in pages
            for chunk in _split_text(page_text)
        ]
        if not chunks:
            raise ValueError("The uploaded document contains no readable text")

        records = []
        for chunk_number, (page_number, text) in enumerate(chunks):
            vector_id = f"{document_id}:v1:{chunk_number}"
            metadata = {
                "document_id": document_id,
                "title": document["title"],
                "owner_sub": document["owner_sub"],
                "allowed_groups": list(document["allowed_groups"]),
                "chunk": chunk_number,
                "text": text,
            }
            if page_number is not None:
                metadata["page"] = page_number
            records.append({
                "id": vector_id,
                "values": embed(text),
                "metadata": metadata,
            })

        upsert(document["tenant_id"], records)
        with connection() as conn:
            conn.execute("UPDATE documents SET status='ready' WHERE id=%s", (document["id"],))
        return {"status": "ready", "chunks": len(records)}
    except Exception:
        log.exception("Document ingestion failed for document %s", document_id)
        try:
            with connection() as conn:
                conn.execute(
                    "UPDATE documents SET status='failed' WHERE id=%s AND status='processing'",
                    (document["id"],),
                )
        except Exception:
            log.exception("Could not record failed status for document %s", document_id)
        raise
