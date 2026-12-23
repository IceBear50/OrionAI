import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from loguru import logger

from app.middleware.auth import User, require_admin
from app.models import RetrievedChunk

router = APIRouter(tags=["documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

_processor = None
_processor_lock = threading.Lock()


def _get_processor():
    """Docling loads heavy models, so build it once and only when first needed."""
    global _processor
    if _processor is None:
        with _processor_lock:
            if _processor is None:
                from app.services.document_processor import DocumentProcessor

                _processor = DocumentProcessor()
    return _processor


@router.post("/documents/upload")
def upload_document(file: UploadFile, user: User = Depends(require_admin)) -> dict:
    """Admin-only: parse, chunk, embed and index a document (deduplicated by SHA-256)."""
    from app.services.doc_cache_service import DocCacheService
    from app.services.embedding_service import embed_texts
    from app.services.vector_store import upsert_chunks

    filename = Path(file.filename or "").name  # strips any client-supplied path
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 25 MB)")
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    cache = DocCacheService()
    content_hash = cache.compute_content_hash(content)
    existing = cache.get_metadata(content_hash)
    if existing is not None:
        return {"status": "duplicate", "filename": filename, "chunks": existing.get("chunks", 0)}

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / filename  # keep the real name so `source` is meaningful
        path.write_bytes(content)
        try:
            chunk_dicts = _get_processor().process_document(str(path))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Document parsing failed for {}", filename)
            raise HTTPException(status_code=422, detail=f"Could not parse document: {exc}") from exc

    if not chunk_dicts:
        raise HTTPException(status_code=422, detail="No text could be extracted from the document")

    chunks = [RetrievedChunk(text=c["text"], source=c["source"]) for c in chunk_dicts]
    upsert_chunks(chunks, embed_texts([c.text for c in chunks]))
    cache.set_metadata(
        content_hash, {"filename": filename, "chunks": len(chunks), "uploaded_by": user.username}
    )
    return {"status": "indexed", "filename": filename, "chunks": len(chunks)}
