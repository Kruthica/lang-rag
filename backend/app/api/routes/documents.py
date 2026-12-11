from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from app.api.deps import get_vector_store_service
from app.core.config import get_settings
from app.core.logging_config import get_logger
from app.models.schemas import DocumentChunkInfo, DocumentInfo, DocumentsListResponse
from app.services.vector_store import VectorStoreError, VectorStoreService
from app.utils.file_utils import get_document_record, load_registry, remove_document_record

router = APIRouter(tags=["documents"])
logger = get_logger(__name__)


@router.get("/documents", response_model=DocumentsListResponse)
async def list_documents(
    include_chunks: bool = Query(default=False),
) -> DocumentsListResponse:
    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    records = load_registry(upload_dir)
    vector_store = get_vector_store_service() if include_chunks else None
    docs = []
    for record in records:
        chunks = []
        if vector_store is not None:
            try:
                chunks = [
                    DocumentChunkInfo(
                        chunk_id=str(chunk.metadata.get("chunk_id", "")),
                        content=chunk.page_content,
                        metadata=chunk.metadata,
                    )
                    for chunk in vector_store.get_chunks_by_document_id(record["id"])
                ]
            except VectorStoreError as exc:
                logger.error("Could not read chunks for document %s: %s", record["id"], exc)
                raise HTTPException(
                    status_code=500, detail="Could not read document chunks"
                ) from exc

        docs.append(
            DocumentInfo(
                id=record["id"],
                filename=record.get("filename", "unknown"),
                chunk_count=int(record.get("chunk_count", 0)),
                uploaded_at=record.get("uploaded_at", ""),
                chunks=chunks,
            )
        )
    return DocumentsListResponse(documents=docs)


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str) -> dict:
    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    record = get_document_record(upload_dir, document_id)

    if not record:
        raise HTTPException(status_code=404, detail="Document not found")

    # Keep the registry intact if vector deletion fails.
    vector_store: VectorStoreService = get_vector_store_service()
    try:
        vector_store.delete_by_document_id(document_id)
    except VectorStoreError as exc:
        logger.error("Vector delete error: %s", exc)
        raise HTTPException(
            status_code=500, detail="Could not remove document vectors"
        ) from exc

    remove_document_record(upload_dir, document_id)

    # Remove file from disk
    stored = record.get("stored_path")
    if stored:
        path = Path(stored)
        if path.exists():
            try:
                path.unlink()
            except OSError as exc:
                logger.warning("Could not delete file %s: %s", path, exc)

    return {"status": "deleted", "id": document_id}
